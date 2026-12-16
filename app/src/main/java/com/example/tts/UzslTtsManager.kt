package com.example.tts

import android.content.Context
import android.speech.tts.TextToSpeech
import android.speech.tts.UtteranceProgressListener
import android.speech.tts.Voice
import android.util.Log
import androidx.compose.runtime.Immutable
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.update
import java.util.Locale

@Immutable
data class TtsVoiceItem(
    val name: String,
    val displayTitle: String,
    val localeTag: String,
    val isOffline: Boolean,
    val isUzbek: Boolean
)

@Immutable
data class TtsUiState(
    val isReady: Boolean = false,
    val isSpeaking: Boolean = false,
    val speakingUtteranceId: String? = null,
    val hasUzbekVoice: Boolean = false,
    val activeVoiceName: String? = null,
    val activeLocaleLabel: String = "TTS",
    val availableVoices: List<TtsVoiceItem> = emptyList()
)

/**
 * Offline-first Android TextToSpeech manager with automatic Uzbek (uz-UZ) discovery
 * and user-selectable voice fallback.
 */
class UzslTtsManager(context: Context) {

    private val appContext = context.applicationContext
    @Volatile
    private var tts: TextToSpeech? = null
    @Volatile
    private var voiceLookup: Map<String, Voice> = emptyMap()
    @Volatile
    private var pendingPreferredVoice: String? = null
    @Volatile
    private var isShutdown = false

    private val _state = MutableStateFlow(TtsUiState())
    val state: StateFlow<TtsUiState> = _state.asStateFlow()

    init {
        tts = TextToSpeech(appContext) { status ->
            if (isShutdown) return@TextToSpeech
            if (status == TextToSpeech.SUCCESS) {
                onEngineReady()
            } else {
                Log.w(TAG, "TextToSpeech init failed with status=$status")
                _state.update { it.copy(isReady = false, activeLocaleLabel = "Нет TTS") }
            }
        }
    }

    private fun onEngineReady() {
        if (isShutdown) return
        val engine = tts ?: return
        engine.setOnUtteranceProgressListener(object : UtteranceProgressListener() {
            override fun onStart(utteranceId: String?) {
                _state.update { it.copy(isSpeaking = true, speakingUtteranceId = utteranceId) }
            }

            override fun onDone(utteranceId: String?) {
                _state.update { it.copy(isSpeaking = false, speakingUtteranceId = null) }
            }

            @Deprecated("Deprecated in Java")
            override fun onError(utteranceId: String?) {
                _state.update { it.copy(isSpeaking = false, speakingUtteranceId = null) }
            }

            override fun onError(utteranceId: String?, errorCode: Int) {
                _state.update { it.copy(isSpeaking = false, speakingUtteranceId = null) }
            }
        })

        val allVoices = try {
            engine.voices?.toList().orEmpty()
        } catch (e: Throwable) {
            Log.w(TAG, "Unable to query TTS voices: ${e.message}")
            emptyList()
        }

        // Prioritize offline voices, Uzbek first, then Russian/Turkish, then English/others
        val sortedVoices = allVoices.sortedWith(
            compareBy<Voice>(
                { languagePriority(it.locale) },
                { if (it.isNetworkConnectionRequired) 1 else 0 },
                { it.locale.displayLanguage },
                { it.name }
            )
        )

        voiceLookup = sortedVoices.associateBy { it.name }

        val uiVoices = sortedVoices.take(40).map { voice ->
            val isUz = voice.locale.language.equals("uz", ignoreCase = true)
            val langName = voice.locale.getDisplayName(RU_LOCALE)
                .replaceFirstChar { ch -> ch.uppercaseChar() }
            TtsVoiceItem(
                name = voice.name,
                displayTitle = langName,
                localeTag = voice.locale.toLanguageTag(),
                isOffline = !voice.isNetworkConnectionRequired,
                isUzbek = isUz
            )
        }

        val uzbekLocale = UZ_LOCALE
        val uzbekAvail = try {
            engine.isLanguageAvailable(uzbekLocale) >= TextToSpeech.LANG_AVAILABLE
        } catch (_: Throwable) {
            false
        }
        val hasUzbek = uzbekAvail || uiVoices.any { it.isUzbek }

        _state.update {
            it.copy(
                isReady = true,
                hasUzbekVoice = hasUzbek,
                availableVoices = uiVoices
            )
        }

        val preferred = pendingPreferredVoice
        if (!preferred.isNullOrBlank() && voiceLookup.containsKey(preferred)) {
            selectVoice(preferred)
        } else {
            autoSelectBestVoice(engine, uzbekLocale)
        }
    }

    private fun autoSelectBestVoice(engine: TextToSpeech, uzbekLocale: Locale) {
        val preferredVoice = voiceLookup.values.firstOrNull {
            it.locale.language.equals("uz", ignoreCase = true) && !it.isNetworkConnectionRequired
        } ?: voiceLookup.values.firstOrNull {
            it.locale.language.equals("uz", ignoreCase = true)
        }

        if (preferredVoice != null) {
            applyVoice(engine, preferredVoice)
            return
        }

        val uzResult = try {
            engine.setLanguage(uzbekLocale)
        } catch (_: Throwable) {
            TextToSpeech.LANG_NOT_SUPPORTED
        }

        if (uzResult >= TextToSpeech.LANG_AVAILABLE) {
            _state.update {
                it.copy(
                    activeVoiceName = engine.voice?.name,
                    activeLocaleLabel = "uz-UZ"
                )
            }
            return
        }

        // Graceful offline fallback: Russian -> Turkish -> System default
        val fallbackVoice = voiceLookup.values.firstOrNull {
            it.locale.language.equals("ru", ignoreCase = true) && !it.isNetworkConnectionRequired
        } ?: voiceLookup.values.firstOrNull {
            it.locale.language.equals("tr", ignoreCase = true) && !it.isNetworkConnectionRequired
        } ?: voiceLookup.values.firstOrNull { !it.isNetworkConnectionRequired }

        if (fallbackVoice != null) {
            applyVoice(engine, fallbackVoice)
        } else {
            val defaultLocale = Locale.getDefault()
            engine.setLanguage(defaultLocale)
            _state.update {
                it.copy(
                    activeVoiceName = null,
                    activeLocaleLabel = defaultLocale.toLanguageTag()
                )
            }
        }
    }

    fun applySavedVoicePreference(voiceName: String?) {
        if (pendingPreferredVoice == voiceName) return
        pendingPreferredVoice = voiceName
        if (_state.value.isReady && !voiceName.isNullOrBlank() && _state.value.activeVoiceName != voiceName) {
            selectVoice(voiceName)
        }
    }

    fun selectVoice(voiceName: String?) {
        val engine = tts ?: return
        pendingPreferredVoice = voiceName
        if (voiceName.isNullOrBlank()) {
            autoSelectBestVoice(engine, UZ_LOCALE)
            return
        }
        if (_state.value.activeVoiceName == voiceName) return
        val target = voiceLookup[voiceName]
        if (target != null) {
            applyVoice(engine, target)
        }
    }

    private fun applyVoice(engine: TextToSpeech, voice: Voice) {
        try {
            if (_state.value.activeVoiceName != voice.name) {
                engine.voice = voice
                engine.setSpeechRate(0.95f)
            }
            _state.update {
                it.copy(
                    activeVoiceName = voice.name,
                    activeLocaleLabel = voice.locale.toLanguageTag()
                )
            }
        } catch (e: Throwable) {
            Log.w(TAG, "Failed to apply voice ${voice.name}: ${e.message}")
        }
    }

    fun speak(text: String, utteranceId: String = "live_phrase", flush: Boolean = true) {
        if (isShutdown) return
        val engine = tts ?: return
        val maxLen = TextToSpeech.getMaxSpeechInputLength().coerceIn(200, MAX_TTS_LENGTH)
        val cleaned = buildString(text.length.coerceAtMost(maxLen)) {
            for (ch in text) {
                if (!ch.isISOControl() || ch == ' ') append(ch)
                if (length >= maxLen) break
            }
        }.trim()
        if (!_state.value.isReady || cleaned.isEmpty()) return

        val queueMode = if (flush) TextToSpeech.QUEUE_FLUSH else TextToSpeech.QUEUE_ADD
        engine.speak(cleaned, queueMode, null, utteranceId)
    }

    fun stop() {
        try {
            tts?.stop()
        } catch (_: Throwable) {
        }
        _state.update { it.copy(isSpeaking = false, speakingUtteranceId = null) }
    }

    fun shutdown() {
        isShutdown = true
        try {
            tts?.stop()
            tts?.shutdown()
        } catch (_: Throwable) {
        } finally {
            tts = null
            voiceLookup = emptyMap()
        }
    }

    private fun languagePriority(locale: Locale): Int = when (locale.language.lowercase(Locale.ROOT)) {
        "uz" -> 0
        "ru" -> 1
        "tr" -> 2
        "kk", "ky" -> 3
        "en" -> 4
        else -> 5
    }

    companion object {
        private const val TAG = "UzslTtsManager"
        private const val MAX_TTS_LENGTH = 1000
        private val RU_LOCALE: Locale = Locale.forLanguageTag("ru")
        private val UZ_LOCALE: Locale = Locale.forLanguageTag("uz-UZ")
    }
}
