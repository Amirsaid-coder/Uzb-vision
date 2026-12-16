package com.example.data

import android.content.Context
import androidx.datastore.preferences.core.booleanPreferencesKey
import androidx.datastore.preferences.core.edit
import androidx.datastore.preferences.core.floatPreferencesKey
import androidx.datastore.preferences.core.intPreferencesKey
import androidx.datastore.preferences.core.longPreferencesKey
import androidx.datastore.preferences.core.stringPreferencesKey
import androidx.datastore.preferences.preferencesDataStore
import com.example.ml.CalibrationConfig
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.map

private val Context.settingsDataStore by preferencesDataStore(name = "imosign_settings")

data class UserPreferences(
    val calibration: CalibrationConfig = CalibrationConfig(),
    val autoSpeakEnabled: Boolean = true,
    val useFrontCamera: Boolean = true,
    val preferredVoiceName: String? = null
)

class SettingsRepository(private val context: Context) {

    private object Keys {
        val CONFIDENCE_THRESHOLD = floatPreferencesKey("confidence_threshold")
        val HOLD_FRAMES = intPreferencesKey("hold_frames")
        val WINDOW_FRAMES = intPreferencesKey("window_frames")
        val EMA_ALPHA = floatPreferencesKey("ema_alpha")
        val BLANK_FILTER = floatPreferencesKey("blank_filter")
        val COOLDOWN_MS = longPreferencesKey("cooldown_ms")
        val SHOW_SKELETON = booleanPreferencesKey("show_skeleton")
        val TABLETOP_FLIPPED = booleanPreferencesKey("tabletop_flipped")
        val MIRROR_PREVIEW = booleanPreferencesKey("mirror_preview")
        val SHOW_RUSSIAN_HINTS = booleanPreferencesKey("show_russian_hints")
        val FULL_VOCAB_LIVE_MODE = booleanPreferencesKey("full_vocab_live_mode")
        val AUTO_SPEAK = booleanPreferencesKey("auto_speak")
        val USE_FRONT_CAMERA = booleanPreferencesKey("use_front_camera")
        val PREFERRED_VOICE = stringPreferencesKey("preferred_voice")
    }

    private val defaults = CalibrationConfig()

    val preferences: Flow<UserPreferences> = context.settingsDataStore.data.map { prefs ->
        UserPreferences(
            calibration = CalibrationConfig(
                confidenceThreshold = prefs[Keys.CONFIDENCE_THRESHOLD] ?: defaults.confidenceThreshold,
                holdFramesRequired = prefs[Keys.HOLD_FRAMES] ?: defaults.holdFramesRequired,
                windowSizeFrames = prefs[Keys.WINDOW_FRAMES] ?: defaults.windowSizeFrames,
                emaAlpha = prefs[Keys.EMA_ALPHA] ?: defaults.emaAlpha,
                blankFilterThreshold = prefs[Keys.BLANK_FILTER] ?: defaults.blankFilterThreshold,
                cooldownMs = prefs[Keys.COOLDOWN_MS] ?: defaults.cooldownMs,
                showSkeleton = prefs[Keys.SHOW_SKELETON] ?: defaults.showSkeleton,
                tabletopFlipped = prefs[Keys.TABLETOP_FLIPPED] ?: defaults.tabletopFlipped,
                mirrorPreview = prefs[Keys.MIRROR_PREVIEW] ?: defaults.mirrorPreview,
                showRussianHints = prefs[Keys.SHOW_RUSSIAN_HINTS] ?: defaults.showRussianHints,
                fullVocabularyLiveMode = prefs[Keys.FULL_VOCAB_LIVE_MODE] ?: defaults.fullVocabularyLiveMode
            ),
            autoSpeakEnabled = prefs[Keys.AUTO_SPEAK] ?: true,
            useFrontCamera = prefs[Keys.USE_FRONT_CAMERA] ?: true,
            preferredVoiceName = prefs[Keys.PREFERRED_VOICE]
        )
    }

    suspend fun updateCalibration(transform: (CalibrationConfig) -> CalibrationConfig) {
        context.settingsDataStore.edit { prefs ->
            val current = CalibrationConfig(
                confidenceThreshold = prefs[Keys.CONFIDENCE_THRESHOLD] ?: defaults.confidenceThreshold,
                holdFramesRequired = prefs[Keys.HOLD_FRAMES] ?: defaults.holdFramesRequired,
                windowSizeFrames = prefs[Keys.WINDOW_FRAMES] ?: defaults.windowSizeFrames,
                emaAlpha = prefs[Keys.EMA_ALPHA] ?: defaults.emaAlpha,
                blankFilterThreshold = prefs[Keys.BLANK_FILTER] ?: defaults.blankFilterThreshold,
                cooldownMs = prefs[Keys.COOLDOWN_MS] ?: defaults.cooldownMs,
                showSkeleton = prefs[Keys.SHOW_SKELETON] ?: defaults.showSkeleton,
                tabletopFlipped = prefs[Keys.TABLETOP_FLIPPED] ?: defaults.tabletopFlipped,
                mirrorPreview = prefs[Keys.MIRROR_PREVIEW] ?: defaults.mirrorPreview,
                showRussianHints = prefs[Keys.SHOW_RUSSIAN_HINTS] ?: defaults.showRussianHints,
                fullVocabularyLiveMode = prefs[Keys.FULL_VOCAB_LIVE_MODE] ?: defaults.fullVocabularyLiveMode
            )
            val updated = transform(current)
            prefs[Keys.CONFIDENCE_THRESHOLD] = updated.confidenceThreshold
            prefs[Keys.HOLD_FRAMES] = updated.holdFramesRequired
            prefs[Keys.WINDOW_FRAMES] = updated.windowSizeFrames
            prefs[Keys.EMA_ALPHA] = updated.emaAlpha
            prefs[Keys.BLANK_FILTER] = updated.blankFilterThreshold
            prefs[Keys.COOLDOWN_MS] = updated.cooldownMs
            prefs[Keys.SHOW_SKELETON] = updated.showSkeleton
            prefs[Keys.TABLETOP_FLIPPED] = updated.tabletopFlipped
            prefs[Keys.MIRROR_PREVIEW] = updated.mirrorPreview
            prefs[Keys.SHOW_RUSSIAN_HINTS] = updated.showRussianHints
            prefs[Keys.FULL_VOCAB_LIVE_MODE] = updated.fullVocabularyLiveMode
        }
    }

    suspend fun setAutoSpeak(enabled: Boolean) {
        context.settingsDataStore.edit { it[Keys.AUTO_SPEAK] = enabled }
    }

    suspend fun setUseFrontCamera(useFront: Boolean) {
        context.settingsDataStore.edit { it[Keys.USE_FRONT_CAMERA] = useFront }
    }

    suspend fun setPreferredVoice(voiceName: String?) {
        context.settingsDataStore.edit { prefs ->
            if (voiceName.isNullOrBlank()) {
                prefs.remove(Keys.PREFERRED_VOICE)
            } else {
                prefs[Keys.PREFERRED_VOICE] = voiceName
            }
        }
    }
}
