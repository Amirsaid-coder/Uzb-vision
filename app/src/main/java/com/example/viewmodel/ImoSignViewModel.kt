package com.example.viewmodel

import android.app.Application
import android.util.Log
import androidx.compose.runtime.Immutable
import androidx.lifecycle.AndroidViewModel
import androidx.lifecycle.viewModelScope
import com.example.data.AppDatabase
import com.example.data.GestureDatasetRepository
import com.example.data.GestureSampleEntity
import com.example.data.NoteTags
import com.example.data.PhraseNoteEntity
import com.example.data.PhraseNoteRepository
import com.example.data.SettingsRepository
import com.example.ml.CalibrationConfig
import com.example.ml.GestureCategory
import com.example.ml.HolisticFeatureEncoder
import com.example.ml.HolisticFrame
import com.example.ml.PostProcessResult
import com.example.ml.TrackerStatus
import com.example.ml.UzslGesture
import com.example.ml.UzslLexicon
import com.example.ml.UzslPhraseAssembler
import com.example.ml.UzslRecognitionPipeline
import com.example.ml.UzslSmartContextEngine
import com.example.ml.UzslTemporalNetEngine
import com.example.tts.TtsUiState
import com.example.tts.UzslTtsManager
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.SharingStarted
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.combine
import kotlinx.coroutines.flow.stateIn
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.launch

@Immutable
data class TranslateUiState(
    val calibration: CalibrationConfig = CalibrationConfig(),
    val autoSpeakEnabled: Boolean = true,
    val useFrontCamera: Boolean = true,
    val trackerStatus: TrackerStatus = TrackerStatus.INITIALIZING,
    val trackerError: String? = null,
    val neuralBackendName: String = "Загрузка модели…",
    val lexiconSize: Int = 1024,
    val activeHandCount: Int = 0,
    val postProcess: PostProcessResult = PostProcessResult(),
    val windowFilledFrames: Int = 0,
    val committedWords: List<UzslGesture> = emptyList(),
    val assembledPhrase: String = "",
    val russianSummary: String = "",
    val smartSuggestions: List<UzslGesture> = emptyList(),
    val lastCommittedTimestamp: Long = 0L,
    val notesCount: Int = 0,
    val customSamplesCount: Int = 0
) {
    val currentPhrase: String get() = assembledPhrase
}

@Immutable
data class NotesUiState(
    val allNotes: List<PhraseNoteEntity> = emptyList(),
    val filteredNotes: List<PhraseNoteEntity> = emptyList(),
    val selectedTag: String = NoteTags.ALL,
    val searchQuery: String = ""
)

@Immutable
data class TrainerUiState(
    val searchQuery: String = "",
    val selectedCategory: GestureCategory = GestureCategory.ALL,
    val filteredLexicon: List<UzslGesture> = emptyList(),
    val recordedSamples: List<GestureSampleEntity> = emptyList(),
    val targetGesture: UzslGesture? = null,
    val isRecording: Boolean = false,
    val recordedFrameCount: Int = 0,
    val targetFrameCount: Int = 32,
    val lastExportedPath: String? = null,
    val statusMessage: String? = null
)

class ImoSignViewModel(application: Application) : AndroidViewModel(application) {

    private val database = AppDatabase.getInstance(application)
    private val noteRepository = PhraseNoteRepository(database.phraseNoteDao())
    private val datasetRepository = GestureDatasetRepository(application, database.gestureSampleDao())
    private val settingsRepository = SettingsRepository(application)
    private val ttsManager = UzslTtsManager(application)

    @Volatile
    private var pipeline: UzslRecognitionPipeline? = null

    private val _translateState = MutableStateFlow(TranslateUiState())
    val translateState: StateFlow<TranslateUiState> = _translateState.asStateFlow()

    // Dedicated high-frequency stream consumed ONLY by the Canvas skeleton overlay (prevents 30 FPS full-UI recompositions)
    private val _liveHolisticFrame = MutableStateFlow<HolisticFrame?>(null)
    val liveHolisticFrame: StateFlow<HolisticFrame?> = _liveHolisticFrame.asStateFlow()

    val ttsState: StateFlow<TtsUiState> = ttsManager.state

    private val _selectedTag = MutableStateFlow(NoteTags.ALL)
    private val _searchQuery = MutableStateFlow("")

    val notesUiState: StateFlow<NotesUiState> = combine(
        noteRepository.allNotes,
        _selectedTag,
        _searchQuery
    ) { notes, tag, query ->
        val trimmedQuery = query.trim().lowercase()
        val filtered = notes.filter { item ->
            val matchesTag = tag == NoteTags.ALL || item.tag == tag
            val matchesQuery = trimmedQuery.isEmpty() ||
                item.phraseText.lowercase().contains(trimmedQuery) ||
                item.note.lowercase().contains(trimmedQuery) ||
                item.tag.lowercase().contains(trimmedQuery)
            matchesTag && matchesQuery
        }
        NotesUiState(
            allNotes = notes,
            filteredNotes = filtered,
            selectedTag = tag,
            searchQuery = query
        )
    }.stateIn(
        scope = viewModelScope,
        started = SharingStarted.WhileSubscribed(5000L),
        initialValue = NotesUiState()
    )

    private val _trainerState = MutableStateFlow(TrainerUiState())
    val trainerState: StateFlow<TrainerUiState> = _trainerState.asStateFlow()

    // Dedicated recording buffer for 32-frame user gesture capture
    private val recordingLock = Any()
    private var recordingFrames = ArrayList<FloatArray>(32)

    init {
        initializeNeuralPipeline(application)

        viewModelScope.launch {
            settingsRepository.preferences.collect { prefs ->
                ttsManager.applySavedVoicePreference(prefs.preferredVoiceName)
                _translateState.update { current ->
                    current.copy(
                        calibration = prefs.calibration,
                        autoSpeakEnabled = prefs.autoSpeakEnabled,
                        useFrontCamera = prefs.useFrontCamera
                    )
                }
            }
        }

        viewModelScope.launch {
            noteRepository.notesCount.collect { count ->
                _translateState.update { it.copy(notesCount = count) }
            }
        }

        viewModelScope.launch {
            datasetRepository.allSamples.collect { samples ->
                _translateState.update { it.copy(customSamplesCount = samples.size) }
                _trainerState.update { it.copy(recordedSamples = samples) }
                syncRecordedPrototypes(samples)
            }
        }
    }

    private fun initializeNeuralPipeline(application: Application) {
        viewModelScope.launch(Dispatchers.IO) {
            try {
                val lexicon = UzslLexicon.loadFromAssets(application)
                val engine = UzslTemporalNetEngine.loadFromAssets(application)
                val created = UzslRecognitionPipeline(lexicon, engine)
                pipeline = created

                // Hot-load any previously recorded user samples from Room
                val savedSamples = datasetRepository.getAllSamplesOnce()
                applyPrototypesToPipeline(created, savedSamples)

                _translateState.update {
                    it.copy(
                        neuralBackendName = engine.backendName,
                        lexiconSize = lexicon.size,
                        smartSuggestions = UzslSmartContextEngine.suggestNextGestures(it.committedWords, lexicon)
                    )
                }
                refreshTrainerLexiconFilter()
            } catch (e: Throwable) {
                Log.e(TAG, "Failed to load UzSL neural model", e)
                _translateState.update {
                    it.copy(
                        trackerStatus = TrackerStatus.ERROR,
                        trackerError = "Ошибка загрузки UzSL модели: ${e.localizedMessage}"
                    )
                }
            }
        }
    }

    private fun syncRecordedPrototypes(samples: List<GestureSampleEntity>) {
        val currentPipeline = pipeline ?: return
        viewModelScope.launch(Dispatchers.Default) {
            applyPrototypesToPipeline(currentPipeline, samples)
            _translateState.update { it.copy(lexiconSize = currentPipeline.lexicon.size) }
            refreshTrainerLexiconFilter()
        }
    }

    private fun applyPrototypesToPipeline(
        activePipeline: UzslRecognitionPipeline,
        samples: List<GestureSampleEntity>
    ) {
        activePipeline.engine.clearCustomPrototypes()
        val centroids = GestureDatasetRepository.computeClassCentroids(samples)
        val countsByClass = samples.groupingBy { it.classId }.eachCount()
        for ((classId, pair) in centroids) {
            val (gesture, centroid) = pair
            if (activePipeline.lexicon.getByClassId(classId) == null) {
                activePipeline.lexicon.registerCustomGesture(gesture)
            }
            val sampleCount = countsByClass[classId] ?: 1
            val adaptiveBoost = (0.08f + ((sampleCount - 1).coerceAtLeast(0) * 0.02f)).coerceAtMost(0.14f)
            activePipeline.engine.registerCustomPrototype(
                classId = classId,
                embedding = centroid,
                weightBoost = adaptiveBoost
            )
        }
    }

    fun onTrackerStatusChanged(status: TrackerStatus, error: String? = null) {
        _translateState.update {
            it.copy(trackerStatus = status, trackerError = error)
        }
    }

    /**
     * Called on MediaPipe LIVE_STREAM callback thread for every dual-hand HolisticFrame.
     */
    fun onHolisticFrame(frame: HolisticFrame) {
        // Always publish landmark coordinates on the isolated overlay flow (zero full-screen recomposition cost)
        _liveHolisticFrame.value = frame
        val handCount = frame.activeHands.size

        // 1. If in Dataset Trainer recording mode, capture 32 holistic frames
        val trainerSnapshot = _trainerState.value
        if (trainerSnapshot.isRecording && trainerSnapshot.targetGesture != null) {
            val capturedCount: Int
            var completedSequence: Array<FloatArray>? = null
            synchronized(recordingLock) {
                if (frame.hasAnyHand && recordingFrames.size < trainerSnapshot.targetFrameCount) {
                    recordingFrames.add(HolisticFeatureEncoder.encode(frame))
                }
                capturedCount = recordingFrames.size
                if (capturedCount >= trainerSnapshot.targetFrameCount) {
                    completedSequence = recordingFrames.toTypedArray()
                    recordingFrames = ArrayList(trainerSnapshot.targetFrameCount)
                }
            }
            if (_translateState.value.activeHandCount != handCount) {
                _translateState.update { it.copy(activeHandCount = handCount) }
            }
            if (trainerSnapshot.recordedFrameCount != capturedCount) {
                _trainerState.update { it.copy(recordedFrameCount = capturedCount) }
            }

            val finishedSeq = completedSequence
            if (finishedSeq != null) {
                finalizeRecordedSample(trainerSnapshot.targetGesture, finishedSeq)
            }
            return
        }

        // 2. Normal real-time 1024+ class neural sequence recognition
        val activePipeline = pipeline
        if (activePipeline == null) {
            if (_translateState.value.activeHandCount != handCount) {
                _translateState.update { it.copy(activeHandCount = handCount) }
            }
            return
        }

        val snapshot = _translateState.value
        val result = activePipeline.processHolisticFrame(
            frame = frame,
            config = snapshot.calibration,
            nowMs = System.currentTimeMillis(),
            lastCommitted = snapshot.committedWords.lastOrNull()
        )

        val newlyCommitted = result.newlyCommitted
        val filledFrames = activePipeline.sequenceWindow.currentFilledFrames
        if (newlyCommitted != null) {
            _translateState.update { current ->
                val updatedWords = (current.committedWords + newlyCommitted).takeLast(28)
                current.copy(
                    activeHandCount = handCount,
                    postProcess = result,
                    windowFilledFrames = filledFrames,
                    committedWords = updatedWords,
                    assembledPhrase = UzslPhraseAssembler.assembleUzbekPhrase(updatedWords),
                    russianSummary = UzslPhraseAssembler.assembleRussianSummary(updatedWords),
                    smartSuggestions = UzslSmartContextEngine.suggestNextGestures(updatedWords, activePipeline.lexicon),
                    lastCommittedTimestamp = System.currentTimeMillis()
                )
            }
            if (_translateState.value.autoSpeakEnabled) {
                ttsManager.speak(
                    text = newlyCommitted.uzbekText,
                    utteranceId = "gesture_${newlyCommitted.classId}_${System.currentTimeMillis()}",
                    flush = true
                )
            }
        } else {
            val current = _translateState.value
            val prevPost = current.postProcess
            val candidateChanged = prevPost.candidate?.classId != result.candidate?.classId
            val blankChanged = prevPost.isBlankFiltered != result.isBlankFiltered
            val handCountChanged = current.activeHandCount != handCount
            val windowChanged = current.windowFilledFrames != filledFrames
            val holdChanged = kotlin.math.abs(prevPost.holdProgress - result.holdProgress) >= 0.05f
            val confChanged = !result.isBlankFiltered &&
                kotlin.math.abs(prevPost.confidence - result.confidence) >= 0.03f
            val top3Changed = !result.isBlankFiltered && (
                prevPost.top3.size != result.top3.size ||
                    prevPost.top3.indices.any { idx -> prevPost.top3[idx].classId != result.top3[idx].classId }
                )

            if (candidateChanged || blankChanged || handCountChanged || windowChanged || holdChanged || confChanged || top3Changed) {
                _translateState.update { prev ->
                    prev.copy(
                        activeHandCount = handCount,
                        postProcess = result,
                        windowFilledFrames = filledFrames
                    )
                }
            }
        }
    }

    private fun finalizeRecordedSample(gesture: UzslGesture, sequence: Array<FloatArray>) {
        _trainerState.update {
            it.copy(
                isRecording = false,
                recordedFrameCount = 0,
                statusMessage = "Обучение прототипа «${gesture.uzbekText}»…"
            )
        }
        viewModelScope.launch(Dispatchers.IO) {
            val activePipeline = pipeline ?: return@launch
            val embedding = activePipeline.registerRecordedSequence(gesture.classId, sequence)
            if (activePipeline.lexicon.getByClassId(gesture.classId) == null) {
                activePipeline.lexicon.registerCustomGesture(gesture)
            }
            datasetRepository.saveRecordedSample(gesture, sequence, embedding)
            _trainerState.update {
                it.copy(
                    statusMessage = "Сохранено: «${gesture.uzbekText}» (#${gesture.classId}) — активно в модели"
                )
            }
        }
    }

    // --- Trainer & Dataset Collector Actions ---

    fun onTrainerSearchChanged(query: String) {
        _trainerState.update { it.copy(searchQuery = query) }
        refreshTrainerLexiconFilter()
    }

    fun onTrainerCategorySelected(category: GestureCategory) {
        _trainerState.update { it.copy(selectedCategory = category) }
        refreshTrainerLexiconFilter()
    }

    fun selectTrainerGesture(gesture: UzslGesture) {
        _trainerState.update {
            it.copy(
                targetGesture = gesture,
                statusMessage = null
            )
        }
    }

    fun startRecordingSelectedGesture() {
        val target = _trainerState.value.targetGesture ?: return
        synchronized(recordingLock) {
            recordingFrames.clear()
        }
        _trainerState.update {
            it.copy(
                isRecording = true,
                recordedFrameCount = 0,
                statusMessage = "Покажите жест «${target.uzbekText}» (32 кадра)…"
            )
        }
    }

    fun cancelRecordingGesture() {
        if (!_trainerState.value.isRecording) return
        synchronized(recordingLock) {
            recordingFrames.clear()
        }
        _trainerState.update {
            it.copy(
                isRecording = false,
                recordedFrameCount = 0,
                statusMessage = "Запись отменена"
            )
        }
    }

    fun createCustomGestureAndSelect(uzbekText: String, russianHint: String, category: GestureCategory) {
        val activePipeline = pipeline ?: return
        val cleanedUz = PhraseNoteRepository.sanitizeText(uzbekText, 80)
        if (cleanedUz.isEmpty()) return
        val cleanedHint = PhraseNoteRepository.sanitizeText(russianHint, 120).ifEmpty { cleanedUz }
        val safeCategory = if (category == GestureCategory.ALL) GestureCategory.EVERYDAY else category
        val newClassId = activePipeline.lexicon.nextCustomClassId()
        val gesture = UzslGesture(
            classId = newClassId,
            id = "custom_$newClassId",
            uzbekText = cleanedUz,
            russianHint = cleanedHint,
            category = safeCategory,
            instruction = "Пользовательский жест UzSL",
            isDynamic = true,
            isCustomUserTrained = true
        )
        activePipeline.lexicon.registerCustomGesture(gesture)
        _translateState.update { it.copy(lexiconSize = activePipeline.lexicon.size) }
        _trainerState.update {
            it.copy(
                targetGesture = gesture,
                statusMessage = "Создан класс #$newClassId «$cleanedUz». Нажмите «Записать 32 кадра»."
            )
        }
        refreshTrainerLexiconFilter()
    }

    fun deleteRecordedSample(sampleId: Long) {
        viewModelScope.launch {
            datasetRepository.deleteSample(sampleId)
        }
    }

    fun exportDatasetForTflite() {
        viewModelScope.launch {
            try {
                val file = datasetRepository.exportDatasetJson()
                _trainerState.update {
                    it.copy(
                        lastExportedPath = file.absolutePath,
                        statusMessage = "Датасет экспортирован: ${file.name}"
                    )
                }
            } catch (e: Throwable) {
                _trainerState.update {
                    it.copy(statusMessage = "Ошибка экспорта: ${e.localizedMessage}")
                }
            }
        }
    }

    fun searchLexicon(
        query: String,
        category: GestureCategory = GestureCategory.ALL,
        coreOnly: Boolean = false
    ): List<UzslGesture> {
        val lex = pipeline?.lexicon ?: return emptyList()
        return lex.filter(query, category, liveOnly = false, coreOnly = coreOnly).take(140)
    }

    private fun refreshTrainerLexiconFilter() {
        val lex = pipeline?.lexicon ?: return
        val state = _trainerState.value
        val results = lex.filter(state.searchQuery, state.selectedCategory).take(160)
        _trainerState.update { current ->
            current.copy(
                filteredLexicon = results,
                targetGesture = current.targetGesture ?: results.firstOrNull()
            )
        }
    }

    // --- Camera & Calibration Actions ---

    fun toggleCameraFacing() {
        val next = !_translateState.value.useFrontCamera
        pipeline?.reset()
        viewModelScope.launch { settingsRepository.setUseFrontCamera(next) }
    }

    fun toggleTabletopFlip() {
        pipeline?.reset()
        viewModelScope.launch {
            settingsRepository.updateCalibration { it.copy(tabletopFlipped = !it.tabletopFlipped) }
        }
    }

    fun toggleMirrorPreview() {
        viewModelScope.launch {
            settingsRepository.updateCalibration { it.copy(mirrorPreview = !it.mirrorPreview) }
        }
    }

    fun toggleSkeletonOverlay() {
        viewModelScope.launch {
            settingsRepository.updateCalibration { it.copy(showSkeleton = !it.showSkeleton) }
        }
    }

    fun toggleRussianHints() {
        viewModelScope.launch {
            settingsRepository.updateCalibration { it.copy(showRussianHints = !it.showRussianHints) }
        }
    }

    fun toggleFullVocabularyLiveMode() {
        pipeline?.reset()
        viewModelScope.launch {
            settingsRepository.updateCalibration {
                it.copy(fullVocabularyLiveMode = !it.fullVocabularyLiveMode)
            }
        }
    }

    fun updateConfidenceThreshold(value: Float) {
        viewModelScope.launch {
            settingsRepository.updateCalibration {
                it.copy(confidenceThreshold = value.coerceIn(0.35f, 0.95f))
            }
        }
    }

    fun updateHoldFrames(frames: Int) {
        viewModelScope.launch {
            settingsRepository.updateCalibration {
                it.copy(holdFramesRequired = frames.coerceIn(3, 16))
            }
        }
    }

    fun updateWindowSizeFrames(frames: Int) {
        viewModelScope.launch {
            settingsRepository.updateCalibration {
                it.copy(windowSizeFrames = frames.coerceIn(30, 60))
            }
        }
    }

    fun updateEmaAlpha(alpha: Float) {
        viewModelScope.launch {
            settingsRepository.updateCalibration {
                it.copy(emaAlpha = alpha.coerceIn(0.15f, 0.75f))
            }
        }
    }

    fun updateBlankFilterThreshold(threshold: Float) {
        viewModelScope.launch {
            settingsRepository.updateCalibration {
                it.copy(blankFilterThreshold = threshold.coerceIn(0.20f, 0.80f))
            }
        }
    }

    fun updateCooldownMs(cooldownMs: Long) {
        viewModelScope.launch {
            settingsRepository.updateCalibration {
                it.copy(cooldownMs = cooldownMs.coerceIn(600L, 4000L))
            }
        }
    }

    fun resetCalibrationDefaults() {
        viewModelScope.launch {
            settingsRepository.updateCalibration { CalibrationConfig() }
        }
    }

    fun toggleAutoSpeak() {
        val next = !_translateState.value.autoSpeakEnabled
        viewModelScope.launch { settingsRepository.setAutoSpeak(next) }
    }

    fun clearPhrase() {
        pipeline?.reset()
        val lex = pipeline?.lexicon
        _translateState.update {
            it.copy(
                committedWords = emptyList(),
                assembledPhrase = "",
                russianSummary = "",
                smartSuggestions = if (lex != null) UzslSmartContextEngine.suggestNextGestures(emptyList(), lex) else emptyList()
            )
        }
    }

    fun removeLastWord() {
        val lex = pipeline?.lexicon
        _translateState.update { current ->
            if (current.committedWords.isEmpty()) current
            else {
                val updated = current.committedWords.dropLast(1)
                current.copy(
                    committedWords = updated,
                    assembledPhrase = UzslPhraseAssembler.assembleUzbekPhrase(updated),
                    russianSummary = UzslPhraseAssembler.assembleRussianSummary(updated),
                    smartSuggestions = if (lex != null) UzslSmartContextEngine.suggestNextGestures(updated, lex) else current.smartSuggestions
                )
            }
        }
    }

    fun appendDictionaryGesture(gesture: UzslGesture) {
        val lex = pipeline?.lexicon
        _translateState.update { current ->
            val updated = (current.committedWords + gesture).takeLast(28)
            current.copy(
                committedWords = updated,
                assembledPhrase = UzslPhraseAssembler.assembleUzbekPhrase(updated),
                russianSummary = UzslPhraseAssembler.assembleRussianSummary(updated),
                smartSuggestions = if (lex != null) UzslSmartContextEngine.suggestNextGestures(updated, lex) else current.smartSuggestions,
                lastCommittedTimestamp = System.currentTimeMillis()
            )
        }
        if (_translateState.value.autoSpeakEnabled) {
            ttsManager.speak(gesture.uzbekText, utteranceId = "dict_${gesture.classId}")
        }
    }

    fun speakCurrentPhrase() {
        val phrase = _translateState.value.currentPhrase
        if (phrase.isNotBlank()) {
            ttsManager.speak(phrase, utteranceId = "live_phrase")
        }
    }

    fun speakNote(note: PhraseNoteEntity) {
        val utteranceId = "note_${note.id}"
        if (ttsState.value.isSpeaking && ttsState.value.speakingUtteranceId == utteranceId) {
            ttsManager.stop()
        } else {
            ttsManager.speak(note.phraseText, utteranceId = utteranceId)
        }
    }

    fun testVoice(sampleText: String = "Salom! Rahmat, hammasi yaxshi.") {
        ttsManager.speak(sampleText, utteranceId = "voice_test")
    }

    fun stopSpeaking() {
        ttsManager.stop()
    }

    fun selectVoice(voiceName: String?) {
        ttsManager.selectVoice(voiceName)
        viewModelScope.launch { settingsRepository.setPreferredVoice(voiceName) }
    }

    fun savePhraseNote(phraseText: String, note: String, tag: String, onSaved: () -> Unit = {}) {
        val trimmed = phraseText.trim()
        if (trimmed.isEmpty()) return
        viewModelScope.launch {
            noteRepository.savePhraseNote(
                phraseText = trimmed,
                note = note,
                tag = tag
            )
            onSaved()
        }
    }

    fun deleteNote(id: Long) {
        viewModelScope.launch { noteRepository.deleteNote(id) }
    }

    fun onNotesTagSelected(tag: String) {
        _selectedTag.value = tag
    }

    fun onNotesSearchChanged(query: String) {
        _searchQuery.value = query
    }

    override fun onCleared() {
        super.onCleared()
        pipeline?.engine?.close()
        ttsManager.shutdown()
    }

    companion object {
        private const val TAG = "ImoSignViewModel"
    }
}
