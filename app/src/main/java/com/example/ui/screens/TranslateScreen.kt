package com.example.ui.screens

import android.Manifest
import android.content.Intent
import android.content.pm.PackageManager
import android.net.Uri
import android.provider.Settings
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.animation.AnimatedVisibility
import androidx.compose.animation.core.Spring
import androidx.compose.animation.core.spring
import androidx.compose.animation.fadeIn
import androidx.compose.animation.fadeOut
import androidx.compose.animation.scaleIn
import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.WindowInsets
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.navigationBarsPadding
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.statusBarsPadding
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.layout.widthIn
import androidx.compose.foundation.lazy.LazyRow
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.automirrored.rounded.Backspace
import androidx.compose.material.icons.automirrored.rounded.VolumeOff
import androidx.compose.material.icons.automirrored.rounded.VolumeUp
import androidx.compose.material.icons.rounded.AutoAwesome
import androidx.compose.material.icons.rounded.BookmarkAdd
import androidx.compose.material.icons.rounded.Bookmarks
import androidx.compose.material.icons.rounded.Cameraswitch
import androidx.compose.material.icons.rounded.DeleteSweep
import androidx.compose.material.icons.rounded.Flip
import androidx.compose.material.icons.rounded.GraphicEq
import androidx.compose.material.icons.rounded.ModelTraining
import androidx.compose.material.icons.rounded.RecordVoiceOver
import androidx.compose.material.icons.rounded.ScreenRotationAlt
import androidx.compose.material.icons.rounded.Settings
import androidx.compose.material.icons.rounded.Stop
import androidx.compose.material.icons.rounded.Tune
import androidx.compose.material.icons.rounded.Videocam
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.Icon
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Scaffold
import androidx.compose.material3.SnackbarHost
import androidx.compose.material3.SnackbarHostState
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.material3.minimumInteractiveComponentSize
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.core.content.ContextCompat
import com.example.R
import com.example.ml.GestureCategory
import com.example.ml.HolisticFrame
import com.example.ml.TrackerStatus
import com.example.ml.UzslGesture
import com.example.tts.TtsUiState
import com.example.ui.camera.CameraHandPreview
import com.example.ui.components.GestureHoldRing
import com.example.ui.components.LiquidGlassAtmosphereBackground
import com.example.ui.components.LiquidGlassBadge
import com.example.ui.components.LiquidGlassIconButton
import com.example.ui.components.LiquidGlassPill
import com.example.ui.components.LiquidGlassSurface
import com.example.ui.theme.AmberGlass
import com.example.ui.theme.CoralGlass
import com.example.ui.theme.GlacierMist
import com.example.ui.theme.GlacierWhite
import com.example.ui.theme.GlassHighlightBottom
import com.example.ui.theme.GlassHighlightTop
import com.example.ui.theme.GlassScrimDark
import com.example.ui.theme.GlassScrimMedium
import com.example.ui.theme.ObsidianDeep
import com.example.ui.theme.SamarkandTeal
import com.example.ui.theme.SamarkandTealContainer
import com.example.viewmodel.TranslateUiState
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.launch
import java.util.Locale
import kotlin.math.roundToInt

private val CameraViewportScrimBrush = Brush.verticalGradient(
    0.0f to ObsidianDeep.copy(alpha = 0.58f),
    0.24f to Color.Transparent,
    0.62f to Color.Transparent,
    1.0f to ObsidianDeep.copy(alpha = 0.72f)
)
private val SaveButtonBorderBrush = Brush.linearGradient(
    listOf(GlassHighlightTop, GlassHighlightBottom)
)

@Composable
fun TranslateScreen(
    uiState: TranslateUiState,
    ttsState: TtsUiState,
    liveHolisticFrame: StateFlow<HolisticFrame?>,
    searchLexicon: (String, GestureCategory, Boolean) -> List<UzslGesture>,
    onHolisticFrame: (HolisticFrame) -> Unit,
    onTrackerStatusChanged: (TrackerStatus, String?) -> Unit,
    onSwitchCamera: () -> Unit,
    onToggleTabletop: () -> Unit,
    onToggleMirror: () -> Unit,
    onToggleSkeleton: () -> Unit,
    onToggleRussianHints: () -> Unit,
    onToggleFullVocabulary: () -> Unit,
    onConfidenceChange: (Float) -> Unit,
    onHoldFramesChange: (Int) -> Unit,
    onWindowFramesChange: (Int) -> Unit,
    onEmaAlphaChange: (Float) -> Unit,
    onBlankFilterChange: (Float) -> Unit,
    onCooldownChange: (Long) -> Unit,
    onResetCalibration: () -> Unit,
    onInsertGesture: (UzslGesture) -> Unit,
    onToggleAutoSpeak: () -> Unit,
    onSpeakPhrase: () -> Unit,
    onStopSpeaking: () -> Unit,
    onSelectVoice: (String?) -> Unit,
    onTestVoice: () -> Unit,
    onUndoWord: () -> Unit,
    onClearPhrase: () -> Unit,
    onSaveNote: (phrase: String, note: String, tag: String, onSaved: () -> Unit) -> Unit,
    onOpenTrainer: () -> Unit,
    onOpenNotes: () -> Unit
) {
    val context = LocalContext.current
    val scope = rememberCoroutineScope()
    val snackbarHostState = remember { SnackbarHostState() }
    val savedToastText = stringResource(R.string.notes_saved_toast)

    var hasCameraPermission by remember {
        mutableStateOf(
            ContextCompat.checkSelfPermission(context, Manifest.permission.CAMERA) ==
                PackageManager.PERMISSION_GRANTED
        )
    }
    var permissionDeniedOnce by remember { mutableStateOf(false) }

    val cameraPermissionLauncher = rememberLauncherForActivityResult(
        contract = ActivityResultContracts.RequestPermission()
    ) { granted ->
        hasCameraPermission = granted
        if (!granted) {
            permissionDeniedOnce = true
        }
    }

    LaunchedEffect(Unit) {
        if (!hasCameraPermission) {
            cameraPermissionLauncher.launch(Manifest.permission.CAMERA)
        }
    }

    var showSaveDialog by remember { mutableStateOf(false) }
    var showCalibrationSheet by remember { mutableStateOf(false) }
    var showVoiceSheet by remember { mutableStateOf(false) }

    Scaffold(
        containerColor = ObsidianDeep,
        contentWindowInsets = WindowInsets(0, 0, 0, 0),
        snackbarHost = {
            SnackbarHost(
                hostState = snackbarHostState,
                modifier = Modifier.navigationBarsPadding()
            )
        }
    ) { _ ->
        Box(modifier = Modifier.fillMaxSize()) {
            if (hasCameraPermission) {
                CameraHandPreview(
                    useFrontCamera = uiState.useFrontCamera,
                    calibration = uiState.calibration,
                    holisticFrameFlow = liveHolisticFrame,
                    holdProgress = uiState.postProcess.holdProgress,
                    onHolisticFrame = onHolisticFrame,
                    onTrackerStatusChanged = onTrackerStatusChanged,
                    modifier = Modifier.fillMaxSize()
                )
                Box(
                    modifier = Modifier
                        .fillMaxSize()
                        .background(CameraViewportScrimBrush)
                )
            } else {
                LiquidGlassAtmosphereBackground(modifier = Modifier.fillMaxSize())
            }

            Column(
                modifier = Modifier
                    .fillMaxSize()
                    .statusBarsPadding()
                    .navigationBarsPadding()
                    .padding(horizontal = 16.dp, vertical = 12.dp),
                verticalArrangement = Arrangement.SpaceBetween,
                horizontalAlignment = Alignment.CenterHorizontally
            ) {
                TopGlassControlBar(
                    uiState = uiState,
                    hasCameraPermission = hasCameraPermission,
                    onSwitchCamera = onSwitchCamera,
                    onToggleTabletop = onToggleTabletop,
                    onToggleMirror = onToggleMirror,
                    onOpenCalibration = { showCalibrationSheet = true },
                    onOpenTrainer = onOpenTrainer,
                    onOpenNotes = onOpenNotes
                )

                Box(
                    modifier = Modifier
                        .weight(1f)
                        .fillMaxWidth(),
                    contentAlignment = Alignment.Center
                ) {
                    if (!hasCameraPermission) {
                        CameraPermissionGlassCard(
                            deniedOnce = permissionDeniedOnce,
                            onRequestPermission = {
                                cameraPermissionLauncher.launch(Manifest.permission.CAMERA)
                            },
                            onOpenAppSettings = {
                                val intent = Intent(
                                    Settings.ACTION_APPLICATION_DETAILS_SETTINGS,
                                    Uri.fromParts("package", context.packageName, null)
                                )
                                context.startActivity(intent)
                            }
                        )
                    } else {
                        val candidate = uiState.postProcess.candidate
                        this@Column.AnimatedVisibility(
                            visible = candidate != null && !uiState.postProcess.isBlankFiltered,
                            enter = fadeIn() + scaleIn(
                                initialScale = 0.92f,
                                animationSpec = spring(stiffness = Spring.StiffnessMediumLow)
                            ),
                            exit = fadeOut(),
                            modifier = Modifier
                                .align(Alignment.BottomCenter)
                                .padding(bottom = 14.dp)
                        ) {
                            if (candidate != null) {
                                val alternatives = uiState.postProcess.top3
                                    .drop(1)
                                    .mapNotNull { it.gesture }
                                    .take(2)
                                LiveCandidateGlassPill(
                                    gesture = candidate,
                                    confidence = uiState.postProcess.confidence,
                                    holdProgress = uiState.postProcess.holdProgress,
                                    showRussianHint = uiState.calibration.showRussianHints,
                                    alternatives = alternatives,
                                    onSelectAlternative = onInsertGesture
                                )
                            }
                        }
                    }
                }

                TranslationGlassCard(
                    uiState = uiState,
                    ttsState = ttsState,
                    onOpenVoicePicker = { showVoiceSheet = true },
                    onToggleAutoSpeak = onToggleAutoSpeak,
                    onSpeakClick = {
                        if (ttsState.isSpeaking) onStopSpeaking() else onSpeakPhrase()
                    },
                    onInsertGesture = onInsertGesture,
                    onUndoWord = onUndoWord,
                    onClearPhrase = onClearPhrase,
                    onSaveClick = { showSaveDialog = true },
                    modifier = Modifier.widthIn(max = 600.dp)
                )
            }
        }
    }

    if (showSaveDialog) {
        SavePhraseNoteDialog(
            initialPhrase = uiState.currentPhrase,
            onDismiss = { showSaveDialog = false },
            onConfirmSave = { phrase, note, tag ->
                onSaveNote(phrase, note, tag) {
                    showSaveDialog = false
                    scope.launch {
                        snackbarHostState.showSnackbar(savedToastText)
                    }
                }
            }
        )
    }

    if (showCalibrationSheet) {
        CalibrationAndDictionarySheet(
            calibration = uiState.calibration,
            lexiconSize = uiState.lexiconSize,
            backendName = uiState.neuralBackendName,
            searchLexicon = searchLexicon,
            onConfidenceChange = onConfidenceChange,
            onHoldFramesChange = onHoldFramesChange,
            onWindowFramesChange = onWindowFramesChange,
            onEmaAlphaChange = onEmaAlphaChange,
            onBlankFilterChange = onBlankFilterChange,
            onCooldownChange = onCooldownChange,
            onToggleSkeleton = onToggleSkeleton,
            onToggleTabletop = onToggleTabletop,
            onToggleMirror = onToggleMirror,
            onToggleRussianHints = onToggleRussianHints,
            onToggleFullVocabulary = onToggleFullVocabulary,
            onResetDefaults = onResetCalibration,
            onInsertGesture = { gesture -> onInsertGesture(gesture) },
            onDismiss = { showCalibrationSheet = false }
        )
    }

    if (showVoiceSheet) {
        VoicePickerSheet(
            ttsState = ttsState,
            onSelectVoice = onSelectVoice,
            onTestVoice = onTestVoice,
            onDismiss = { showVoiceSheet = false }
        )
    }
}

@Composable
private fun TopGlassControlBar(
    uiState: TranslateUiState,
    hasCameraPermission: Boolean,
    onSwitchCamera: () -> Unit,
    onToggleTabletop: () -> Unit,
    onToggleMirror: () -> Unit,
    onOpenCalibration: () -> Unit,
    onOpenTrainer: () -> Unit,
    onOpenNotes: () -> Unit
) {
    Column(
        modifier = Modifier
            .fillMaxWidth()
            .widthIn(max = 680.dp),
        verticalArrangement = Arrangement.spacedBy(10.dp)
    ) {
        Row(
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.SpaceBetween,
            verticalAlignment = Alignment.CenterVertically
        ) {
            LiquidGlassSurface(
                shape = RoundedCornerShape(24.dp),
                scrimColor = GlassScrimMedium,
                contentPadding = PaddingValues(horizontal = 14.dp, vertical = 9.dp)
            ) {
                Row(
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.spacedBy(10.dp)
                ) {
                    val activeHands = uiState.activeHandCount
                    val statusDotColor = when {
                        !hasCameraPermission -> GlacierMist
                        uiState.trackerStatus == TrackerStatus.ERROR -> CoralGlass
                        uiState.trackerStatus == TrackerStatus.INITIALIZING -> AmberGlass
                        activeHands > 0 -> SamarkandTeal
                        else -> GlacierWhite.copy(alpha = 0.65f)
                    }
                    Box(
                        modifier = Modifier
                            .size(9.dp)
                            .clip(CircleShape)
                            .background(statusDotColor)
                    )
                    Column {
                        Text(
                            text = "${stringResource(R.string.app_name)} · ${uiState.lexiconSize}",
                            style = MaterialTheme.typography.titleSmall,
                            color = GlacierWhite
                        )
                        val statusLabel = when {
                            !hasCameraPermission -> stringResource(R.string.mode_offline_badge)
                            uiState.trackerStatus == TrackerStatus.ERROR ->
                                uiState.trackerError ?: stringResource(R.string.status_model_error)
                            uiState.trackerStatus == TrackerStatus.INITIALIZING ->
                                stringResource(R.string.status_model_loading)
                            activeHands > 0 -> {
                                val ms = String.format(Locale.US, "%.1f", uiState.postProcess.inferenceTimeMs)
                                "Рук: $activeHands · $ms мс"
                            }
                            else -> stringResource(R.string.status_tracking_ready)
                        }
                        Text(
                            text = statusLabel,
                            style = MaterialTheme.typography.labelSmall,
                            color = GlacierMist,
                            maxLines = 1,
                            overflow = TextOverflow.Ellipsis
                        )
                    }
                }
            }

            LiquidGlassPill(
                onClick = onOpenNotes,
                contentPadding = PaddingValues(horizontal = 14.dp, vertical = 10.dp),
                testTag = "open_notes_button"
            ) {
                Icon(
                    imageVector = Icons.Rounded.Bookmarks,
                    contentDescription = stringResource(R.string.cd_open_notes),
                    tint = SamarkandTeal,
                    modifier = Modifier.size(19.dp)
                )
                Spacer(modifier = Modifier.width(6.dp))
                Text(
                    text = stringResource(R.string.btn_notes),
                    style = MaterialTheme.typography.labelLarge,
                    color = GlacierWhite
                )
                if (uiState.notesCount > 0) {
                    Spacer(modifier = Modifier.width(6.dp))
                    Box(
                        modifier = Modifier
                            .clip(CircleShape)
                            .background(SamarkandTeal)
                            .padding(horizontal = 6.dp, vertical = 1.dp),
                        contentAlignment = Alignment.Center
                    ) {
                        Text(
                            text = uiState.notesCount.toString(),
                            style = MaterialTheme.typography.labelSmall,
                            color = ObsidianDeep
                        )
                    }
                }
            }
        }

        Row(
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.SpaceBetween,
            verticalAlignment = Alignment.CenterVertically
        ) {
            Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                LiquidGlassBadge(
                    text = "${stringResource(R.string.mode_offline_badge)} · ${uiState.windowFilledFrames}/${uiState.calibration.windowSizeFrames}",
                    dotColor = SamarkandTeal,
                    accentColor = SamarkandTeal
                )
                if (uiState.calibration.tabletopFlipped) {
                    LiquidGlassBadge(
                        text = stringResource(R.string.mode_tabletop_active),
                        dotColor = AmberGlass,
                        accentColor = AmberGlass,
                        onClick = onToggleTabletop
                    )
                }
            }

            Row(horizontalArrangement = Arrangement.spacedBy(6.dp)) {
                if (hasCameraPermission) {
                    LiquidGlassIconButton(
                        icon = Icons.Rounded.Cameraswitch,
                        contentDescription = stringResource(R.string.cd_switch_camera),
                        onClick = onSwitchCamera,
                        testTag = "switch_camera_button"
                    )
                    LiquidGlassIconButton(
                        icon = Icons.Rounded.ScreenRotationAlt,
                        contentDescription = stringResource(R.string.cd_toggle_tabletop),
                        onClick = onToggleTabletop,
                        active = uiState.calibration.tabletopFlipped,
                        activeTint = AmberGlass,
                        testTag = "toggle_tabletop_button"
                    )
                    LiquidGlassIconButton(
                        icon = Icons.Rounded.Flip,
                        contentDescription = stringResource(R.string.cd_toggle_mirror),
                        onClick = onToggleMirror,
                        active = uiState.calibration.mirrorPreview,
                        testTag = "toggle_mirror_button"
                    )
                }
                LiquidGlassIconButton(
                    icon = Icons.Rounded.ModelTraining,
                    contentDescription = stringResource(R.string.cd_open_trainer),
                    onClick = onOpenTrainer,
                    active = uiState.customSamplesCount > 0,
                    testTag = "open_trainer_button"
                )
                LiquidGlassIconButton(
                    icon = Icons.Rounded.Tune,
                    contentDescription = stringResource(R.string.cd_open_calibration),
                    onClick = onOpenCalibration,
                    testTag = "open_calibration_button"
                )
            }
        }
    }
}

@Composable
private fun LiveCandidateGlassPill(
    gesture: UzslGesture,
    confidence: Float,
    holdProgress: Float,
    showRussianHint: Boolean,
    alternatives: List<UzslGesture> = emptyList(),
    onSelectAlternative: (UzslGesture) -> Unit = {}
) {
    Column(
        horizontalAlignment = Alignment.CenterHorizontally,
        verticalArrangement = Arrangement.spacedBy(8.dp)
    ) {
        LiquidGlassSurface(
            shape = RoundedCornerShape(30.dp),
            scrimColor = GlassScrimDark,
            accentGlow = if (holdProgress >= 0.99f) SamarkandTeal else AmberGlass,
            contentPadding = PaddingValues(horizontal = 16.dp, vertical = 10.dp)
        ) {
            Row(
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.spacedBy(12.dp)
            ) {
                Box(contentAlignment = Alignment.Center) {
                    GestureHoldRing(progress = holdProgress, size = 38.dp)
                    Text(
                        text = "${(confidence * 100).roundToInt()}",
                        style = MaterialTheme.typography.labelSmall,
                        color = GlacierWhite
                    )
                }
                Column {
                    Text(
                        text = gesture.uzbekText,
                        style = MaterialTheme.typography.titleMedium,
                        color = GlacierWhite
                    )
                    if (showRussianHint) {
                        Text(
                            text = "${gesture.russianHint} · #${gesture.classId}",
                            style = MaterialTheme.typography.bodySmall,
                            color = SamarkandTeal
                        )
                    }
                }
            }
        }
        if (alternatives.isNotEmpty()) {
            Row(
                horizontalArrangement = Arrangement.spacedBy(8.dp),
                verticalAlignment = Alignment.CenterVertically
            ) {
                alternatives.forEach { alt ->
                    LiquidGlassPill(
                        onClick = { onSelectAlternative(alt) },
                        active = false,
                        contentPadding = PaddingValues(horizontal = 12.dp, vertical = 6.dp),
                        testTag = "alt_candidate_${alt.classId}"
                    ) {
                        Text(
                            text = alt.uzbekText,
                            style = MaterialTheme.typography.labelMedium,
                            color = GlacierWhite,
                            maxLines = 1,
                            overflow = TextOverflow.Ellipsis
                        )
                    }
                }
            }
        }
    }
}

@Composable
private fun TranslationGlassCard(
    uiState: TranslateUiState,
    ttsState: TtsUiState,
    onOpenVoicePicker: () -> Unit,
    onToggleAutoSpeak: () -> Unit,
    onSpeakClick: () -> Unit,
    onInsertGesture: (UzslGesture) -> Unit,
    onUndoWord: () -> Unit,
    onClearPhrase: () -> Unit,
    onSaveClick: () -> Unit,
    modifier: Modifier = Modifier
) {
    val hasText = uiState.currentPhrase.isNotBlank()
    val scrollState = rememberScrollState()

    LaunchedEffect(uiState.currentPhrase) {
        scrollState.animateScrollTo(scrollState.maxValue)
    }

    LiquidGlassSurface(
        modifier = modifier.fillMaxWidth(),
        shape = RoundedCornerShape(32.dp),
        scrimColor = GlassScrimDark,
        accentGlow = if (ttsState.isSpeaking) SamarkandTeal else null,
        contentPadding = PaddingValues(18.dp)
    ) {
        Column(verticalArrangement = Arrangement.spacedBy(14.dp)) {
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.SpaceBetween,
                verticalAlignment = Alignment.CenterVertically
            ) {
                Row(
                    horizontalArrangement = Arrangement.spacedBy(8.dp),
                    verticalAlignment = Alignment.CenterVertically,
                    modifier = Modifier.weight(1f)
                ) {
                    LiquidGlassPill(
                        onClick = onOpenVoicePicker,
                        active = ttsState.hasUzbekVoice,
                        contentPadding = PaddingValues(horizontal = 12.dp, vertical = 8.dp),
                        testTag = "select_voice_button"
                    ) {
                        Icon(
                            imageVector = Icons.Rounded.RecordVoiceOver,
                            contentDescription = stringResource(R.string.cd_select_voice),
                            tint = if (ttsState.hasUzbekVoice) SamarkandTeal else AmberGlass,
                            modifier = Modifier.size(16.dp)
                        )
                        Spacer(modifier = Modifier.width(6.dp))
                        Text(
                            text = ttsState.activeLocaleLabel,
                            style = MaterialTheme.typography.labelMedium,
                            color = GlacierWhite,
                            maxLines = 1,
                            overflow = TextOverflow.Ellipsis
                        )
                    }

                    LiquidGlassPill(
                        onClick = onToggleAutoSpeak,
                        active = uiState.autoSpeakEnabled,
                        contentPadding = PaddingValues(horizontal = 12.dp, vertical = 8.dp),
                        testTag = "toggle_auto_speak_button"
                    ) {
                        Icon(
                            imageVector = if (uiState.autoSpeakEnabled) {
                                Icons.AutoMirrored.Rounded.VolumeUp
                            } else {
                                Icons.AutoMirrored.Rounded.VolumeOff
                            },
                            contentDescription = null,
                            tint = if (uiState.autoSpeakEnabled) SamarkandTeal else GlacierMist,
                            modifier = Modifier.size(16.dp)
                        )
                        Spacer(modifier = Modifier.width(5.dp))
                        Text(
                            text = stringResource(R.string.btn_auto_speak),
                            style = MaterialTheme.typography.labelLarge,
                            color = if (uiState.autoSpeakEnabled) SamarkandTeal else GlacierMist,
                            maxLines = 1,
                            overflow = TextOverflow.Ellipsis
                        )
                    }
                }

                Spacer(modifier = Modifier.width(8.dp))

                LiquidGlassIconButton(
                    icon = if (ttsState.isSpeaking) Icons.Rounded.Stop else Icons.Rounded.GraphicEq,
                    contentDescription = stringResource(
                        if (ttsState.isSpeaking) R.string.cd_stop_speaking else R.string.cd_speak_phrase
                    ),
                    onClick = onSpeakClick,
                    active = ttsState.isSpeaking,
                    enabled = hasText && ttsState.isReady,
                    activeTint = SamarkandTeal,
                    testTag = "speak_phrase_button"
                )
            }

            Column(
                modifier = Modifier
                    .fillMaxWidth()
                    .heightIn(min = 84.dp, max = 160.dp)
                    .verticalScroll(scrollState)
                    .padding(vertical = 2.dp),
                verticalArrangement = Arrangement.Center
            ) {
                if (hasText) {
                    Text(
                        text = uiState.currentPhrase,
                        style = MaterialTheme.typography.displaySmall,
                        color = GlacierWhite,
                        modifier = Modifier.testTag("recognized_phrase_text")
                    )
                    if (uiState.calibration.showRussianHints && uiState.russianSummary.isNotBlank()) {
                        Spacer(modifier = Modifier.height(6.dp))
                        Text(
                            text = uiState.russianSummary,
                            style = MaterialTheme.typography.bodyMedium,
                            color = GlacierMist
                        )
                    }
                } else {
                    Text(
                        text = stringResource(R.string.phrase_placeholder),
                        style = MaterialTheme.typography.headlineMedium,
                        color = GlacierMist.copy(alpha = 0.78f),
                        modifier = Modifier.testTag("phrase_placeholder_text")
                    )
                }
            }

            if (uiState.smartSuggestions.isNotEmpty()) {
                LazyRow(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.spacedBy(8.dp),
                    verticalAlignment = Alignment.CenterVertically
                ) {
                    items(
                        items = uiState.smartSuggestions,
                        key = { it.classId }
                    ) { suggestion ->
                        LiquidGlassPill(
                            onClick = { onInsertGesture(suggestion) },
                            contentPadding = PaddingValues(horizontal = 12.dp, vertical = 8.dp),
                            testTag = "smart_suggestion_${suggestion.classId}"
                        ) {
                            Icon(
                                imageVector = Icons.Rounded.AutoAwesome,
                                contentDescription = null,
                                tint = SamarkandTeal,
                                modifier = Modifier.size(14.dp)
                            )
                            Spacer(modifier = Modifier.width(5.dp))
                            Text(
                                text = suggestion.uzbekText,
                                style = MaterialTheme.typography.labelMedium,
                                color = GlacierWhite,
                                maxLines = 1,
                                overflow = TextOverflow.Ellipsis
                            )
                        }
                    }
                }
            }

            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.spacedBy(8.dp),
                verticalAlignment = Alignment.CenterVertically
            ) {
                LiquidGlassIconButton(
                    icon = Icons.AutoMirrored.Rounded.Backspace,
                    contentDescription = stringResource(R.string.cd_undo_word),
                    onClick = onUndoWord,
                    enabled = hasText,
                    testTag = "undo_word_button"
                )

                LiquidGlassPill(
                    onClick = onClearPhrase,
                    enabled = hasText,
                    modifier = Modifier.weight(0.9f),
                    contentPadding = PaddingValues(horizontal = 12.dp, vertical = 13.dp),
                    testTag = "clear_phrase_button"
                ) {
                    Icon(
                        imageVector = Icons.Rounded.DeleteSweep,
                        contentDescription = stringResource(R.string.cd_clear_phrase),
                        tint = if (hasText) GlacierWhite else GlacierMist.copy(alpha = 0.4f),
                        modifier = Modifier.size(18.dp)
                    )
                    Spacer(modifier = Modifier.width(6.dp))
                    Text(
                        text = stringResource(R.string.btn_clear),
                        style = MaterialTheme.typography.labelLarge,
                        color = if (hasText) GlacierWhite else GlacierMist.copy(alpha = 0.4f),
                        maxLines = 1,
                        overflow = TextOverflow.Ellipsis
                    )
                }

                Surface(
                    onClick = onSaveClick,
                    enabled = hasText,
                    shape = RoundedCornerShape(24.dp),
                    color = if (hasText) SamarkandTeal else SamarkandTealContainer.copy(alpha = 0.45f),
                    border = BorderStroke(1.dp, SaveButtonBorderBrush),
                    modifier = Modifier
                        .weight(1.35f)
                        .minimumInteractiveComponentSize()
                        .testTag("save_note_button")
                ) {
                    Row(
                        modifier = Modifier.padding(horizontal = 14.dp, vertical = 13.dp),
                        horizontalArrangement = Arrangement.Center,
                        verticalAlignment = Alignment.CenterVertically
                    ) {
                        Icon(
                            imageVector = Icons.Rounded.BookmarkAdd,
                            contentDescription = stringResource(R.string.cd_save_note),
                            tint = if (hasText) ObsidianDeep else GlacierMist.copy(alpha = 0.45f),
                            modifier = Modifier.size(19.dp)
                        )
                        Spacer(modifier = Modifier.width(6.dp))
                        Text(
                            text = stringResource(R.string.btn_save_to_notes),
                            style = MaterialTheme.typography.labelLarge,
                            color = if (hasText) ObsidianDeep else GlacierMist.copy(alpha = 0.45f),
                            maxLines = 1,
                            overflow = TextOverflow.Ellipsis
                        )
                    }
                }
            }
        }
    }
}

@Composable
private fun CameraPermissionGlassCard(
    deniedOnce: Boolean,
    onRequestPermission: () -> Unit,
    onOpenAppSettings: () -> Unit
) {
    LiquidGlassSurface(
        modifier = Modifier
            .fillMaxWidth()
            .widthIn(max = 440.dp)
            .padding(horizontal = 8.dp),
        shape = RoundedCornerShape(30.dp),
        scrimColor = GlassScrimDark,
        contentPadding = PaddingValues(24.dp)
    ) {
        Column(
            horizontalAlignment = Alignment.CenterHorizontally,
            verticalArrangement = Arrangement.spacedBy(14.dp)
        ) {
            Box(
                modifier = Modifier
                    .size(64.dp)
                    .clip(CircleShape)
                    .background(SamarkandTealContainer),
                contentAlignment = Alignment.Center
            ) {
                Icon(
                    imageVector = Icons.Rounded.Videocam,
                    contentDescription = null,
                    tint = SamarkandTeal,
                    modifier = Modifier.size(32.dp)
                )
            }
            Text(
                text = stringResource(R.string.camera_permission_title),
                style = MaterialTheme.typography.titleLarge,
                color = GlacierWhite,
                textAlign = TextAlign.Center
            )
            Text(
                text = stringResource(
                    if (deniedOnce) R.string.camera_permission_denied_hint
                    else R.string.camera_permission_body
                ),
                style = MaterialTheme.typography.bodyMedium,
                color = GlacierMist,
                textAlign = TextAlign.Center
            )
            Row(
                horizontalArrangement = Arrangement.spacedBy(10.dp),
                verticalAlignment = Alignment.CenterVertically
            ) {
                Button(
                    onClick = onRequestPermission,
                    shape = RoundedCornerShape(22.dp),
                    colors = ButtonDefaults.buttonColors(
                        containerColor = SamarkandTeal,
                        contentColor = ObsidianDeep
                    ),
                    modifier = Modifier
                        .minimumInteractiveComponentSize()
                        .testTag("grant_camera_button")
                ) {
                    Text(
                        text = stringResource(R.string.btn_grant_camera),
                        style = MaterialTheme.typography.labelLarge
                    )
                }
                if (deniedOnce) {
                    LiquidGlassPill(
                        onClick = onOpenAppSettings,
                        testTag = "open_settings_button"
                    ) {
                        Icon(
                            imageVector = Icons.Rounded.Settings,
                            contentDescription = null,
                            tint = GlacierWhite,
                            modifier = Modifier.size(18.dp)
                        )
                        Spacer(modifier = Modifier.width(6.dp))
                        Text(
                            text = stringResource(R.string.btn_open_settings),
                            style = MaterialTheme.typography.labelLarge,
                            color = GlacierWhite
                        )
                    }
                }
            }
        }
    }
}
