package com.example

import android.Manifest
import android.content.pm.PackageManager
import android.graphics.Color
import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.SystemBarStyle
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import androidx.compose.animation.AnimatedContentTransitionScope
import androidx.compose.animation.core.tween
import androidx.compose.animation.fadeIn
import androidx.compose.animation.fadeOut
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.ui.platform.LocalContext
import androidx.core.content.ContextCompat
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import androidx.lifecycle.viewmodel.compose.viewModel
import androidx.navigation.compose.NavHost
import androidx.navigation.compose.composable
import androidx.navigation.compose.rememberNavController
import com.example.ui.screens.NotesScreen
import com.example.ui.screens.TrainerScreen
import com.example.ui.screens.TranslateScreen
import com.example.ui.theme.ImoSignTheme
import com.example.viewmodel.ImoSignViewModel

const val ROUTE_TRANSLATE = "translate"
const val ROUTE_NOTES = "notes"
const val ROUTE_TRAINER = "trainer"

class MainActivity : ComponentActivity() {
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        window.decorView.filterTouchesWhenObscured = true
        enableEdgeToEdge(
            statusBarStyle = SystemBarStyle.dark(Color.TRANSPARENT),
            navigationBarStyle = SystemBarStyle.dark(Color.TRANSPARENT)
        )
        setContent {
            ImoSignTheme {
                ImoSignApp()
            }
        }
    }
}

@Composable
fun ImoSignApp(
    viewModel: ImoSignViewModel = viewModel()
) {
    val context = LocalContext.current
    val navController = rememberNavController()

    NavHost(
        navController = navController,
        startDestination = ROUTE_TRANSLATE
    ) {
        composable(
            route = ROUTE_TRANSLATE,
            enterTransition = { fadeIn(animationSpec = tween(220)) },
            exitTransition = { fadeOut(animationSpec = tween(200)) }
        ) {
            val translateState by viewModel.translateState.collectAsStateWithLifecycle()
            val ttsState by viewModel.ttsState.collectAsStateWithLifecycle()
            TranslateScreen(
                uiState = translateState,
                ttsState = ttsState,
                liveHolisticFrame = viewModel.liveHolisticFrame,
                searchLexicon = viewModel::searchLexicon,
                onHolisticFrame = viewModel::onHolisticFrame,
                onTrackerStatusChanged = viewModel::onTrackerStatusChanged,
                onSwitchCamera = viewModel::toggleCameraFacing,
                onToggleTabletop = viewModel::toggleTabletopFlip,
                onToggleMirror = viewModel::toggleMirrorPreview,
                onToggleSkeleton = viewModel::toggleSkeletonOverlay,
                onToggleRussianHints = viewModel::toggleRussianHints,
                onToggleFullVocabulary = viewModel::toggleFullVocabularyLiveMode,
                onConfidenceChange = viewModel::updateConfidenceThreshold,
                onHoldFramesChange = viewModel::updateHoldFrames,
                onWindowFramesChange = viewModel::updateWindowSizeFrames,
                onEmaAlphaChange = viewModel::updateEmaAlpha,
                onBlankFilterChange = viewModel::updateBlankFilterThreshold,
                onCooldownChange = viewModel::updateCooldownMs,
                onResetCalibration = viewModel::resetCalibrationDefaults,
                onInsertGesture = viewModel::appendDictionaryGesture,
                onToggleAutoSpeak = viewModel::toggleAutoSpeak,
                onSpeakPhrase = viewModel::speakCurrentPhrase,
                onStopSpeaking = viewModel::stopSpeaking,
                onSelectVoice = viewModel::selectVoice,
                onTestVoice = { viewModel.testVoice() },
                onUndoWord = viewModel::removeLastWord,
                onClearPhrase = viewModel::clearPhrase,
                onSaveNote = viewModel::savePhraseNote,
                onOpenTrainer = {
                    navController.navigate(ROUTE_TRAINER) {
                        launchSingleTop = true
                    }
                },
                onOpenNotes = {
                    navController.navigate(ROUTE_NOTES) {
                        launchSingleTop = true
                    }
                }
            )
        }

        composable(
            route = ROUTE_TRAINER,
            enterTransition = {
                slideIntoContainer(
                    towards = AnimatedContentTransitionScope.SlideDirection.Up,
                    animationSpec = tween(260)
                ) + fadeIn(animationSpec = tween(220))
            },
            popExitTransition = {
                slideOutOfContainer(
                    towards = AnimatedContentTransitionScope.SlideDirection.Down,
                    animationSpec = tween(240)
                ) + fadeOut(animationSpec = tween(180))
            }
        ) {
            val translateState by viewModel.translateState.collectAsStateWithLifecycle()
            val trainerState by viewModel.trainerState.collectAsStateWithLifecycle()
            val hasCameraPermission = ContextCompat.checkSelfPermission(
                context,
                Manifest.permission.CAMERA
            ) == PackageManager.PERMISSION_GRANTED
            TrainerScreen(
                translateState = translateState,
                trainerState = trainerState,
                liveHolisticFrame = viewModel.liveHolisticFrame,
                hasCameraPermission = hasCameraPermission,
                onHolisticFrame = viewModel::onHolisticFrame,
                onTrackerStatusChanged = viewModel::onTrackerStatusChanged,
                onNavigateBack = {
                    viewModel.cancelRecordingGesture()
                    navController.popBackStack()
                },
                onSearchChanged = viewModel::onTrainerSearchChanged,
                onCategorySelected = viewModel::onTrainerCategorySelected,
                onSelectGesture = viewModel::selectTrainerGesture,
                onStartRecording = viewModel::startRecordingSelectedGesture,
                onCancelRecording = viewModel::cancelRecordingGesture,
                onCreateCustomGesture = viewModel::createCustomGestureAndSelect,
                onDeleteSample = viewModel::deleteRecordedSample,
                onExportDataset = viewModel::exportDatasetForTflite
            )
        }

        composable(
            route = ROUTE_NOTES,
            enterTransition = {
                slideIntoContainer(
                    towards = AnimatedContentTransitionScope.SlideDirection.Start,
                    animationSpec = tween(260)
                ) + fadeIn(animationSpec = tween(220))
            },
            popExitTransition = {
                slideOutOfContainer(
                    towards = AnimatedContentTransitionScope.SlideDirection.End,
                    animationSpec = tween(240)
                ) + fadeOut(animationSpec = tween(180))
            }
        ) {
            val notesState by viewModel.notesUiState.collectAsStateWithLifecycle()
            val ttsState by viewModel.ttsState.collectAsStateWithLifecycle()
            NotesScreen(
                uiState = notesState,
                ttsState = ttsState,
                onNavigateBack = { navController.popBackStack() },
                onSearchChanged = viewModel::onNotesSearchChanged,
                onTagSelected = viewModel::onNotesTagSelected,
                onSpeakNote = viewModel::speakNote,
                onDeleteNote = viewModel::deleteNote
            )
        }
    }
}
