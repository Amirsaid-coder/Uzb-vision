package com.example.ui.camera

import android.os.Process
import android.util.Log
import android.util.Size as AndroidSize
import android.view.ViewGroup
import androidx.camera.core.CameraSelector
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.Preview
import androidx.camera.core.UseCase
import androidx.camera.core.resolutionselector.ResolutionSelector
import androidx.camera.core.resolutionselector.ResolutionStrategy
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.camera.view.PreviewView
import androidx.compose.animation.core.Spring
import androidx.compose.animation.core.animateFloatAsState
import androidx.compose.animation.core.spring
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberUpdatedState
import androidx.compose.runtime.setValue
import androidx.compose.ui.Modifier
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.StrokeCap
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.graphics.graphicsLayer
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.platform.LocalDensity
import androidx.compose.ui.unit.dp
import androidx.compose.ui.viewinterop.AndroidView
import androidx.core.content.ContextCompat
import androidx.lifecycle.compose.LocalLifecycleOwner
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import com.example.ml.CalibrationConfig
import com.example.ml.HandFrame
import com.example.ml.HandSkeletonConnections
import com.example.ml.HolisticFrame
import com.example.ml.MediaPipeHandTracker
import com.example.ml.TrackerStatus
import com.example.ui.theme.AmberGlass
import com.example.ui.theme.GlacierMist
import com.example.ui.theme.GlacierWhite
import com.example.ui.theme.SamarkandTeal
import kotlinx.coroutines.flow.StateFlow
import java.util.concurrent.Executors
import kotlin.math.max

private val PrimaryGlowLineColor = SamarkandTeal.copy(alpha = 0.28f)
private val SecondaryGlowLineColor = GlacierMist.copy(alpha = 0.28f)
private val CoreLineColor = GlacierWhite.copy(alpha = 0.86f)
private val PrimaryTipGlowColor = SamarkandTeal.copy(alpha = 0.44f)
private val SecondaryTipGlowColor = GlacierMist.copy(alpha = 0.44f)
private val PrimaryJointGlowColor = SamarkandTeal.copy(alpha = 0.26f)
private val SecondaryJointGlowColor = GlacierMist.copy(alpha = 0.26f)
private val HoldRingTrackColor = Color.White.copy(alpha = 0.14f)

/**
 * Full-bleed CameraX Preview + Dual-Hand MediaPipe LIVE_STREAM pipeline
 * with Android 11-16 adaptive performance profiling, isolated 30 FPS skeleton overlay
 * recomposition scope, and smooth animated 180-degree Tabletop rotation + mirror flip.
 */
@Composable
fun CameraHandPreview(
    useFrontCamera: Boolean,
    calibration: CalibrationConfig,
    holisticFrameFlow: StateFlow<HolisticFrame?>,
    holdProgress: Float,
    onHolisticFrame: (HolisticFrame) -> Unit,
    onTrackerStatusChanged: (TrackerStatus, String?) -> Unit,
    modifier: Modifier = Modifier
) {
    val context = LocalContext.current
    val lifecycleOwner = LocalLifecycleOwner.current
    val perfProfile = remember(context) { DevicePerformanceProfile.resolve(context) }

    val latestFrontCamera by rememberUpdatedState(useFrontCamera)
    val latestCalibration by rememberUpdatedState(calibration)
    val latestOnHolisticFrame by rememberUpdatedState(onHolisticFrame)
    val latestOnStatusChanged by rememberUpdatedState(onTrackerStatusChanged)

    val analysisExecutor = remember {
        Executors.newSingleThreadExecutor { runnable ->
            Thread(
                {
                    Process.setThreadPriority(Process.THREAD_PRIORITY_MORE_FAVORABLE)
                    runnable.run()
                },
                "ImoSign-CameraAnalyzer"
            ).apply { isDaemon = true }
        }
    }

    val handTracker = remember(perfProfile) {
        MediaPipeHandTracker(
            context = context.applicationContext,
            onResult = { frame -> latestOnHolisticFrame(frame) },
            onError = { message -> latestOnStatusChanged(TrackerStatus.ERROR, message) },
            activeFrameIntervalMs = perfProfile.activeFrameIntervalMs,
            idleFrameIntervalMs = perfProfile.idleFrameIntervalMs
        )
    }

    var previewViewRef by remember { mutableStateOf<PreviewView?>(null) }
    var cameraProviderRef by remember { mutableStateOf<ProcessCameraProvider?>(null) }
    var boundUseCases by remember { mutableStateOf<List<UseCase>>(emptyList()) }
    var isDisposed by remember { mutableStateOf(false) }

    val animatedRotation by animateFloatAsState(
        targetValue = if (calibration.tabletopFlipped) 180f else 0f,
        animationSpec = spring(stiffness = Spring.StiffnessMediumLow),
        label = "tabletop_rotation"
    )
    val animatedScaleX by animateFloatAsState(
        targetValue = if (calibration.mirrorPreview) -1f else 1f,
        animationSpec = spring(stiffness = Spring.StiffnessMediumLow),
        label = "mirror_scale"
    )

    DisposableEffect(handTracker, analysisExecutor) {
        latestOnStatusChanged(TrackerStatus.INITIALIZING, null)
        analysisExecutor.execute {
            val status = handTracker.initialize()
            latestOnStatusChanged(
                status,
                if (status == TrackerStatus.ERROR) "Не удалось загрузить hand_landmarker.task" else null
            )
        }
        onDispose {
            handTracker.close()
            analysisExecutor.shutdown()
        }
    }

    // Keep screen awake cleanly while the live camera view is active
    DisposableEffect(previewViewRef) {
        val view = previewViewRef
        view?.keepScreenOn = true
        onDispose {
            view?.keepScreenOn = false
        }
    }

    LaunchedEffect(previewViewRef, useFrontCamera, lifecycleOwner, perfProfile) {
        val previewView = previewViewRef ?: return@LaunchedEffect
        val cameraProviderFuture = ProcessCameraProvider.getInstance(context)
        cameraProviderFuture.addListener(
            {
                if (isDisposed) return@addListener
                try {
                    val cameraProvider = cameraProviderFuture.get()
                    cameraProviderRef = cameraProvider

                    val preview = Preview.Builder()
                        .build()
                        .also { it.surfaceProvider = previewView.surfaceProvider }

                    val analysisResolutionSelector = ResolutionSelector.Builder()
                        .setResolutionStrategy(
                            ResolutionStrategy(
                                AndroidSize(perfProfile.analysisWidth, perfProfile.analysisHeight),
                                ResolutionStrategy.FALLBACK_RULE_CLOSEST_HIGHER_THEN_LOWER
                            )
                        )
                        .build()

                    val imageAnalysis = ImageAnalysis.Builder()
                        .setResolutionSelector(analysisResolutionSelector)
                        .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
                        .setOutputImageFormat(ImageAnalysis.OUTPUT_IMAGE_FORMAT_RGBA_8888)
                        .build()
                        .also { analysis ->
                            analysis.setAnalyzer(analysisExecutor) { imageProxy ->
                                handTracker.processImageProxy(
                                    imageProxy = imageProxy,
                                    isFrontCamera = latestFrontCamera,
                                    tabletopFlipped = latestCalibration.tabletopFlipped,
                                    mirrorOverride = latestCalibration.mirrorPreview
                                )
                            }
                        }

                    val preferredSelector = if (useFrontCamera) {
                        CameraSelector.DEFAULT_FRONT_CAMERA
                    } else {
                        CameraSelector.DEFAULT_BACK_CAMERA
                    }
                    val resolvedSelector = when {
                        cameraProvider.hasCamera(preferredSelector) -> preferredSelector
                        cameraProvider.hasCamera(CameraSelector.DEFAULT_BACK_CAMERA) -> CameraSelector.DEFAULT_BACK_CAMERA
                        cameraProvider.hasCamera(CameraSelector.DEFAULT_FRONT_CAMERA) -> CameraSelector.DEFAULT_FRONT_CAMERA
                        else -> null
                    }

                    // Release previous bindings right before binding this active destination
                    cameraProvider.unbindAll()
                    if (resolvedSelector != null) {
                        val useCases = listOf<UseCase>(preview, imageAnalysis)
                        cameraProvider.bindToLifecycle(
                            lifecycleOwner,
                            resolvedSelector,
                            preview,
                            imageAnalysis
                        )
                        boundUseCases = useCases
                    } else {
                        boundUseCases = emptyList()
                        latestOnStatusChanged(TrackerStatus.ERROR, "Камера недоступна на этом устройстве")
                    }
                } catch (e: Throwable) {
                    Log.e("CameraHandPreview", "Failed to bind CameraX use cases", e)
                    latestOnStatusChanged(TrackerStatus.ERROR, e.localizedMessage ?: "Ошибка запуска камеры")
                }
            },
            ContextCompat.getMainExecutor(context)
        )
    }

    DisposableEffect(lifecycleOwner) {
        isDisposed = false
        onDispose {
            isDisposed = true
            try {
                val owned = boundUseCases
                if (owned.isNotEmpty()) {
                    cameraProviderRef?.unbind(*owned.toTypedArray())
                    boundUseCases = emptyList()
                }
            } catch (_: Throwable) {
            }
        }
    }

    Box(modifier = modifier.fillMaxSize()) {
        AndroidView(
            factory = { ctx ->
                PreviewView(ctx).apply {
                    layoutParams = ViewGroup.LayoutParams(
                        ViewGroup.LayoutParams.MATCH_PARENT,
                        ViewGroup.LayoutParams.MATCH_PARENT
                    )
                    implementationMode = PreviewView.ImplementationMode.COMPATIBLE
                    scaleType = PreviewView.ScaleType.FILL_CENTER
                    previewViewRef = this
                }
            },
            update = { view ->
                if (previewViewRef !== view) {
                    previewViewRef = view
                }
            },
            modifier = Modifier
                .fillMaxSize()
                .graphicsLayer {
                    rotationZ = animatedRotation
                    scaleX = animatedScaleX
                }
        )

        if (calibration.showSkeleton) {
            SkeletonOverlayHost(
                holisticFrameFlow = holisticFrameFlow,
                holdProgress = holdProgress,
                enableGlowPass = perfProfile.enableSkeletonGlowPass,
                modifier = Modifier.fillMaxSize()
            )
        }
    }
}

/**
 * Isolated recomposition scope so 24-30 FPS MediaPipe landmark updates redraw ONLY this Canvas
 * without recomposing CameraHandPreview, AndroidView, or the surrounding Compose UI tree.
 */
@Composable
private fun SkeletonOverlayHost(
    holisticFrameFlow: StateFlow<HolisticFrame?>,
    holdProgress: Float,
    enableGlowPass: Boolean,
    modifier: Modifier = Modifier
) {
    val holisticFrame by holisticFrameFlow.collectAsStateWithLifecycle()
    val hands = holisticFrame?.activeHands.orEmpty()
    if (hands.isNotEmpty()) {
        DualHandLandmarkOverlay(
            hands = hands,
            holdProgress = holdProgress,
            enableGlowPass = enableGlowPass,
            modifier = modifier
        )
    }
}

@Composable
private fun DualHandLandmarkOverlay(
    hands: List<HandFrame>,
    holdProgress: Float,
    enableGlowPass: Boolean,
    modifier: Modifier = Modifier
) {
    val mappedCoords = remember { FloatArray(42) }
    val density = LocalDensity.current
    val ringTrackStroke = remember(density) {
        with(density) { Stroke(width = 3.dp.toPx()) }
    }
    val ringArcStroke = remember(density) {
        with(density) { Stroke(width = 3.5.dp.toPx(), cap = StrokeCap.Round) }
    }

    Canvas(modifier = modifier) {
        val glowStrokePx = 8.dp.toPx()
        val coreStrokePx = 2.4.dp.toPx()
        val tipOuterPx = 8.dp.toPx()
        val jointOuterPx = 4.5.dp.toPx()
        val tipInnerPx = 3.8.dp.toPx()
        val jointInnerPx = 2.2.dp.toPx()
        val ringRadius = 24.dp.toPx()

        for (handIdx in hands.indices) {
            val handFrame = hands[handIdx]
            if (handFrame.landmarks.size < 21) continue
            val srcW = handFrame.sourceWidth.toFloat().coerceAtLeast(1f)
            val srcH = handFrame.sourceHeight.toFloat().coerceAtLeast(1f)

            val scale = max(size.width / srcW, size.height / srcH)
            val scaledW = srcW * scale
            val scaledH = srcH * scale
            val offsetX = (size.width - scaledW) * 0.5f
            val offsetY = (size.height - scaledH) * 0.5f

            for (i in 0 until 21) {
                val pt = handFrame.landmarks[i]
                mappedCoords[i * 2] = offsetX + pt.x * scaledW
                mappedCoords[i * 2 + 1] = offsetY + pt.y * scaledH
            }

            val isPrimary = handIdx == 0
            val glowLineColor = if (isPrimary) PrimaryGlowLineColor else SecondaryGlowLineColor
            val tipGlowColor = if (isPrimary) PrimaryTipGlowColor else SecondaryTipGlowColor
            val jointGlowColor = if (isPrimary) PrimaryJointGlowColor else SecondaryJointGlowColor

            for (pair in HandSkeletonConnections.pairs) {
                val sIdx = pair.first * 2
                val eIdx = pair.second * 2
                val p1 = Offset(mappedCoords[sIdx], mappedCoords[sIdx + 1])
                val p2 = Offset(mappedCoords[eIdx], mappedCoords[eIdx + 1])
                if (enableGlowPass) {
                    drawLine(
                        color = glowLineColor,
                        start = p1,
                        end = p2,
                        strokeWidth = glowStrokePx,
                        cap = StrokeCap.Round
                    )
                }
                drawLine(
                    color = CoreLineColor,
                    start = p1,
                    end = p2,
                    strokeWidth = coreStrokePx,
                    cap = StrokeCap.Round
                )
            }

            for (idx in 0 until 21) {
                val isTip = idx in HandSkeletonConnections.fingerTips
                val point = Offset(mappedCoords[idx * 2], mappedCoords[idx * 2 + 1])
                if (enableGlowPass) {
                    drawCircle(
                        color = if (isTip) tipGlowColor else jointGlowColor,
                        radius = if (isTip) tipOuterPx else jointOuterPx,
                        center = point
                    )
                }
                drawCircle(
                    color = GlacierWhite,
                    radius = if (isTip) tipInnerPx else jointInnerPx,
                    center = point
                )
            }

            if (isPrimary && holdProgress > 0.04f) {
                val wx = mappedCoords[0]
                val wy = mappedCoords[1]
                drawCircle(
                    color = HoldRingTrackColor,
                    radius = ringRadius,
                    center = Offset(wx, wy),
                    style = ringTrackStroke
                )
                drawArc(
                    color = AmberGlass,
                    startAngle = -90f,
                    sweepAngle = 360f * holdProgress.coerceIn(0f, 1f),
                    useCenter = false,
                    topLeft = Offset(wx - ringRadius, wy - ringRadius),
                    size = Size(ringRadius * 2f, ringRadius * 2f),
                    style = ringArcStroke
                )
            }
        }
    }
}
