package com.example.ml

import android.content.Context
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Matrix
import android.graphics.Paint
import android.os.SystemClock
import android.util.Log
import androidx.camera.core.ImageProxy
import com.google.mediapipe.framework.image.BitmapImageBuilder
import com.google.mediapipe.framework.image.MPImage
import com.google.mediapipe.tasks.core.BaseOptions
import com.google.mediapipe.tasks.core.Delegate
import com.google.mediapipe.tasks.vision.core.RunningMode
import com.google.mediapipe.tasks.vision.handlandmarker.HandLandmarker
import com.google.mediapipe.tasks.vision.handlandmarker.HandLandmarkerResult
import java.nio.ByteBuffer
import java.util.concurrent.atomic.AtomicBoolean

enum class TrackerStatus {
    INITIALIZING,
    READY,
    ERROR
}

/**
 * Offline MediaPipe dual-hand tracker in LIVE_STREAM mode producing HolisticFrame snapshots.
 * Uses XNNPACK CPU delegate for consistent cross-device & emulator stability across Android 11-16,
 * an in-flight backpressure guard to avoid wasted RGBA copies on slower CPUs, and a fixed
 * Bitmap/Canvas ring pool to prevent per-frame GC pauses.
 */
class MediaPipeHandTracker(
    private val context: Context,
    private val onResult: (HolisticFrame) -> Unit,
    private val onError: (String) -> Unit,
    private val activeFrameIntervalMs: Long = DEFAULT_ACTIVE_FRAME_INTERVAL_MS,
    private val idleFrameIntervalMs: Long = DEFAULT_IDLE_FRAME_INTERVAL_MS
) {
    private val lock = Any()
    private var handLandmarker: HandLandmarker? = null

    @Volatile
    private var isClosed = false

    @Volatile
    private var lastFrameWidth = 1

    @Volatile
    private var lastFrameHeight = 1

    private val isDetectInFlight = AtomicBoolean(false)

    @Volatile
    private var lastDetectStartUptimeMs = 0L

    private var lastTimestampMs = 0L
    private var lastProcessedUptimeMs = 0L

    @Volatile
    private var consecutiveEmptyResults = 0

    // Single-thread analyzer reusable buffers (zero per-frame Bitmap/Matrix heap churn)
    private var rawBitmap: Bitmap? = null
    private var packedRgbaBuffer: ByteBuffer? = null
    private var rowScratch: ByteArray? = null

    private var outputPoolBitmaps: Array<Bitmap?> = arrayOfNulls(OUTPUT_POOL_SIZE)
    private var outputPoolCanvases: Array<Canvas?> = arrayOfNulls(OUTPUT_POOL_SIZE)
    private var outputPoolWidth = 0
    private var outputPoolHeight = 0
    private var outputPoolIndex = 0

    private val transformMatrix = Matrix()
    private val bitmapPaint = Paint(Paint.FILTER_BITMAP_FLAG)

    fun initialize(): TrackerStatus = synchronized(lock) {
        closeInternal()
        isClosed = false
        isDetectInFlight.set(false)
        lastDetectStartUptimeMs = 0L
        lastTimestampMs = 0L
        lastProcessedUptimeMs = 0L
        consecutiveEmptyResults = 0

        try {
            handLandmarker = buildLandmarker(Delegate.CPU)
            TrackerStatus.READY
        } catch (cpuError: Throwable) {
            Log.e(TAG, "Failed to initialize MediaPipe HandLandmarker", cpuError)
            onError(cpuError.localizedMessage ?: "MediaPipe initialization failed")
            TrackerStatus.ERROR
        }
    }

    private fun buildLandmarker(delegate: Delegate): HandLandmarker {
        val baseOptions = BaseOptions.builder()
            .setDelegate(delegate)
            .setModelAssetPath(MODEL_ASSET_PATH)
            .build()

        val options = HandLandmarker.HandLandmarkerOptions.builder()
            .setBaseOptions(baseOptions)
            .setMinHandDetectionConfidence(0.42f)
            .setMinHandPresenceConfidence(0.42f)
            .setMinTrackingConfidence(0.40f)
            .setNumHands(2)
            .setRunningMode(RunningMode.LIVE_STREAM)
            .setResultListener(::handleLiveStreamResult)
            .setErrorListener { runtimeException ->
                isDetectInFlight.set(false)
                Log.e(TAG, "MediaPipe runtime error", runtimeException)
                onError(runtimeException.localizedMessage ?: "Hand tracking error")
            }
            .build()

        return HandLandmarker.createFromOptions(context, options)
    }

    fun processImageProxy(
        imageProxy: ImageProxy,
        isFrontCamera: Boolean,
        tabletopFlipped: Boolean,
        mirrorOverride: Boolean
    ) {
        var dispatchedToAsync = false
        try {
            if (isClosed) return

            val nowUptime = SystemClock.uptimeMillis()

            // Drop immediately BEFORE RGBA copy/rotation if MediaPipe is still busy with the previous frame
            // (with a 250ms watchdog so a dropped callback can never stall the pipeline).
            if (isDetectInFlight.get()) {
                if (nowUptime - lastDetectStartUptimeMs < IN_FLIGHT_WATCHDOG_MS) {
                    return
                }
                isDetectInFlight.set(false)
            }

            // Tier-adaptive pacing: smooth 21-30 FPS when hands are active, 10-15 FPS during idle standby
            val minIntervalMs = if (consecutiveEmptyResults >= IDLE_FRAME_THRESHOLD) {
                idleFrameIntervalMs
            } else {
                activeFrameIntervalMs
            }
            if (nowUptime - lastProcessedUptimeMs < minIntervalMs) {
                return
            }
            lastProcessedUptimeMs = nowUptime

            val srcBitmap = copyProxyIntoReusableBitmap(imageProxy)
            val totalRotation = (imageProxy.imageInfo.rotationDegrees + if (tabletopFlipped) 180 else 0) % 360
            val shouldMirrorX = isFrontCamera xor mirrorOverride

            val srcW = srcBitmap.width
            val srcH = srcBitmap.height
            val swapDims = totalRotation == 90 || totalRotation == 270
            val dstW = if (swapDims) srcH else srcW
            val dstH = if (swapDims) srcW else srcH

            val dstBitmap = acquirePooledOutputBitmap(dstW, dstH)
            val dstCanvas = outputPoolCanvases[outputPoolIndex]!!

            transformMatrix.reset()
            transformMatrix.postTranslate(-srcW * 0.5f, -srcH * 0.5f)
            if (totalRotation != 0) {
                transformMatrix.postRotate(totalRotation.toFloat())
            }
            if (shouldMirrorX) {
                transformMatrix.postScale(-1f, 1f)
            }
            transformMatrix.postTranslate(dstW * 0.5f, dstH * 0.5f)

            dstCanvas.drawBitmap(srcBitmap, transformMatrix, bitmapPaint)

            lastFrameWidth = dstW
            lastFrameHeight = dstH

            val mpImage = BitmapImageBuilder(dstBitmap).build()
            synchronized(lock) {
                val landmarker = handLandmarker
                if (!isClosed && landmarker != null) {
                    val nowMs = SystemClock.uptimeMillis()
                    val frameTimeMs = if (nowMs > lastTimestampMs) nowMs else lastTimestampMs + 1L
                    lastTimestampMs = frameTimeMs
                    lastDetectStartUptimeMs = nowMs
                    isDetectInFlight.set(true)
                    dispatchedToAsync = true
                    landmarker.detectAsync(mpImage, frameTimeMs)
                }
            }
        } catch (e: Throwable) {
            if (dispatchedToAsync) isDetectInFlight.set(false)
            Log.e(TAG, "Error analyzing camera frame", e)
        } finally {
            imageProxy.close()
        }
    }

    private fun copyProxyIntoReusableBitmap(imageProxy: ImageProxy): Bitmap {
        val width = imageProxy.width
        val height = imageProxy.height
        val plane = imageProxy.planes[0]
        val pixelStride = plane.pixelStride
        val rowStride = plane.rowStride

        if (pixelStride != 4) {
            // Fallback for unexpected non-RGBA formats
            return imageProxy.toBitmap()
        }

        val target = rawBitmap?.takeIf { it.width == width && it.height == height }
            ?: Bitmap.createBitmap(width, height, Bitmap.Config.ARGB_8888).also { rawBitmap = it }

        val srcBuf = plane.buffer
        srcBuf.rewind()
        val expectedRowBytes = width * 4

        if (rowStride == expectedRowBytes) {
            target.copyPixelsFromBuffer(srcBuf)
        } else {
            val totalBytes = expectedRowBytes * height
            val packed = packedRgbaBuffer?.takeIf { it.capacity() == totalBytes }
                ?: ByteBuffer.allocateDirect(totalBytes).also { packedRgbaBuffer = it }
            val scratch = rowScratch?.takeIf { it.size == expectedRowBytes }
                ?: ByteArray(expectedRowBytes).also { rowScratch = it }

            packed.clear()
            for (row in 0 until height) {
                srcBuf.position(row * rowStride)
                srcBuf.get(scratch, 0, expectedRowBytes)
                packed.put(scratch, 0, expectedRowBytes)
            }
            packed.rewind()
            target.copyPixelsFromBuffer(packed)
        }
        return target
    }

    private fun acquirePooledOutputBitmap(width: Int, height: Int): Bitmap {
        if (outputPoolWidth != width || outputPoolHeight != height) {
            for (i in 0 until OUTPUT_POOL_SIZE) {
                val bmp = Bitmap.createBitmap(width, height, Bitmap.Config.ARGB_8888)
                outputPoolBitmaps[i] = bmp
                outputPoolCanvases[i] = Canvas(bmp)
            }
            outputPoolWidth = width
            outputPoolHeight = height
            outputPoolIndex = 0
        } else {
            outputPoolIndex = (outputPoolIndex + 1) % OUTPUT_POOL_SIZE
        }
        return outputPoolBitmaps[outputPoolIndex]!!
    }

    private fun handleLiveStreamResult(result: HandLandmarkerResult, input: MPImage) {
        isDetectInFlight.set(false)
        if (isClosed) return

        val srcW = input.width.coerceAtLeast(lastFrameWidth)
        val srcH = input.height.coerceAtLeast(lastFrameHeight)
        val ts = result.timestampMs()

        var rightHand: HandFrame? = null
        var leftHand: HandFrame? = null

        val handLandmarksList = result.landmarks()
        if (handLandmarksList.isEmpty()) {
            if (consecutiveEmptyResults < IDLE_FRAME_THRESHOLD) {
                consecutiveEmptyResults++
            }
            onResult(
                EMPTY_HOLISTIC_FRAME.copy(
                    timestampMs = ts,
                    sourceWidth = srcW,
                    sourceHeight = srcH
                )
            )
            return
        }
        consecutiveEmptyResults = 0
        val handednessList = result.handedness()

        for (index in handLandmarksList.indices) {
            val normalizedList = handLandmarksList[index]
            val points = ArrayList<LandmarkPoint>(normalizedList.size)
            for (lm in normalizedList) {
                points.add(LandmarkPoint(x = lm.x(), y = lm.y(), z = lm.z()))
            }
            val handednessCategory = handednessList
                .getOrNull(index)
                ?.firstOrNull()
                ?.categoryName()
                ?.uppercase()
            val label = when (handednessCategory) {
                "LEFT" -> HandednessLabel.LEFT
                "RIGHT" -> HandednessLabel.RIGHT
                else -> HandednessLabel.UNKNOWN
            }
            val frame = HandFrame(
                landmarks = points,
                handedness = label,
                timestampMs = ts,
                sourceWidth = srcW,
                sourceHeight = srcH
            )
            when (label) {
                HandednessLabel.RIGHT -> if (rightHand == null) rightHand = frame else leftHand = frame
                HandednessLabel.LEFT -> if (leftHand == null) leftHand = frame else rightHand = frame
                HandednessLabel.UNKNOWN -> if (rightHand == null) rightHand = frame else leftHand = frame
            }
        }

        onResult(
            HolisticFrame(
                rightHand = rightHand,
                leftHand = leftHand,
                timestampMs = ts,
                sourceWidth = srcW,
                sourceHeight = srcH
            )
        )
    }

    fun close() = synchronized(lock) {
        closeInternal()
    }

    private fun closeInternal() {
        isClosed = true
        isDetectInFlight.set(false)
        try {
            handLandmarker?.close()
        } catch (e: Throwable) {
            Log.w(TAG, "Error closing HandLandmarker: ${e.message}")
        } finally {
            handLandmarker = null
            rawBitmap = null
            packedRgbaBuffer = null
            rowScratch = null
            outputPoolBitmaps.fill(null)
            outputPoolCanvases.fill(null)
            outputPoolWidth = 0
            outputPoolHeight = 0
        }
    }

    companion object {
        private const val TAG = "MediaPipeHandTracker"
        private const val MODEL_ASSET_PATH = "hand_landmarker.task"
        private const val OUTPUT_POOL_SIZE = 4
        private const val DEFAULT_ACTIVE_FRAME_INTERVAL_MS = 38L
        private const val DEFAULT_IDLE_FRAME_INTERVAL_MS = 78L
        private const val IN_FLIGHT_WATCHDOG_MS = 250L
        private const val IDLE_FRAME_THRESHOLD = 15
        private val EMPTY_HOLISTIC_FRAME = HolisticFrame()
    }
}
