package com.example.ui.camera

import android.app.ActivityManager
import android.content.Context
import android.os.Build

enum class PerformanceTier {
    LOW_END,
    BALANCED,
    HIGH_END
}

/**
 * Adaptive performance profile spanning Android 11 (API 30) through Android 16 (API 36+).
 * Tunes CameraX analysis resolution, MediaPipe frame pacing, RenderEffect blur, and
 * skeleton draw passes to keep the camera and UI fluid without frame drops or thermal lag.
 */
data class DevicePerformanceProfile(
    val tier: PerformanceTier,
    val analysisWidth: Int,
    val analysisHeight: Int,
    val activeFrameIntervalMs: Long,
    val idleFrameIntervalMs: Long,
    val supportsHardwareBlur: Boolean,
    val enableSkeletonGlowPass: Boolean
) {
    companion object {
        @Volatile
        private var cachedProfile: DevicePerformanceProfile? = null

        fun resolve(context: Context): DevicePerformanceProfile {
            cachedProfile?.let { return it }
            val appCtx = context.applicationContext
            val am = appCtx.getSystemService(Context.ACTIVITY_SERVICE) as? ActivityManager
            val isLowRam = am?.isLowRamDevice ?: false
            val memInfo = ActivityManager.MemoryInfo()
            val totalRamMb = if (am != null) {
                am.getMemoryInfo(memInfo)
                (memInfo.totalMem / (1024L * 1024L)).toInt()
            } else {
                4096
            }
            val cpuCores = Runtime.getRuntime().availableProcessors().coerceAtLeast(1)
            val mediaPerfClass = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) {
                Build.VERSION.MEDIA_PERFORMANCE_CLASS
            } else {
                0
            }
            return fromHardwareMetrics(
                sdkInt = Build.VERSION.SDK_INT,
                isLowRam = isLowRam,
                totalRamMb = totalRamMb,
                cpuCores = cpuCores,
                mediaPerformanceClass = mediaPerfClass
            ).also { cachedProfile = it }
        }

        /**
         * Pure deterministic tier classifier (Android 11 API 30 -> Android 16 API 36+).
         */
        fun fromHardwareMetrics(
            sdkInt: Int,
            isLowRam: Boolean,
            totalRamMb: Int,
            cpuCores: Int,
            mediaPerformanceClass: Int
        ): DevicePerformanceProfile {
            val tier = when {
                isLowRam || totalRamMb < 3584 || cpuCores <= 4 -> PerformanceTier.LOW_END
                mediaPerformanceClass >= Build.VERSION_CODES.TIRAMISU ||
                    (sdkInt >= Build.VERSION_CODES.TIRAMISU && totalRamMb >= 6144 && cpuCores >= 8) -> {
                    PerformanceTier.HIGH_END
                }
                sdkInt <= Build.VERSION_CODES.R && totalRamMb < 4608 -> PerformanceTier.LOW_END
                else -> PerformanceTier.BALANCED
            }

            return when (tier) {
                PerformanceTier.LOW_END -> DevicePerformanceProfile(
                    tier = tier,
                    analysisWidth = 320,
                    analysisHeight = 240,
                    activeFrameIntervalMs = 48L,
                    idleFrameIntervalMs = 100L,
                    supportsHardwareBlur = false,
                    enableSkeletonGlowPass = false
                )
                PerformanceTier.BALANCED -> DevicePerformanceProfile(
                    tier = tier,
                    analysisWidth = 480,
                    analysisHeight = 360,
                    activeFrameIntervalMs = 38L,
                    idleFrameIntervalMs = 78L,
                    supportsHardwareBlur = sdkInt >= Build.VERSION_CODES.S,
                    enableSkeletonGlowPass = true
                )
                PerformanceTier.HIGH_END -> DevicePerformanceProfile(
                    tier = tier,
                    analysisWidth = 480,
                    analysisHeight = 360,
                    activeFrameIntervalMs = 33L,
                    idleFrameIntervalMs = 65L,
                    supportsHardwareBlur = sdkInt >= Build.VERSION_CODES.S,
                    enableSkeletonGlowPass = true
                )
            }
        }
    }
}
