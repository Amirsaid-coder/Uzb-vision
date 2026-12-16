package com.example.ml

import androidx.compose.runtime.Immutable
import kotlin.math.hypot
import kotlin.math.sqrt

@Immutable
data class LandmarkPoint(
    val x: Float,
    val y: Float,
    val z: Float
)

enum class HandednessLabel {
    LEFT,
    RIGHT,
    UNKNOWN
}

@Immutable
data class HandFrame(
    val landmarks: List<LandmarkPoint>,
    val handedness: HandednessLabel = HandednessLabel.UNKNOWN,
    val timestampMs: Long = System.currentTimeMillis(),
    val sourceWidth: Int = 1,
    val sourceHeight: Int = 1
)

@Immutable
data class FaceExpressionCues(
    val browRaise: Float = 0f,
    val headNod: Float = 0f,
    val headShake: Float = 0f,
    val mouthOpen: Float = 0f
)

/**
 * Holistic multi-modal landmark snapshot combining both hands (2x21), upper-body pose (12),
 * and non-manual facial expression cues (4) -> 166 features per frame.
 */
@Immutable
data class HolisticFrame(
    val rightHand: HandFrame? = null,
    val leftHand: HandFrame? = null,
    val poseLandmarks: List<LandmarkPoint>? = null,
    val faceCues: FaceExpressionCues = FaceExpressionCues(),
    val timestampMs: Long = System.currentTimeMillis(),
    val sourceWidth: Int = 1,
    val sourceHeight: Int = 1
) {
    val activeHands: List<HandFrame>
        get() = listOfNotNull(rightHand, leftHand)

    val hasAnyHand: Boolean
        get() = (rightHand?.landmarks?.size ?: 0) >= 21 || (leftHand?.landmarks?.size ?: 0) >= 21
}

@Immutable
data class RankedPrediction(
    val classId: Int,
    val gesture: UzslGesture?,
    val probability: Float
)

@Immutable
data class NeuralInferenceResult(
    val top5: List<RankedPrediction>,
    val blankProbability: Float,
    val inferenceTimeMs: Float,
    val backendName: String,
    val embedding: FloatArray = FloatArray(0),
    val isCustomOrTfliteMatch: Boolean = false
) {
    val top1: RankedPrediction? get() = top5.firstOrNull()
}

@Immutable
data class CalibrationConfig(
    val confidenceThreshold: Float = 0.60f,
    val holdFramesRequired: Int = 6,
    val windowSizeFrames: Int = 32,
    val emaAlpha: Float = 0.42f,
    val blankFilterThreshold: Float = 0.48f,
    val cooldownMs: Long = 1300L,
    val showSkeleton: Boolean = true,
    val tabletopFlipped: Boolean = false,
    val mirrorPreview: Boolean = false,
    val showRussianHints: Boolean = true,
    val fullVocabularyLiveMode: Boolean = true
)

@Immutable
data class PostProcessResult(
    val candidate: UzslGesture? = null,
    val confidence: Float = 0f,
    val top3: List<RankedPrediction> = emptyList(),
    val blankProbability: Float = 1f,
    val holdProgress: Float = 0f,
    val isBlankFiltered: Boolean = true,
    val newlyCommitted: UzslGesture? = null,
    val inferenceTimeMs: Float = 0f
)

object HandSkeletonConnections {
    val pairs: List<Pair<Int, Int>> = listOf(
        0 to 1, 1 to 2, 2 to 3, 3 to 4,
        0 to 5, 5 to 6, 6 to 7, 7 to 8,
        5 to 9, 9 to 10, 10 to 11, 11 to 12,
        9 to 13, 13 to 14, 14 to 15, 15 to 16,
        13 to 17, 0 to 17, 17 to 18, 18 to 19, 19 to 20
    )

    val fingerTips: Set<Int> = setOf(4, 8, 12, 16, 20)
}

/**
 * Encodes HolisticFrame into scale- and translation-normalized 166-dim float vector:
 *   [0..62]   Right hand (21 * 3) normalized by palm size around wrist + frame anchor
 *   [63..125] Left hand  (21 * 3) normalized by palm size around wrist + frame anchor
 *   [126..161] Upper-body Pose (12 * 3)
 *   [162..165] Facial non-manual cues (4)
 */
object HolisticFeatureEncoder {
    const val FEATURE_DIM = 166

    fun encode(frame: HolisticFrame, out: FloatArray = FloatArray(FEATURE_DIM)): FloatArray {
        out.fill(0f)

        frame.rightHand?.landmarks?.takeIf { it.size >= 21 }?.let { pts ->
            encodeHand(pts, out, 0)
        }
        frame.leftHand?.landmarks?.takeIf { it.size >= 21 }?.let { pts ->
            encodeHand(pts, out, 63)
        }

        val pose = frame.poseLandmarks
        if (pose != null && pose.size >= 12) {
            val lShoulder = pose[5]
            val rShoulder = pose[6]
            val cx = (lShoulder.x + rShoulder.x) * 0.5f
            val cy = (lShoulder.y + rShoulder.y) * 0.5f
            val shoulderSpan = hypot(rShoulder.x - lShoulder.x, rShoulder.y - lShoulder.y).coerceAtLeast(0.08f)
            for (i in 0 until 12) {
                val p = pose[i]
                out[126 + i * 3 + 0] = ((p.x - cx) / shoulderSpan).coerceIn(-3f, 3f)
                out[126 + i * 3 + 1] = ((p.y - cy) / shoulderSpan).coerceIn(-3f, 3f)
                out[126 + i * 3 + 2] = (p.z / shoulderSpan).coerceIn(-3f, 3f)
            }
        } else {
            // Derive lightweight upper-body anchor cues from wrist coordinates when pose landmarker is inactive
            out[126 + 1] = -0.55f
            out[126 + 15] = -0.45f
            out[126 + 16] = -0.15f
            out[126 + 18] = 0.45f
            out[126 + 19] = -0.15f
            frame.rightHand?.landmarks?.firstOrNull()?.let { w ->
                val ax = (w.x - 0.5f) * 2f
                val ay = (w.y - 0.5f) * 2f
                out[126 + 24] = 0.45f + 0.5f * ax
                out[126 + 25] = 0.25f + 0.4f * ay
                out[126 + 30] = ax
                out[126 + 31] = ay
                out[126 + 32] = w.z
            }
            frame.leftHand?.landmarks?.firstOrNull()?.let { w ->
                val ax = (w.x - 0.5f) * 2f
                val ay = (w.y - 0.5f) * 2f
                out[126 + 21] = -0.45f + 0.5f * ax
                out[126 + 22] = 0.25f + 0.4f * ay
                out[126 + 27] = ax
                out[126 + 28] = ay
                out[126 + 29] = w.z
            }
        }

        out[162] = frame.faceCues.browRaise.coerceIn(-1.5f, 1.5f)
        out[163] = frame.faceCues.headNod.coerceIn(-1.5f, 1.5f)
        out[164] = frame.faceCues.headShake.coerceIn(-1.5f, 1.5f)
        out[165] = frame.faceCues.mouthOpen.coerceIn(-1.5f, 1.5f)

        return out
    }

    private fun encodeHand(pts: List<LandmarkPoint>, out: FloatArray, offset: Int) {
        val wrist = pts[0]
        val midMcp = pts[9]
        val palmScale = hypot(midMcp.x - wrist.x, midMcp.y - wrist.y).coerceAtLeast(0.035f)
        // Normalized wrist anchor relative to center of view
        val anchorX = ((wrist.x - 0.5f) * 1.4f).coerceIn(-1.5f, 1.5f)
        val anchorY = ((wrist.y - 0.5f) * 1.4f).coerceIn(-1.5f, 1.5f)
        val anchorZ = wrist.z.coerceIn(-1.0f, 1.0f)

        for (i in 0 until 21) {
            val p = pts[i]
            val rx = ((p.x - wrist.x) / palmScale).coerceIn(-3.5f, 3.5f) + anchorX
            val ry = ((p.y - wrist.y) / palmScale).coerceIn(-3.5f, 3.5f) + anchorY
            val rz = ((p.z - wrist.z) / palmScale).coerceIn(-3.5f, 3.5f) + anchorZ
            out[offset + i * 3 + 0] = rx
            out[offset + i * 3 + 1] = ry
            out[offset + i * 3 + 2] = rz
        }
    }

    /**
     * Computes average L2 frame-to-frame motion velocity across a sequence window.
     */
    fun computeMotionEnergy(sequence: Array<FloatArray>, validCount: Int): Float {
        if (validCount < 2) return 0f
        var total = 0f
        for (t in 1 until validCount) {
            val prev = sequence[t - 1]
            val curr = sequence[t]
            var sq = 0f
            // Measure right & left wrist + fingertip energy
            for (idx in 0 until 126) {
                val d = curr[idx] - prev[idx]
                sq += d * d
            }
            total += sqrt(sq)
        }
        return total / (validCount - 1)
    }
}
