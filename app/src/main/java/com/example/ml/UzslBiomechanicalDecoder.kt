package com.example.ml

import kotlin.math.abs
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sqrt

/**
 * Authentic real-time Uzbek Sign Language (UzSL / O'zbek imo-ishora tili) biomechanical
 * and trajectory decoder operating directly on MediaPipe 21-point dual-hand landmarks.
 *
 * Key real-camera robustness mechanisms:
 *  - Aspect-ratio invariant isotropic metric space (immune to portrait/landscape skew)
 *  - 3D-aware foreshortening-tolerant finger extension for tabletop phone angles
 *  - Velocity-adaptive landmark jitter smoothing (rock-solid static poses, crisp dynamic waves)
 *  - Hand-switch & teleport guard preventing phantom motion spikes when hands enter/exit
 *  - Motion-aware static suppression so dynamic gestures (Salom, Rahmat, Ha, Yo'q) never
 *    prematurely fire static holds (To'xtang, Besh, Bir, A)
 */
class UzslBiomechanicalDecoder(
    private val historyCapacity: Int = 20
) {
    private val wristX = FloatArray(historyCapacity)
    private val wristY = FloatArray(historyCapacity)
    private val indexTipX = FloatArray(historyCapacity)
    private val indexTipY = FloatArray(historyCapacity)
    private var histHead = 0
    private var histCount = 0
    private var emptyFrameStreak = 0
    private var lastPrimaryWasRight: Boolean? = null

    // Two-hand separation ring buffer for dynamic spread gestures ("Katta" / Большой)
    private val palmDistHist = FloatArray(10)
    private var palmDistHead = 0
    private var palmDistCount = 0

    // Adaptive per-hand landmark smoothers (21 landmarks × 3 coords)
    private val smoothRight = FloatArray(63)
    private val smoothLeft = FloatArray(63)
    private var hasSmoothRight = false
    private var hasSmoothLeft = false
    private val rightScratch = ArrayList<LandmarkPoint>(21)
    private val leftScratch = ArrayList<LandmarkPoint>(21)

    data class BioMatch(
        val classId: Int,
        val confidence: Float
    )

    private data class HandShape(
        val thumbExtended: Boolean,
        val thumbClearlyOut: Boolean,
        val indexExtended: Boolean,
        val middleExtended: Boolean,
        val ringExtended: Boolean,
        val pinkyExtended: Boolean,
        val extendedNonThumbCount: Int,
        val thumbUp: Boolean,
        val thumbDown: Boolean,
        val pinchThumbIndex: Float,
        val pinchAllTipsSpread: Float,
        val avgTipToPalmRatio: Float,
        val fingerSpreadRatio: Float,
        val indexMiddleGapRatio: Float,
        val cCupShape: Boolean,
        val pointingSideways: Boolean,
        val wristX: Float,
        val wristY: Float,
        val palmCenterX: Float,
        val palmCenterY: Float,
        val rawPalmCenterY: Float,
        val indexTipX: Float,
        val indexTipY: Float,
        val palmSize: Float
    )

    fun reset() {
        histHead = 0
        histCount = 0
        emptyFrameStreak = 0
        lastPrimaryWasRight = null
        hasSmoothRight = false
        hasSmoothLeft = false
        palmDistHead = 0
        palmDistCount = 0
    }

    /**
     * Evaluates a live MediaPipe HolisticFrame against authentic UzSL two-hand, dynamic,
     * and static single-hand rules mapped to canonical class IDs in `uzsl_lexicon_1024.json`.
     */
    fun evaluate(frame: HolisticFrame, lexicon: UzslLexicon): List<RankedPrediction> {
        val rawRight = frame.rightHand?.landmarks?.takeIf { it.size >= 21 }
        val rawLeft = frame.leftHand?.landmarks?.takeIf { it.size >= 21 }

        if (rawRight == null) hasSmoothRight = false
        if (rawLeft == null) hasSmoothLeft = false

        if (rawRight == null && rawLeft == null) {
            emptyFrameStreak++
            if (emptyFrameStreak >= 4) {
                histHead = 0
                histCount = 0
                lastPrimaryWasRight = null
                palmDistHead = 0
                palmDistCount = 0
            }
            return emptyList()
        }
        emptyFrameStreak = 0

        // Convert normalized [0..1] image coords into isotropic metric space using frame aspect ratio
        val srcW = frame.sourceWidth.coerceAtLeast(1)
        val srcH = frame.sourceHeight.coerceAtLeast(1)
        val aspectX = if (srcW > 1 && srcH > 1) {
            (srcW.toFloat() / srcH.toFloat()).coerceIn(0.45f, 2.2f)
        } else {
            1f
        }

        val rightPts = rawRight?.let { smoothLandmarks(it, smoothRight, hasSmoothRight, rightScratch).also { hasSmoothRight = true } }
        val leftPts = rawLeft?.let { smoothLandmarks(it, smoothLeft, hasSmoothLeft, leftScratch).also { hasSmoothLeft = true } }

        val primaryIsRight = rightPts != null
        val primaryPts = rightPts ?: leftPts!!
        val primary = analyzeHand(primaryPts, aspectX)
        val secondary = if (rightPts != null && leftPts != null) analyzeHand(leftPts, aspectX) else null

        // Reset motion trajectory if primary hand switches side or teleports across the frame
        if (lastPrimaryWasRight != null && lastPrimaryWasRight != primaryIsRight) {
            histHead = 0
            histCount = 0
        } else if (histCount > 0) {
            val prevIdx = (histHead - 1 + historyCapacity) % historyCapacity
            val jump = dist2D(primary.wristX, primary.wristY, wristX[prevIdx], wristY[prevIdx])
            if (jump > primary.palmSize * 2.1f) {
                histHead = 0
                histCount = 0
            }
        }
        lastPrimaryWasRight = primaryIsRight

        pushMotionSample(primary.wristX, primary.wristY, primary.indexTipX, primary.indexTipY)
        val motion = computeRecentMotion(primary.palmSize)

        val candidates = ArrayList<BioMatch>(4)

        // 1. Two-hand authentic UzSL gestures (highest semantic specificity)
        if (secondary != null) {
            evaluateTwoHandUzsl(primaryPts, leftPts!!, primary, secondary, motion, aspectX, candidates)
        } else {
            palmDistHead = 0
            palmDistCount = 0
        }

        // 2. Dynamic & static single-hand UzSL gestures only if no specific two-hand gesture matched
        if (candidates.isEmpty()) {
            evaluateSingleHandUzsl(primary, motion, candidates)
        }

        if (candidates.isEmpty()) return emptyList()

        // Deduplicate by classId keeping highest confidence, sort descending
        val bestByClass = LinkedHashMap<Int, Float>(candidates.size)
        for (m in candidates) {
            val prev = bestByClass[m.classId]
            if (prev == null || m.confidence > prev) {
                bestByClass[m.classId] = m.confidence.coerceIn(0f, 0.98f)
            }
        }

        return bestByClass.entries
            .sortedByDescending { it.value }
            .take(5)
            .mapNotNull { (cid, conf) ->
                val gesture = lexicon.getByClassId(cid) ?: return@mapNotNull null
                RankedPrediction(classId = cid, gesture = gesture, probability = conf)
            }
    }

    private fun smoothLandmarks(
        raw: List<LandmarkPoint>,
        state: FloatArray,
        initialized: Boolean,
        out: ArrayList<LandmarkPoint>
    ): List<LandmarkPoint> {
        out.clear()
        if (!initialized) {
            for (i in 0 until 21) {
                val p = raw[i]
                state[i * 3] = p.x
                state[i * 3 + 1] = p.y
                state[i * 3 + 2] = p.z
                out.add(p)
            }
            return out
        }

        // Measure wrist + index displacement to adapt smoothing strength (crisp on fast motion, steady when still)
        val wristDelta = hypot(raw[0].x - state[0], raw[0].y - state[1])
        val tipDelta = hypot(raw[8].x - state[24], raw[8].y - state[25])
        val speed = max(wristDelta, tipDelta)

        // Reset filter immediately on large jump (e.g., new hand entering frame)
        val alpha = when {
            speed > 0.18f -> 1.0f
            speed > 0.045f -> 0.86f
            speed > 0.015f -> 0.68f
            else -> 0.52f
        }
        val inv = 1f - alpha

        for (i in 0 until 21) {
            val p = raw[i]
            val idx = i * 3
            val sx = state[idx] * inv + p.x * alpha
            val sy = state[idx + 1] * inv + p.y * alpha
            val sz = state[idx + 2] * inv + p.z * alpha
            state[idx] = sx
            state[idx + 1] = sy
            state[idx + 2] = sz
            out.add(LandmarkPoint(sx, sy, sz))
        }
        return out
    }

    private fun evaluateTwoHandUzsl(
        rightPts: List<LandmarkPoint>,
        leftPts: List<LandmarkPoint>,
        r: HandShape,
        l: HandShape,
        motion: MotionStats,
        aspectX: Float,
        out: MutableList<BioMatch>
    ) {
        val avgPalm = ((r.palmSize + l.palmSize) * 0.5f).coerceAtLeast(0.05f)
        val palmDist = dist2D(r.palmCenterX, r.palmCenterY, l.palmCenterX, l.palmCenterY) / avgPalm
        val wristDist = dist2D(r.wristX, r.wristY, l.wristX, l.wristY) / avgPalm
        val midTipDist = dist2D(
            rightPts[12].x * aspectX, rightPts[12].y,
            leftPts[12].x * aspectX, leftPts[12].y
        ) / avgPalm

        val indexTipDist = dist2D(
            rightPts[8].x * aspectX, rightPts[8].y,
            leftPts[8].x * aspectX, leftPts[8].y
        ) / avgPalm

        palmDistHist[palmDistHead] = palmDist
        palmDistHead = (palmDistHead + 1) % palmDistHist.size
        if (palmDistCount < palmDistHist.size) palmDistCount++
        val twoHandSpreadDelta = if (palmDistCount >= 4) {
            val oldestIdx = (palmDistHead - palmDistCount + palmDistHist.size) % palmDistHist.size
            palmDist - palmDistHist[oldestIdx]
        } else {
            0f
        }

        val rAllFive = r.extendedNonThumbCount == 4 && r.thumbExtended
        val lAllFive = l.extendedNonThumbCount == 4 && l.thumbExtended
        val bothOpen = r.extendedNonThumbCount >= 4 && l.extendedNonThumbCount >= 4
        val oneFistOneOpen = (r.extendedNonThumbCount == 0 && l.extendedNonThumbCount >= 4) ||
            (l.extendedNonThumbCount == 0 && r.extendedNonThumbCount >= 4)

        // Two-hand UzSL numbers 6..9: one hand shows 5 (all fingers open) + other hand shows 1..4
        if (rAllFive xor lAllFive) {
            val other = if (rAllFive) l else r
            val isOtherIndexOnly = other.indexExtended && !other.middleExtended && !other.ringExtended && !other.pinkyExtended
            val isOtherTwo = other.indexExtended && other.middleExtended && !other.ringExtended && !other.pinkyExtended && !other.thumbClearlyOut
            val isOtherThree = (other.indexExtended && other.middleExtended && other.ringExtended && !other.pinkyExtended) ||
                (other.thumbClearlyOut && other.indexExtended && other.middleExtended && !other.ringExtended && !other.pinkyExtended)
            val isOtherFour = other.extendedNonThumbCount == 4 && !other.thumbExtended

            when {
                isOtherIndexOnly && motion.indexHorizontalRange < 0.28f -> {
                    out.add(BioMatch(CLASS_OLTI, 0.91f))
                    return
                }
                isOtherTwo -> {
                    out.add(BioMatch(CLASS_YETTI, 0.91f))
                    return
                }
                isOtherThree -> {
                    out.add(BioMatch(CLASS_SAKKIZ, 0.91f))
                    return
                }
                isOtherFour -> {
                    out.add(BioMatch(CLASS_TOQQIZ, 0.91f))
                    return
                }
            }
        }

        // "Og'riq" (Боль, #178): Both index fingers extended and pointing toward each other closely
        val rIndexOnly = r.indexExtended && !r.middleExtended && !r.ringExtended && !r.pinkyExtended
        val lIndexOnly = l.indexExtended && !l.middleExtended && !l.ringExtended && !l.pinkyExtended
        if (rIndexOnly && lIndexOnly && indexTipDist < 1.25f) {
            out.add(BioMatch(CLASS_OGRIQ, 0.91f))
            return
        }

        // "Uy" (Дом, #439): Fingertips meet overhead forming a roof triangle while wrists stay apart
        if (bothOpen && midTipDist < 0.82f && wristDist > 1.20f) {
            out.add(BioMatch(CLASS_UY, 0.91f))
        }

        // "Iltimos" (Пожалуйста, #3): Both open palms pressed closely together (palms & wrists close)
        if (bothOpen && palmDist < 1.00f && wristDist < 1.20f) {
            out.add(BioMatch(CLASS_ILTIMOS, 0.92f))
        }

        // "Katta rahmat" (Большое спасибо, #23): Both open palms moving downward/forward respectfully
        if (bothOpen && palmDist in 0.90f..2.35f && motion.downwardDrift > 0.25f && motion.horizontalRange < 0.45f) {
            out.add(BioMatch(CLASS_KATTA_RAHMAT, 0.91f))
        }

        // "Katta" (Большой, #368): Both open palms actively moving apart horizontally to show large size
        if (bothOpen && palmDist > 1.35f && twoHandSpreadDelta > 0.28f && abs(motion.downwardDrift) < 0.25f) {
            out.add(BioMatch(CLASS_KATTA, 0.90f))
        }

        // "Yordam kerak" (Нужна помощь, #10): Fist resting on/above open palm (classic UzSL/РЖЯ "Помощь")
        if (oneFistOneOpen && palmDist < 1.55f) {
            out.add(BioMatch(CLASS_YORDAM, 0.92f))
        }

        // "O'n" (Десять / 10, #123): Both hands showing all 5 fingers splayed steadily at medium width
        if (rAllFive && lAllFive &&
            palmDist in 1.15f..2.05f &&
            midTipDist >= 0.85f &&
            r.fingerSpreadRatio >= 0.22f && l.fingerSpreadRatio >= 0.22f &&
            motion.instantSpeed < 0.09f &&
            abs(motion.downwardDrift) < 0.20f &&
            twoHandSpreadDelta < 0.24f
        ) {
            out.add(BioMatch(CLASS_ON, 0.89f))
        }

        // "Qayerda?" (Где?, #579): Both open hands held wide apart with palms spread
        if (bothOpen && palmDist > 2.15f && r.fingerSpreadRatio > 0.22f && l.fingerSpreadRatio > 0.22f && twoHandSpreadDelta < 0.25f) {
            out.add(BioMatch(CLASS_QAYERDA, 0.85f))
        }
    }

    private fun evaluateSingleHandUzsl(
        h: HandShape,
        motion: MotionStats,
        out: MutableList<BioMatch>
    ) {
        val isRelativelyStill = motion.instantSpeed < 0.11f

        // --- A. Closed Fist family (0 non-thumb fingers extended) ---
        if (h.extendedNonThumbCount == 0) {
            when {
                // "Yaxshi" (Хорошо, #4): Clear thumb pointing UP
                h.thumbExtended && h.thumbUp -> {
                    out.add(BioMatch(CLASS_YAXSHI, 0.93f))
                }
                // "Yomon" (Плохо, #5): Clear thumb pointing DOWN
                h.thumbExtended && h.thumbDown -> {
                    out.add(BioMatch(CLASS_YOMON, 0.93f))
                }
                // "Ha" (Да, #6): Closed fist nodding vertically (UzSL/РЖЯ "Да")
                !h.thumbUp && !h.thumbDown && motion.verticalRange > 0.25f &&
                    motion.verticalRange > motion.horizontalRange * 1.30f -> {
                    out.add(BioMatch(CLASS_HA, 0.89f))
                }
                // "Kechirasiz" (Извините, #12): Fist/knuckles making circular motion near chest
                motion.horizontalRange > 0.24f && motion.verticalRange > 0.20f -> {
                    out.add(BioMatch(CLASS_KECHIRASIZ, 0.84f))
                }
                // "Ovqat" (Еда, #453): Fingertips pinched into a forward beak/cone (tips extended away from palm)
                h.avgTipToPalmRatio > 0.72f && h.pinchAllTipsSpread < 0.42f && h.pinchThumbIndex < 0.42f -> {
                    out.add(BioMatch(CLASS_OVQAT, 0.87f))
                }
                // "Nol" / "O" (#116): Curved O-ring touching thumb & index
                h.cCupShape && h.pinchThumbIndex < 0.46f -> {
                    out.add(BioMatch(CLASS_NOL, 0.85f))
                }
                // "Suv" (Вода, #11): Open C-cup handshape as if holding a glass of water
                h.cCupShape && h.pinchThumbIndex >= 0.46f -> {
                    out.add(BioMatch(CLASS_SUV, 0.84f))
                }
                // "A" (#87): Static clenched upright fist (UzSL/РЖЯ dactyl A)
                isRelativelyStill && h.avgTipToPalmRatio <= 0.78f &&
                    motion.verticalRange < 0.16f && motion.totalPath < 0.42f -> {
                    out.add(BioMatch(CLASS_DACTYL_A, 0.82f))
                }
            }
            return
        }

        // --- B. Single Index Finger family ---
        if (h.indexExtended && !h.middleExtended && !h.ringExtended && !h.pinkyExtended) {
            val activeWag = motion.horizontalReversals >= 1 && motion.indexHorizontalRange > 0.28f
            val startingWag = motion.indexHorizontalRange > 0.34f && motion.instantSpeed > 0.08f
            when {
                // "Yo'q" (Нет, #7): Index finger wagging/shaking left-right
                activeWag -> {
                    out.add(BioMatch(CLASS_YOQ, 0.92f))
                }
                // Suppress static "Bir"/"L"/"Men" while hand is actively starting a wag
                startingWag -> Unit
                // "L" (#97): Thumb + index extended at wide L-angle
                h.thumbClearlyOut && !h.pointingSideways && motion.indexHorizontalRange < 0.28f -> {
                    out.add(BioMatch(CLASS_DACTYL_L, 0.88f))
                }
                // "Men" (Я, #13): Index pointing sideways/inward toward self/chest
                h.pointingSideways && !h.thumbClearlyOut -> {
                    out.add(BioMatch(CLASS_MEN, 0.87f))
                }
                // "Bir" (Один / 1, #14): Single upright index finger held still
                isRelativelyStill -> {
                    out.add(BioMatch(CLASS_BIR, 0.90f))
                }
            }
            return
        }

        // --- C. Pinky-only & Phone / Shaka family ---
        if (h.pinkyExtended && !h.indexExtended && !h.middleExtended && !h.ringExtended) {
            if (h.thumbExtended) {
                // "Qo'ng'iroq qilaman" (Позвоню / Телефон, #70): Shaka / phone handshape
                out.add(BioMatch(CLASS_QONGIROQ, 0.93f))
            } else {
                // "I" (#94): Pinky extended alone (dactyl I)
                out.add(BioMatch(CLASS_DACTYL_I, 0.89f))
            }
            return
        }

        // --- D. Index + Pinky family: Thumb out -> "Ajoyib" (#59), Thumb tucked -> "Tushunmadim" (#52) ---
        if (h.indexExtended && !h.middleExtended && !h.ringExtended && h.pinkyExtended) {
            if (h.thumbExtended) {
                out.add(BioMatch(CLASS_AJOYIB, 0.91f))
            } else {
                out.add(BioMatch(CLASS_TUSHUNMADIM, 0.90f))
            }
            return
        }

        // --- E. OK Sign -> "Tushundim" (Понял / Хорошо, #8) ---
        if (!h.indexExtended && h.pinchThumbIndex < 0.48f && h.middleExtended && h.ringExtended && h.pinkyExtended) {
            out.add(BioMatch(CLASS_TUSHUNDIM, 0.93f))
            return
        }

        // --- F. Three fingers extended -> "Uch" (Три / 3, #117) ---
        // Checked BEFORE two-finger block so European/UzSL thumb+index+middle (3) is reachable!
        val threeStandard = h.indexExtended && h.middleExtended && h.ringExtended && !h.pinkyExtended
        val threeThumb = h.thumbClearlyOut && h.indexExtended && h.middleExtended && !h.ringExtended && !h.pinkyExtended
        if (threeStandard || threeThumb) {
            out.add(BioMatch(CLASS_UCH, 0.90f))
            return
        }

        // --- G. Two-finger family: tightly pressed -> dactyl "U" (#106), wide V-sign -> "Ikki" (2, #15) ---
        if (h.indexExtended && h.middleExtended && !h.ringExtended && !h.pinkyExtended) {
            if (!h.thumbExtended && h.indexMiddleGapRatio < 0.28f) {
                out.add(BioMatch(CLASS_DACTYL_U, 0.88f))
            } else {
                out.add(BioMatch(CLASS_IKKI, 0.92f))
            }
            return
        }

        // --- H. Four fingers extended, thumb tucked -> "To'rt" (Четыре / 4, #16) or wave "Salom" ---
        if (h.extendedNonThumbCount == 4 && !h.thumbExtended) {
            val isWaving = motion.horizontalReversals >= 1 && motion.horizontalRange > 0.30f
            val activeSweep = motion.horizontalRange > 0.32f && motion.instantSpeed > 0.09f
            when {
                isWaving -> out.add(BioMatch(CLASS_SALOM, 0.90f))
                activeSweep -> Unit // Wait for wave reversal instead of misfiring To'rt
                isRelativelyStill -> out.add(BioMatch(CLASS_TORT, 0.90f))
            }
            return
        }

        // --- I. Open Palm (All 5 fingers extended) ---
        if (h.extendedNonThumbCount == 4 && h.thumbExtended) {
            val isWaving = motion.horizontalReversals >= 1 && motion.horizontalRange > 0.30f
            val isDownwardBow = motion.downwardDrift > 0.25f && motion.horizontalRange < 0.42f
            val activeHorizontalMotion = motion.horizontalRange > 0.30f && motion.instantSpeed > 0.09f
            val activeDownwardMotion = motion.downwardDrift > 0.12f && motion.instantSpeed > 0.035f
            when {
                // "Salom" (Привет, #1): Open hand waving side-to-side
                isWaving -> {
                    out.add(BioMatch(CLASS_SALOM, 0.94f))
                }
                // "Rahmat" (Спасибо, #2): Open flat hand moving downward/forward from chin/chest
                isDownwardBow -> {
                    out.add(BioMatch(CLASS_RAHMAT, 0.89f))
                }
                // Suppress static holds while user is actively sweeping into Salom or bowing into Rahmat
                activeHorizontalMotion || activeDownwardMotion -> Unit
                // "Assalomu alaykum" (#17): Flat closed-finger palm resting respectfully over chest/heart
                isRelativelyStill && h.fingerSpreadRatio < 0.23f && h.rawPalmCenterY > 0.55f && motion.totalPath < 0.32f -> {
                    out.add(BioMatch(CLASS_ASSALOMU_ALAYKUM, 0.87f))
                }
                // "Besh" (Пять / 5, #118): 5 fingers splayed wide apart, held still
                isRelativelyStill && h.fingerSpreadRatio >= 0.24f -> {
                    out.add(BioMatch(CLASS_BESH, 0.89f))
                }
                // "To'xtang" (Стоп / Подождите, #9): Upright flat palm held still with fingers together
                isRelativelyStill -> {
                    out.add(BioMatch(CLASS_TOXTANG, 0.90f))
                }
            }
        }
    }

    private fun analyzeHand(pts: List<LandmarkPoint>, aspectX: Float): HandShape {
        val wrist = pts[0]
        val midMcp = pts[9]
        val indexMcp = pts[5]
        val pinkyMcp = pts[17]

        // Isotropic palm scale combining wrist->middleMcp and indexMcp->pinkyMcp for rotation stability
        val palmLen = dist3D(midMcp, wrist, aspectX)
        val palmWidth = dist3D(indexMcp, pinkyMcp, aspectX)
        val palmSize = max(palmLen, palmWidth * 0.95f).coerceAtLeast(0.04f)

        val indexExt = isFingerExtended(pts, 5, 6, 7, 8, aspectX)
        val middleExt = isFingerExtended(pts, 9, 10, 11, 12, aspectX)
        val ringExt = isFingerExtended(pts, 13, 14, 15, 16, aspectX)
        val pinkyExt = isFingerExtended(pts, 17, 18, 19, 20, aspectX)

        val thumbTip = pts[4]
        val thumbMcp = pts[2]
        val thumbCmc = pts[1]
        val thumbToIndexMcp = dist3D(thumbTip, indexMcp, aspectX) / palmSize
        val thumbToPinkyMcp = dist3D(thumbTip, pinkyMcp, aspectX) / palmSize
        val thumbToWrist = dist3D(thumbTip, wrist, aspectX) / palmSize
        val thumbCos = jointCosine3D(thumbCmc, thumbMcp, thumbTip, aspectX)

        val thumbExt = (thumbToIndexMcp > 0.50f && thumbToPinkyMcp > 0.84f && thumbCos > 0.12f) ||
            (thumbToWrist > 1.22f && thumbToIndexMcp > 0.48f)
        val thumbClearlyOut = thumbExt && thumbToIndexMcp > 0.68f && thumbToPinkyMcp > 1.02f && thumbCos > 0.25f

        val nonThumbCount = (if (indexExt) 1 else 0) +
            (if (middleExt) 1 else 0) +
            (if (ringExt) 1 else 0) +
            (if (pinkyExt) 1 else 0)

        // Aspect-ratio corrected thumb-up / thumb-down checks (tolerant of ±30° hand tilt)
        val thumbDy = (thumbMcp.y - thumbTip.y) / palmSize // positive when thumb points UP
        val thumbDx = abs((thumbTip.x - thumbMcp.x) * aspectX) / palmSize
        val thumbUp = thumbExt && thumbDy > 0.34f && thumbDy > thumbDx * 0.95f && thumbTip.y < indexMcp.y
        val thumbDown = thumbExt && (-thumbDy) > 0.34f && (-thumbDy) > thumbDx * 0.95f && thumbTip.y > pinkyMcp.y

        // Pinch thumb tip (4) to index tip (8) in isotropic space
        val pinchThumbIndex = dist3D(thumbTip, pts[8], aspectX) / palmSize

        // Average fingertip cluster radius + average tip distance from palm center (for Ovqat vs Fist A)
        val tipCx = (pts[4].x + pts[8].x + pts[12].x + pts[16].x + pts[20].x) * 0.2f * aspectX
        val tipCy = (pts[4].y + pts[8].y + pts[12].y + pts[16].y + pts[20].y) * 0.2f
        val allTipsSpread = (
            dist2D(pts[4].x * aspectX, pts[4].y, tipCx, tipCy) +
                dist2D(pts[8].x * aspectX, pts[8].y, tipCx, tipCy) +
                dist2D(pts[12].x * aspectX, pts[12].y, tipCx, tipCy) +
                dist2D(pts[16].x * aspectX, pts[16].y, tipCx, tipCy)
            ) / (4f * palmSize)

        val palmCx = (wrist.x + midMcp.x) * 0.5f * aspectX
        val palmCy = (wrist.y + midMcp.y) * 0.5f
        val avgTipToPalmRatio = (
            dist2D(pts[8].x * aspectX, pts[8].y, palmCx, palmCy) +
                dist2D(pts[12].x * aspectX, pts[12].y, palmCx, palmCy) +
                dist2D(pts[16].x * aspectX, pts[16].y, palmCx, palmCy) +
                dist2D(pts[20].x * aspectX, pts[20].y, palmCx, palmCy)
            ) / (4f * palmSize)

        // Finger spread ratio across adjacent extended tips (distinguishes splayed "Besh" vs flat "To'xtang")
        val indexMiddleGap = dist2D(pts[8].x * aspectX, pts[8].y, pts[12].x * aspectX, pts[12].y)
        val spreadSum = indexMiddleGap +
            dist2D(pts[12].x * aspectX, pts[12].y, pts[16].x * aspectX, pts[16].y) +
            dist2D(pts[16].x * aspectX, pts[16].y, pts[20].x * aspectX, pts[20].y)
        val fingerSpreadRatio = spreadSum / (3f * palmSize)
        val indexMiddleGapRatio = indexMiddleGap / palmSize

        // Curved C / O cup detection (fingers semi-curled forward rather than clenched tightly into palm)
        val indexTipToPalm = dist2D(pts[8].x * aspectX, pts[8].y, midMcp.x * aspectX, midMcp.y) / palmSize
        val midTipToPalm = dist2D(pts[12].x * aspectX, pts[12].y, midMcp.x * aspectX, midMcp.y) / palmSize
        val cCup = nonThumbCount == 0 &&
            indexTipToPalm in 0.45f..1.18f &&
            midTipToPalm in 0.45f..1.18f &&
            pinchThumbIndex in 0.20f..1.08f

        // Aspect-ratio corrected sideways pointing detection for "Men" (Я) vs upright "Bir" (1)
        val idxDx = abs((pts[8].x - pts[5].x) * aspectX)
        val idxDy = abs(pts[8].y - pts[5].y)
        val pointingSideways = indexExt && idxDx > idxDy * 1.25f

        return HandShape(
            thumbExtended = thumbExt,
            thumbClearlyOut = thumbClearlyOut,
            indexExtended = indexExt,
            middleExtended = middleExt,
            ringExtended = ringExt,
            pinkyExtended = pinkyExt,
            extendedNonThumbCount = nonThumbCount,
            thumbUp = thumbUp,
            thumbDown = thumbDown,
            pinchThumbIndex = pinchThumbIndex,
            pinchAllTipsSpread = allTipsSpread,
            avgTipToPalmRatio = avgTipToPalmRatio,
            fingerSpreadRatio = fingerSpreadRatio,
            indexMiddleGapRatio = indexMiddleGapRatio,
            cCupShape = cCup,
            pointingSideways = pointingSideways,
            wristX = wrist.x * aspectX,
            wristY = wrist.y,
            palmCenterX = palmCx,
            palmCenterY = palmCy,
            rawPalmCenterY = (wrist.y + midMcp.y) * 0.5f,
            indexTipX = pts[8].x * aspectX,
            indexTipY = pts[8].y,
            palmSize = palmSize
        )
    }

    private fun isFingerExtended(
        pts: List<LandmarkPoint>,
        mcpIdx: Int,
        pipIdx: Int,
        dipIdx: Int,
        tipIdx: Int,
        aspectX: Float
    ): Boolean {
        val wrist = pts[0]
        val mcp = pts[mcpIdx]
        val pip = pts[pipIdx]
        val dip = pts[dipIdx]
        val tip = pts[tipIdx]

        val tipDist = dist3D(tip, wrist, aspectX)
        val dipDist = dist3D(dip, wrist, aspectX)
        val pipDist = dist3D(pip, wrist, aspectX)
        val mcpDist = dist3D(mcp, wrist, aspectX)
        val pipCos = jointCosine3D(mcp, pip, tip, aspectX)
        val dipCos = jointCosine3D(pip, dip, tip, aspectX)

        // Slightly more foreshortening-tolerant thresholds for tabletop camera angles
        return tipDist > pipDist * 1.06f &&
            tipDist > dipDist * 1.02f &&
            tipDist > mcpDist * 1.15f &&
            pipCos > 0.16f &&
            dipCos > 0.10f
    }

    private fun jointCosine3D(
        a: LandmarkPoint,
        b: LandmarkPoint,
        c: LandmarkPoint,
        aspectX: Float
    ): Float {
        val v1x = (b.x - a.x) * aspectX
        val v1y = b.y - a.y
        val v1z = (b.z - a.z) * aspectX * Z_DAMPING
        val v2x = (c.x - b.x) * aspectX
        val v2y = c.y - b.y
        val v2z = (c.z - b.z) * aspectX * Z_DAMPING
        val n1 = sqrt(v1x * v1x + v1y * v1y + v1z * v1z)
        val n2 = sqrt(v2x * v2x + v2y * v2y + v2z * v2z)
        if (n1 < 1e-5f || n2 < 1e-5f) return 0f
        return (v1x * v2x + v1y * v2y + v1z * v2z) / (n1 * n2)
    }

    private fun pushMotionSample(wx: Float, wy: Float, ix: Float, iy: Float) {
        wristX[histHead] = wx
        wristY[histHead] = wy
        indexTipX[histHead] = ix
        indexTipY[histHead] = iy
        histHead = (histHead + 1) % historyCapacity
        if (histCount < historyCapacity) histCount++
    }

    private data class MotionStats(
        val horizontalRange: Float,
        val verticalRange: Float,
        val indexHorizontalRange: Float,
        val downwardDrift: Float,
        val totalPath: Float,
        val instantSpeed: Float,
        val horizontalReversals: Int
    )

    private fun computeRecentMotion(palmSize: Float): MotionStats {
        val n = min(histCount, 14)
        if (n < 3) {
            return MotionStats(0f, 0f, 0f, 0f, 0f, 0f, 0)
        }
        val norm = palmSize.coerceAtLeast(0.05f)
        val start = (histHead - n + historyCapacity) % historyCapacity

        var minWx = Float.MAX_VALUE
        var maxWx = Float.MIN_VALUE
        var minWy = Float.MAX_VALUE
        var maxWy = Float.MIN_VALUE
        var minIx = Float.MAX_VALUE
        var maxIx = Float.MIN_VALUE
        var path = 0f
        var recentStepSum = 0f
        var recentStepCount = 0
        var reversals = 0
        var prevDir = 0

        var prevWx = wristX[start]
        var prevWy = wristY[start]
        var prevIx = indexTipX[start]
        val firstWy = prevWy

        for (i in 0 until n) {
            val idx = (start + i) % historyCapacity
            val wx = wristX[idx]
            val wy = wristY[idx]
            val ix = indexTipX[idx]
            if (wx < minWx) minWx = wx
            if (wx > maxWx) maxWx = wx
            if (wy < minWy) minWy = wy
            if (wy > maxWy) maxWy = wy
            if (ix < minIx) minIx = ix
            if (ix > maxIx) maxIx = ix

            if (i > 0) {
                val step = dist2D(wx, wy, prevWx, prevWy)
                path += step
                if (i >= n - 3) {
                    recentStepSum += step
                    recentStepCount++
                }
                val dx = (ix - prevIx) / norm
                if (abs(dx) > 0.05f) {
                    val dir = if (dx > 0f) 1 else -1
                    if (prevDir != 0 && dir != prevDir) {
                        reversals++
                    }
                    prevDir = dir
                }
            }
            prevWx = wx
            prevWy = wy
            prevIx = ix
        }

        val lastWy = wristY[(start + n - 1) % historyCapacity]
        val instantSpeed = if (recentStepCount > 0) (recentStepSum / recentStepCount) / norm else 0f
        return MotionStats(
            horizontalRange = (maxWx - minWx) / norm,
            verticalRange = (maxWy - minWy) / norm,
            indexHorizontalRange = (maxIx - minIx) / norm,
            downwardDrift = (lastWy - firstWy) / norm,
            totalPath = path / norm,
            instantSpeed = instantSpeed,
            horizontalReversals = reversals
        )
    }

    private fun dist2D(x1: Float, y1: Float, x2: Float, y2: Float): Float = hypot(x2 - x1, y2 - y1)

    private fun dist3D(a: LandmarkPoint, b: LandmarkPoint, aspectX: Float): Float {
        val dx = (a.x - b.x) * aspectX
        val dy = a.y - b.y
        val dz = (a.z - b.z) * aspectX * Z_DAMPING
        return sqrt(dx * dx + dy * dy + dz * dz)
    }

    companion object {
        private const val Z_DAMPING = 0.60f

        // Canonical class IDs from app/src/main/assets/uzsl_lexicon_1024.json
        const val CLASS_SALOM = 1
        const val CLASS_RAHMAT = 2
        const val CLASS_ILTIMOS = 3
        const val CLASS_YAXSHI = 4
        const val CLASS_YOMON = 5
        const val CLASS_HA = 6
        const val CLASS_YOQ = 7
        const val CLASS_TUSHUNDIM = 8
        const val CLASS_TOXTANG = 9
        const val CLASS_YORDAM = 10
        const val CLASS_SUV = 11
        const val CLASS_KECHIRASIZ = 12
        const val CLASS_MEN = 13
        const val CLASS_BIR = 14
        const val CLASS_IKKI = 15
        const val CLASS_TORT = 16
        const val CLASS_ASSALOMU_ALAYKUM = 17
        const val CLASS_KATTA_RAHMAT = 23
        const val CLASS_TUSHUNMADIM = 52
        const val CLASS_AJOYIB = 59
        const val CLASS_QONGIROQ = 70
        const val CLASS_DACTYL_A = 87
        const val CLASS_DACTYL_I = 94
        const val CLASS_DACTYL_L = 97
        const val CLASS_DACTYL_U = 106
        const val CLASS_NOL = 116
        const val CLASS_UCH = 117
        const val CLASS_BESH = 118
        const val CLASS_OLTI = 119
        const val CLASS_YETTI = 120
        const val CLASS_SAKKIZ = 121
        const val CLASS_TOQQIZ = 122
        const val CLASS_ON = 123
        const val CLASS_OGRIQ = 178
        const val CLASS_KATTA = 368
        const val CLASS_UY = 439
        const val CLASS_OVQAT = 453
        const val CLASS_QAYERDA = 579
    }
}
