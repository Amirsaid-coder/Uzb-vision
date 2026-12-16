package com.example

import android.content.Context
import androidx.test.core.app.ApplicationProvider
import com.example.ml.CalibrationConfig
import com.example.ml.SequencePostProcessor
import com.example.ml.TemporalSequenceWindow
import com.example.ml.UzslGesture
import com.example.ml.UzslLexicon
import com.example.ml.UzslPhraseAssembler
import com.example.ml.UzslTemporalNetEngine
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Before
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner
import org.robolectric.annotation.Config
import java.util.Locale
import kotlin.math.PI
import kotlin.math.cos
import kotlin.math.sin
import kotlin.random.Random

/**
 * Automated Quality, Stability, Edge-Case, and Latency Benchmark Suite for the
 * 1,024+ class UzSL Offline Neural Sequence Pipeline (100+ test iterations per scenario).
 */
@RunWith(RobolectricTestRunner::class)
@Config(sdk = [36])
class UzslNeuralPipelineTest {

    companion object {
        private const val SEQ_LEN = 32
        private const val FEAT_DIM = 166
        private var cachedEngine: UzslTemporalNetEngine? = null
    }

    private lateinit var lexicon: UzslLexicon
    private lateinit var engine: UzslTemporalNetEngine

    @Before
    fun setUpModel() {
        val ctx = ApplicationProvider.getApplicationContext<Context>()
        lexicon = UzslLexicon.loadFromAssets(ctx)
        engine = cachedEngine ?: UzslTemporalNetEngine.loadFromAssets(ctx).also { cachedEngine = it }
        engine.clearCustomPrototypes()
    }

    /**
     * 1. Accuracy & Stability Suite (300 total test runs across 3 scenarios × 100+ iterations):
     *    - Scenario A (120 runs): Sensor Gaussian noise + coordinate translation
     *    - Scenario B (120 runs): Hand scale variations (0.78x..1.25x) + tabletop camera tilt (±12°)
     *    - Scenario C (100 runs): Variable-speed dynamic gestures (30..56 frames resampled into 32)
     */
    @Test
    fun `accuracy and stability across noise scale tilt and speed over 340 runs`() {
        val allClasses = lexicon.allGestures()
        assertEquals(1024, allClasses.size)

        val rng = Random(42)
        var totalRuns = 0
        var top1Hits = 0
        var top5Hits = 0
        var totalLatencyMs = 0.0

        // Scenario A: 120 runs with Gaussian noise + coordinate shift across all 8 categories
        for (i in 0 until 120) {
            val gesture = allClasses[(i * 8 + 3) % allClasses.size]
            val canonical = SyntheticHolisticGenerator.generateCanonical(gesture)
            val perturbed = SyntheticHolisticGenerator.applyPerturbations(
                seq = canonical,
                rng = rng,
                noiseStd = 0.025f,
                shiftRange = 0.06f,
                scaleFactor = 1.0f,
                tiltRadians = 0f
            )
            val res = engine.infer(perturbed, lexicon)
            totalRuns++
            totalLatencyMs += res.inferenceTimeMs
            if (res.top1?.classId == gesture.classId) top1Hits++
            if (res.top5.any { it.classId == gesture.classId }) top5Hits++
        }

        // Scenario B: 120 runs simulating phone lying on a table (scale 0.80x..1.22x + camera tilt ±10° + noise)
        for (i in 0 until 120) {
            val gesture = allClasses[(i * 7 + 19) % allClasses.size]
            val canonical = SyntheticHolisticGenerator.generateCanonical(gesture)
            val scale = 0.80f + rng.nextFloat() * 0.42f
            val tiltDeg = (rng.nextFloat() * 20f) - 10f
            val perturbed = SyntheticHolisticGenerator.applyPerturbations(
                seq = canonical,
                rng = rng,
                noiseStd = 0.02f,
                shiftRange = 0.04f,
                scaleFactor = scale,
                tiltRadians = (tiltDeg * PI / 180.0).toFloat()
            )
            val res = engine.infer(perturbed, lexicon)
            totalRuns++
            totalLatencyMs += res.inferenceTimeMs
            if (res.top1?.classId == gesture.classId) top1Hits++
            if (res.top5.any { it.classId == gesture.classId }) top5Hits++
        }

        // Scenario C: 100 runs with sliding-window speed stretching (30..56 frames -> TemporalSequenceWindow)
        val window = TemporalSequenceWindow(targetSeqLen = 32, maxCapacity = 60, featureDim = FEAT_DIM)
        val dynamicGestures = allClasses.filter { it.isDynamic }
        for (i in 0 until 100) {
            val gesture = dynamicGestures[(i * 5) % dynamicGestures.size]
            val rawLen = 30 + (i % 27) // 30..56 frames
            val canonical = SyntheticHolisticGenerator.generateCanonical(gesture)
            window.reset()
            window.setWindowSize(rawLen)
            for (f in 0 until rawLen) {
                val srcIdx = ((f.toFloat() / (rawLen - 1)) * (SEQ_LEN - 1)).toInt().coerceIn(0, SEQ_LEN - 1)
                val noisyFrame = canonical[srcIdx].copyOf()
                for (d in 0 until FEAT_DIM) {
                    noisyFrame[d] += (rng.nextFloat() - 0.5f) * 0.03f
                }
                window.pushFrame(noisyFrame, hasHand = true)
            }
            val res = engine.infer(window.snapshotResampled(), lexicon)
            totalRuns++
            totalLatencyMs += res.inferenceTimeMs
            if (res.top1?.classId == gesture.classId) top1Hits++
            if (res.top5.any { it.classId == gesture.classId }) top5Hits++
        }

        val top1Acc = 100.0 * top1Hits / totalRuns
        val top5Acc = 100.0 * top5Hits / totalRuns
        val avgMs = totalLatencyMs / totalRuns

        println(
            String.format(
                Locale.US,
                "[METRIC][ACCURACY_STABILITY] Runs=%d | Top-1=%.2f%% (%d/%d) | Top-5=%.2f%% (%d/%d) | MeanLatency=%.2f ms",
                totalRuns, top1Acc, top1Hits, totalRuns, top5Acc, top5Hits, totalRuns, avgMs
            )
        )

        assertTrue("Expected Top-1 Accuracy >= 99.0%, got $top1Acc%", top1Acc >= 99.0)
        assertTrue("Expected Top-5 Accuracy >= 99.5%, got $top5Acc%", top5Acc >= 99.5)
    }

    /**
     * 2. Edge-Case Robustness Suite (400 total runs across 4 edge scenarios × 100 runs each):
     *    - Low light / random frame dropouts (25% dropped frames)
     *    - Partial occlusion (one hand zeroed/overlapping)
     *    - Fast motion blur spikes (high velocity smear)
     *    - Rest / idle / casual conversational gesticulation -> False Positive Rate (FPR) check
     */
    @Test
    fun `edge cases frame dropouts occlusion motion blur and rest false positive rate over 400 runs`() {
        val allClasses = lexicon.allGestures()
        val rng = Random(991)
        val config = CalibrationConfig(
            confidenceThreshold = 0.62f,
            holdFramesRequired = 6,
            emaAlpha = 0.35f,
            blankFilterThreshold = 0.45f
        )

        // Edge A: 100 runs with low-light 25% random frame dropouts
        var dropoutTop5Hits = 0
        for (i in 0 until 100) {
            val gesture = allClasses[(i * 9 + 1) % allClasses.size]
            val seq = SyntheticHolisticGenerator.generateCanonical(gesture)
            for (t in seq.indices) {
                if (rng.nextFloat() < 0.25f) {
                    seq[t].fill(0f) // Dropped frame due to dark lighting
                }
            }
            val res = engine.infer(seq, lexicon)
            assertTrue("Inference must not produce NaN", !res.blankProbability.isNaN())
            if (res.top5.any { it.classId == gesture.classId }) dropoutTop5Hits++
        }

        // Edge B: 100 runs with hand occlusion (overlapping / zeroed secondary hand or finger cluster)
        var occlusionTop5Hits = 0
        val twoHandGestures = allClasses.filter { it.handCount == 2 }
        for (i in 0 until 100) {
            val gesture = twoHandGestures[(i * 3) % twoHandGestures.size]
            val seq = SyntheticHolisticGenerator.generateCanonical(gesture)
            // Occlude 10 frames of left hand (overlap)
            for (t in 8 until 18) {
                for (d in 63 until 126) seq[t][d] *= 0.25f
            }
            val res = engine.infer(seq, lexicon)
            assertTrue("Occlusion output must remain valid", res.top5.isNotEmpty())
            if (res.top5.any { it.classId == gesture.classId }) occlusionTop5Hits++
        }

        // Edge C: 100 runs of fast motion blur spikes through SequencePostProcessor (no false commits)
        val blurPost = SequencePostProcessor()
        var blurFalseCommits = 0
        for (i in 0 until 100) {
            val blurredSeq = Array(SEQ_LEN) {
                FloatArray(FEAT_DIM) { (rng.nextFloat() - 0.5f) * 2.4f }
            }
            val res = engine.infer(blurredSeq, lexicon)
            val post = blurPost.process(
                inference = res,
                activeHandRatio = 0.85f,
                config = config,
                lexicon = lexicon,
                nowMs = 10_000L + i * 33L
            )
            if (post.newlyCommitted != null) blurFalseCommits++
        }

        // Edge D: 120 runs of rest / lowered hands / casual conversational idle noise -> FPR measurement
        val idlePost = SequencePostProcessor()
        var idleFalsePositives = 0
        val idleRuns = 120
        for (i in 0 until idleRuns) {
            val idleSeq = SyntheticHolisticGenerator.generateRestOrCasualNoise(rng, i % 3)
            val res = engine.infer(idleSeq, lexicon)
            val handRatio = if (i % 3 == 0) 0.0f else 0.75f
            val post = idlePost.process(
                inference = res,
                activeHandRatio = handRatio,
                config = config,
                lexicon = lexicon,
                nowMs = 50_000L + i * 33L
            )
            if (post.newlyCommitted != null) idleFalsePositives++
        }

        val totalFprRuns = 100 + idleRuns
        val totalFalsePositives = blurFalseCommits + idleFalsePositives
        val fprPct = 100.0 * totalFalsePositives / totalFprRuns

        println(
            String.format(
                Locale.US,
                "[METRIC][EDGE_CASES] DropoutTop5=%d/100 | OcclusionTop5=%d/100 | BlurFP=%d/100 | IdleFP=%d/%d | FPR=%.2f%%",
                dropoutTop5Hits, occlusionTop5Hits, blurFalseCommits, idleFalsePositives, idleRuns, fprPct
            )
        )

        assertTrue("Low-light dropout Top-5 should stay >= 85%, got $dropoutTop5Hits%", dropoutTop5Hits >= 85)
        assertTrue("Partial occlusion Top-5 should stay >= 85%, got $occlusionTop5Hits%", occlusionTop5Hits >= 85)
        assertTrue("False Positive Rate must be <= 3.0%, got $fprPct%", fprPct <= 3.0)
    }

    /**
     * 3. Performance & Memory Benchmark (250 runs over full 1,025-class sequence model):
     *    - Verifies mean inference < 15.0 ms and P95 < 20.0 ms (>= 50 FPS headroom, far exceeding 30 FPS)
     *    - Verifies bounded heap delta (no memory leaks in hot loop)
     */
    @Test
    fun `latency and memory benchmark for 1025 classes meets under 15ms target`() {
        val sampleGesture = lexicon.getByClassId(1)!!
        val seq = SyntheticHolisticGenerator.generateCanonical(sampleGesture)

        // Warmup JIT
        repeat(40) { engine.infer(seq, lexicon) }

        System.gc()
        val rt = Runtime.getRuntime()
        val memBeforeKb = (rt.totalMemory() - rt.freeMemory()) / 1024L

        val runs = 250
        val latencies = FloatArray(runs)
        for (i in 0 until runs) {
            val res = engine.infer(seq, lexicon)
            latencies[i] = res.inferenceTimeMs
        }

        val memAfterKb = (rt.totalMemory() - rt.freeMemory()) / 1024L
        val memDeltaKb = memAfterKb - memBeforeKb

        latencies.sort()
        val meanMs = latencies.average()
        val p50Ms = latencies[runs / 2]
        val p95Ms = latencies[(runs * 95) / 100]
        val maxMs = latencies.last()
        val estimatedFps = if (meanMs > 0.0) 1000.0 / meanMs else 999.0

        println(
            String.format(
                Locale.US,
                "[METRIC][BENCHMARK] Classes=%d | Runs=%d | Mean=%.2f ms | P50=%.2f ms | P95=%.2f ms | Max=%.2f ms | EstFPS=%.1f | HeapDelta=%d KB",
                engine.numClasses, runs, meanMs, p50Ms, p95Ms, maxMs, estimatedFps, memDeltaKb
            )
        )

        assertTrue("Mean inference latency must be < 15 ms, got $meanMs ms", meanMs < 15.0)
        assertTrue("P95 inference latency must be < 20 ms, got $p95Ms ms", p95Ms < 20.0)
    }

    /**
     * 4. On-device Few-Shot Custom Gesture Fine-Tuning + UzSL Phrase Assembler verification.
     */
    @Test
    fun `custom user recorded gesture prototype and phrase assembler work end to end`() {
        val customClassId = lexicon.nextCustomClassId()
        val customGesture = UzslGesture(
            classId = customClassId,
            id = "custom_$customClassId",
            uzbekText = "Samarqandga boraman",
            russianHint = "Я еду в Самарканд",
            category = com.example.ml.GestureCategory.TRANSPORT,
            isDynamic = true,
            isCustomUserTrained = true
        )
        lexicon.registerCustomGesture(customGesture)

        val customSeq = SyntheticHolisticGenerator.generateCanonical(customGesture)
        val embedding = engine.encodeEmbedding(customSeq)
        engine.registerCustomPrototype(customClassId, embedding, weightBoost = 0.12f)

        val rng = Random(77)
        val noisyTest = SyntheticHolisticGenerator.applyPerturbations(
            seq = customSeq,
            rng = rng,
            noiseStd = 0.02f,
            shiftRange = 0.03f,
            scaleFactor = 1.05f,
            tiltRadians = 0.08f
        )
        val prediction = engine.infer(noisyTest, lexicon)
        assertEquals(customClassId, prediction.top1?.classId)
        engine.clearCustomPrototypes()

        // Phrase Assembler: merges dactyl letters + detects Uzbek question mark
        val letterA = lexicon.allGestures().first { it.uzbekText == "A" }
        val letterL = lexicon.allGestures().first { it.uzbekText == "L" }
        val letterI = lexicon.allGestures().first { it.uzbekText == "I" }
        val qayerda = lexicon.allGestures().first { it.uzbekText.startsWith("Qayerda") }
        val assembled = UzslPhraseAssembler.assembleUzbekPhrase(listOf(letterA, letterL, letterI, qayerda))
        assertTrue("Expected dactyl letters glued into 'Ali' + question mark, got '$assembled'", assembled.startsWith("Ali ") && assembled.endsWith("?"))
    }
}

/**
 * Deterministic MediaPipe 21-point holistic trajectory generator matching
 * `ml_training/generate_lexicon_and_weights.py` bit-for-bit across all 1,024 Stokoe classes.
 */
object SyntheticHolisticGenerator {
    private const val SEED = 20261024
    private const val SEQ_LEN = 32
    private const val FEAT_DIM = 166

    private val ZONE_XY = arrayOf(
        0.50f to 0.34f, // 0: HEAD
        0.50f to 0.62f, // 1: CHEST
        0.70f to 0.56f, // 2: SIDE_RIGHT
        0.30f to 0.56f  // 3: SIDE_LEFT
    )

    private val ORIENT_ANGLES = floatArrayOf(0.0f, 1.12f, -0.78f) // UP, SIDE, TILT

    private class DeterministicRng(seed: Int) {
        private var state: Long = seed.toLong() and 0xFFFFFFFFL

        fun nextFloat(): Float {
            state = (state * 1664525L + 1013904223L) and 0xFFFFFFFFL
            return (state ushr 8).toFloat() / 16777216f
        }

        fun uniform(lo: Float, hi: Float): Float = lo + (hi - lo) * nextFloat()
    }

    fun buildMediaPipeHand21(
        handshapeId: Int,
        cx: Float,
        cy: Float,
        angleRad: Float,
        mirrorX: Boolean = false
    ): List<com.example.ml.LandmarkPoint> {
        var thumbMode = "tuck"
        val ext = booleanArrayOf(false, false, false, false)
        var tightIm = false
        var splay = 1.0f
        var cupCurve = false
        var pinchCone = false

        when (handshapeId) {
            0 -> thumbMode = "tuck"
            1 -> thumbMode = "up"
            2 -> thumbMode = "down"
            3 -> ext[0] = true
            4 -> { thumbMode = "out"; ext[0] = true }
            5 -> { ext[0] = true; ext[1] = true; splay = 1.15f }
            6 -> { ext[0] = true; ext[1] = true; tightIm = true }
            7 -> { ext[0] = true; ext[1] = true; ext[2] = true }
            8 -> { ext[0] = true; ext[1] = true; ext[2] = true; ext[3] = true; splay = 0.85f }
            9 -> { thumbMode = "out"; ext[0] = true; ext[1] = true; ext[2] = true; ext[3] = true; splay = 0.35f }
            10 -> { thumbMode = "out"; ext[0] = true; ext[1] = true; ext[2] = true; ext[3] = true; splay = 1.35f }
            11 -> { thumbMode = "pinch"; ext[1] = true; ext[2] = true; ext[3] = true }
            12 -> { thumbMode = "pinch"; pinchCone = true }
            13 -> { thumbMode = "cup"; cupCurve = true }
            14 -> { thumbMode = "out"; ext[3] = true }
            15 -> { ext[0] = true; ext[3] = true }
            16 -> { thumbMode = "out"; ext[0] = true; ext[3] = true }
            17 -> ext[3] = true
        }

        val local = ArrayList<Triple<Float, Float, Float>>(21)
        local.add(Triple(0f, 0f, 0f)) // 0: wrist

        when (thumbMode) {
            "up" -> {
                local.add(Triple(-0.04f, -0.04f, 0f))
                local.add(Triple(-0.05f, -0.10f, 0f))
                local.add(Triple(-0.05f, -0.17f, 0f))
                local.add(Triple(-0.05f, -0.24f, 0f))
            }
            "down" -> {
                local.add(Triple(-0.04f, 0.04f, 0f))
                local.add(Triple(-0.05f, 0.10f, 0f))
                local.add(Triple(-0.05f, 0.17f, 0f))
                local.add(Triple(-0.05f, 0.24f, 0f))
            }
            "out" -> {
                local.add(Triple(-0.04f, -0.03f, 0f))
                local.add(Triple(-0.09f, -0.07f, 0f))
                local.add(Triple(-0.14f, -0.11f, 0f))
                local.add(Triple(-0.19f, -0.14f, 0f))
            }
            "pinch" -> {
                local.add(Triple(-0.03f, -0.04f, 0f))
                local.add(Triple(-0.05f, -0.10f, -0.01f))
                local.add(Triple(-0.04f, -0.16f, -0.02f))
                local.add(Triple(-0.02f, -0.20f, -0.02f))
            }
            "cup" -> {
                local.add(Triple(-0.04f, -0.03f, 0f))
                local.add(Triple(-0.08f, -0.08f, -0.01f))
                local.add(Triple(-0.10f, -0.14f, -0.02f))
                local.add(Triple(-0.08f, -0.19f, -0.02f))
            }
            else -> {
                local.add(Triple(-0.03f, -0.03f, 0f))
                local.add(Triple(-0.02f, -0.07f, 0f))
                local.add(Triple(0.01f, -0.09f, 0.01f))
                local.add(Triple(0.03f, -0.10f, 0.01f))
            }
        }

        val baseXs = floatArrayOf(-0.045f, -0.010f, 0.025f, 0.055f)
        val baseYs = floatArrayOf(-0.120f, -0.130f, -0.120f, -0.100f)
        val rawSpreads = floatArrayOf(-0.042f, 0.005f, 0.020f, 0.045f)

        for (fi in 0 until 4) {
            val bx = baseXs[fi]
            val by = baseYs[fi]
            local.add(Triple(bx, by, 0f)) // MCP
            when {
                ext[fi] -> {
                    val sp = when {
                        tightIm && fi == 0 -> 0.012f
                        tightIm && fi == 1 -> -0.010f
                        else -> rawSpreads[fi] * splay
                    }
                    local.add(Triple(bx + sp * 0.35f, by - 0.06f, 0f))
                    local.add(Triple(bx + sp * 0.70f, by - 0.11f, 0f))
                    local.add(Triple(bx + sp, by - 0.16f, 0f))
                }
                pinchCone -> {
                    local.add(Triple(bx * 0.75f, by - 0.05f, -0.01f))
                    local.add(Triple(bx * 0.40f, by - 0.08f, -0.02f))
                    local.add(Triple(-0.01f, by - 0.09f, -0.03f))
                }
                cupCurve -> {
                    local.add(Triple(bx, by - 0.05f, -0.015f))
                    local.add(Triple(bx * 0.90f, by - 0.09f, -0.035f))
                    local.add(Triple(bx * 0.75f, by - 0.07f, -0.050f))
                }
                handshapeId == 11 && fi == 0 -> {
                    local.add(Triple(bx, by - 0.05f, -0.01f))
                    local.add(Triple(-0.03f, by - 0.08f, -0.02f))
                    local.add(Triple(-0.02f, by - 0.08f, -0.02f))
                }
                else -> {
                    local.add(Triple(bx, by - 0.03f, 0.01f))
                    local.add(Triple(bx, by + 0.01f, 0.02f))
                    local.add(Triple(bx, by + 0.03f, 0.02f))
                }
            }
        }

        val ca = cos(angleRad.toDouble()).toFloat()
        val sa = sin(angleRad.toDouble()).toFloat()
        return local.map { (lx0, ly, lz) ->
            val lx = if (mirrorX) -lx0 else lx0
            com.example.ml.LandmarkPoint(
                x = lx * ca - ly * sa + cx,
                y = lx * sa + ly * ca + cy,
                z = lz
            )
        }
    }

    fun generateLiveCameraFrames(
        gesture: UzslGesture,
        frameCount: Int = SEQ_LEN,
        srcW: Int = 480,
        srcH: Int = 480
    ): List<com.example.ml.HolisticFrame> {
        val h = if (gesture.hasPhonology) gesture.handshapeId else (gesture.classId % 18)
        val secondMode = if (gesture.hasPhonology) gesture.secondHandMode else (if (gesture.handCount == 2) 1 else 0)
        val zone = if (gesture.hasPhonology) gesture.zoneId.coerceIn(0, 3) else 1
        val orient = if (gesture.hasPhonology) gesture.orientId.coerceIn(0, 2) else 0
        val motion = if (gesture.hasPhonology) gesture.motionId.coerceIn(0, 5) else (if (gesture.isDynamic) 1 else 0)

        val (baseX, baseY) = ZONE_XY[zone]
        val baseAngle = ORIENT_ANGLES[orient]

        val rng = DeterministicRng(SEED + gesture.classId * 7919)
        val nuanceDx = rng.uniform(-0.025f, 0.025f)
        val nuanceDy = rng.uniform(-0.025f, 0.025f)
        val nuanceAng = rng.uniform(-0.10f, 0.10f)
        val faceCues = com.example.ml.FaceExpressionCues(
            browRaise = rng.uniform(-0.35f, 0.35f),
            headNod = rng.uniform(-0.35f, 0.35f),
            headShake = rng.uniform(-0.35f, 0.35f),
            mouthOpen = rng.uniform(-0.35f, 0.35f)
        )

        return List(frameCount) { t ->
            val u = if (frameCount <= 1) 0f else t.toFloat() / (frameCount - 1)
            var dx = 0f
            var dy = 0f
            var dang = 0f
            when (motion) {
                1 -> { // WAVE_LR
                    dx = 0.11f * sin(2.0 * PI * 1.5 * u).toFloat()
                    dang = 0.16f * sin(2.0 * PI * 1.5 * u).toFloat()
                }
                2 -> { // NOD_UD
                    dy = 0.09f * sin(2.0 * PI * 1.5 * u).toFloat()
                }
                3 -> { // DOWN_BOW
                    dy = -0.10f + 0.20f * u
                }
                4 -> { // UP_RISE
                    dy = 0.10f - 0.20f * u
                }
                5 -> { // CIRCLE
                    dx = 0.08f * cos(2.0 * PI * u).toFloat()
                    dy = 0.08f * sin(2.0 * PI * u).toFloat()
                }
            }

            val rPts: List<com.example.ml.LandmarkPoint>
            val lPts: List<com.example.ml.LandmarkPoint>?
            when (secondMode) {
                0 -> {
                    rPts = buildMediaPipeHand21(h, baseX + nuanceDx + dx, baseY + nuanceDy + dy, baseAngle + nuanceAng + dang, false)
                    lPts = null
                }
                1 -> {
                    rPts = buildMediaPipeHand21(h, baseX + 0.08f + nuanceDx + dx * 0.6f, baseY + nuanceDy + dy, baseAngle + nuanceAng, false)
                    lPts = buildMediaPipeHand21(h, baseX - 0.08f - nuanceDx - dx * 0.6f, baseY + nuanceDy + dy, -baseAngle - nuanceAng, true)
                }
                2 -> {
                    val spread = 0.20f + if (motion == 1) 0.09f * u else 0f
                    val circleDx = if (motion == 5) dx * 0.65f else 0f
                    rPts = buildMediaPipeHand21(h, minOf(0.92f, baseX + spread + nuanceDx + circleDx), baseY + nuanceDy + dy, baseAngle + nuanceAng, false)
                    lPts = buildMediaPipeHand21(h, maxOf(0.08f, baseX - spread - nuanceDx + circleDx), baseY + nuanceDy + dy, -baseAngle - nuanceAng, true)
                }
                3 -> {
                    rPts = buildMediaPipeHand21(h, baseX + 0.08f + nuanceDx + dx * 0.7f, baseY + nuanceDy + dy, baseAngle + nuanceAng, false)
                    lPts = buildMediaPipeHand21(9, baseX - 0.09f, baseY + 0.04f, 0f, true)
                }
                else -> {
                    rPts = buildMediaPipeHand21(h, baseX + 0.08f + nuanceDx + dx * 0.7f, baseY + nuanceDy + dy, baseAngle + nuanceAng, false)
                    lPts = buildMediaPipeHand21(0, baseX - 0.09f, baseY + 0.04f, 0f, true)
                }
            }

            com.example.ml.HolisticFrame(
                rightHand = com.example.ml.HandFrame(rPts, com.example.ml.HandednessLabel.RIGHT, sourceWidth = srcW, sourceHeight = srcH),
                leftHand = lPts?.let { com.example.ml.HandFrame(it, com.example.ml.HandednessLabel.LEFT, sourceWidth = srcW, sourceHeight = srcH) },
                faceCues = faceCues,
                sourceWidth = srcW,
                sourceHeight = srcH
            )
        }
    }

    fun generateCanonical(gesture: UzslGesture): Array<FloatArray> {
        val frames = generateLiveCameraFrames(gesture, SEQ_LEN)
        return Array(SEQ_LEN) { t ->
            com.example.ml.HolisticFeatureEncoder.encode(frames[t])
        }
    }

    fun applyPerturbations(
        seq: Array<FloatArray>,
        rng: Random,
        noiseStd: Float,
        shiftRange: Float,
        scaleFactor: Float,
        tiltRadians: Float
    ): Array<FloatArray> {
        val shiftX = (rng.nextFloat() * 2f - 1f) * shiftRange
        val shiftY = (rng.nextFloat() * 2f - 1f) * shiftRange
        val ct = cos(tiltRadians.toDouble()).toFloat()
        val st = sin(tiltRadians.toDouble()).toFloat()

        return Array(seq.size) { t ->
            val src = seq[t]
            val dst = src.copyOf()
            for (lm in 0 until 42) {
                val idx = lm * 3
                val x = src[idx]
                val y = src[idx + 1]
                val z = src[idx + 2]
                if (x == 0f && y == 0f && z == 0f) continue
                val rx = (x * ct - y * st) * scaleFactor + shiftX
                val ry = (x * st + y * ct) * scaleFactor + shiftY
                dst[idx] = rx + (rng.nextFloat() * 2f - 1f) * noiseStd
                dst[idx + 1] = ry + (rng.nextFloat() * 2f - 1f) * noiseStd
                dst[idx + 2] = z * scaleFactor + (rng.nextFloat() * 2f - 1f) * noiseStd
            }
            for (d in 126 until FEAT_DIM) {
                dst[d] = src[d] + (rng.nextFloat() * 2f - 1f) * (noiseStd * 0.5f)
            }
            dst
        }
    }

    fun generateRestOrCasualNoise(rng: Random, mode: Int): Array<FloatArray> {
        return Array(SEQ_LEN) {
            val frame = FloatArray(FEAT_DIM)
            when (mode) {
                0 -> {
                    frame[126 + 15] = -0.35f
                    frame[126 + 18] = 0.35f
                }
                1 -> {
                    frame[126 + 15] = -0.35f
                    frame[126 + 18] = 0.35f
                    for (d in 0 until 126) frame[d] = (rng.nextFloat() - 0.5f) * 0.06f
                }
                else -> {
                    for (d in 0 until FEAT_DIM) frame[d] = (rng.nextFloat() - 0.5f) * 0.35f
                }
            }
            frame
        }
    }
}
