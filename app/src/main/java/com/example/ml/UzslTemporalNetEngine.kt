package com.example.ml

import android.content.Context
import android.util.Log
import org.tensorflow.lite.Interpreter
import java.io.DataInputStream
import java.io.FileInputStream
import java.io.InputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.channels.FileChannel
import kotlin.math.exp
import kotlin.math.min
import kotlin.math.sqrt
import kotlin.math.tanh

/**
 * Sliding temporal sequence buffer supporting 30–60 frame capture windows,
 * resampling smoothly into a fixed [targetSeqLen, featureDim] tensor with zero GC churn.
 */
class TemporalSequenceWindow(
    val targetSeqLen: Int = 32,
    val maxCapacity: Int = 60,
    val featureDim: Int = HolisticFeatureEncoder.FEATURE_DIM
) {
    private val ring = Array(maxCapacity) { FloatArray(featureDim) }
    private val hasHandFlags = BooleanArray(maxCapacity)
    private val resampled = Array(targetSeqLen) { FloatArray(featureDim) }
    private var head = 0
    private var count = 0
    private var activeWindowSize = 32

    fun setWindowSize(size: Int) {
        activeWindowSize = size.coerceIn(30, maxCapacity)
    }

    val currentFilledFrames: Int
        get() = min(count, activeWindowSize)

    val activeHandRatio: Float
        get() {
            val n = currentFilledFrames
            if (n == 0) return 0f
            var active = 0
            val start = (head - n + maxCapacity) % maxCapacity
            for (i in 0 until n) {
                if (hasHandFlags[(start + i) % maxCapacity]) active++
            }
            return active.toFloat() / n.toFloat()
        }

    /**
     * Hand presence ratio over the most recent 10 frames so live gesture recognition
     * responds immediately (~160 ms) when the user raises their hand after idle standby.
     */
    val recentHandRatio: Float
        get() {
            val n = min(currentFilledFrames, 10)
            if (n == 0) return 0f
            var active = 0
            val start = (head - n + maxCapacity) % maxCapacity
            for (i in 0 until n) {
                if (hasHandFlags[(start + i) % maxCapacity]) active++
            }
            return active.toFloat() / n.toFloat()
        }

    fun pushFrame(features: FloatArray, hasHand: Boolean) {
        val dst = ring[head]
        System.arraycopy(features, 0, dst, 0, min(features.size, featureDim))
        hasHandFlags[head] = hasHand
        head = (head + 1) % maxCapacity
        if (count < maxCapacity) count++
    }

    /**
     * Resamples the latest [activeWindowSize] frames linearly into [targetSeqLen] slots.
     */
    fun snapshotResampled(): Array<FloatArray> {
        val n = currentFilledFrames
        if (n == 0) {
            for (t in 0 until targetSeqLen) resampled[t].fill(0f)
            return resampled
        }
        val start = (head - n + maxCapacity) % maxCapacity
        if (n == 1) {
            val src = ring[start]
            for (t in 0 until targetSeqLen) {
                System.arraycopy(src, 0, resampled[t], 0, featureDim)
            }
            return resampled
        }

        val scale = (n - 1).toFloat() / (targetSeqLen - 1).toFloat()
        for (t in 0 until targetSeqLen) {
            val pos = t * scale
            val i0 = pos.toInt().coerceIn(0, n - 1)
            val i1 = (i0 + 1).coerceIn(0, n - 1)
            val frac = pos - i0
            val f0 = ring[(start + i0) % maxCapacity]
            val f1 = ring[(start + i1) % maxCapacity]
            val out = resampled[t]
            if (frac < 1e-4f || i0 == i1) {
                System.arraycopy(f0, 0, out, 0, featureDim)
            } else {
                val inv = 1f - frac
                for (d in 0 until featureDim) {
                    out[d] = f0[d] * inv + f1[d] * frac
                }
            }
        }
        return resampled
    }

    /**
     * Returns an independent deep copy of the current 32x166 window for dataset recording.
     */
    fun copyRecordedSequence(): Array<FloatArray> {
        val snap = snapshotResampled()
        return Array(targetSeqLen) { t -> snap[t].copyOf() }
    }

    fun reset() {
        head = 0
        count = 0
        hasHandFlags.fill(false)
    }
}

/**
 * Contract for offline 1024+ class neural sequence recognition engines.
 */
interface UzslSequenceEngine {
    val backendName: String
    val numClasses: Int
    val sequenceLength: Int
    val featureDim: Int

    fun infer(sequence: Array<FloatArray>, lexicon: UzslLexicon): NeuralInferenceResult
    fun encodeEmbedding(sequence: Array<FloatArray>): FloatArray
    fun registerCustomPrototype(classId: Int, embedding: FloatArray, weightBoost: Float = 0.06f)
    fun clearCustomPrototypes()
    fun close()
}

/**
 * High-speed, zero-allocation 1D-CNN + Gated-GRU + Temporal Attention neural sequence classifier
 * supporting 1,024+ UzSL classes + _BLANK_ class 0 + runtime few-shot prototype personalization.
 *
 * Automatically delegates inference to LiteRT (TFLite) when `assets/uzsl_1024_seq.tflite` is bundled,
 * otherwise runs native float32 weights from `assets/uzsl_1024_weights.bin` in ~1–4 ms per frame.
 */
class UzslTemporalNetEngine private constructor(
    override val sequenceLength: Int,
    override val featureDim: Int,
    private val hiddenDim: Int,
    override val numClasses: Int,
    private val wStem: FloatArray,
    private val bStem: FloatArray,
    private val wDw: FloatArray,
    private val wPw: FloatArray,
    private val bPw: FloatArray,
    private val wGruZ: FloatArray,
    private val uGruZ: FloatArray,
    private val bGruZ: FloatArray,
    private val wGruH: FloatArray,
    private val uGruH: FloatArray,
    private val bGruH: FloatArray,
    private val wAtt: FloatArray,
    private val wCls: FloatArray,
    private val bCls: FloatArray,
    private var tfliteInterpreter: Interpreter? = null
) : UzslSequenceEngine {

    private val stridedLen = sequenceLength / 2

    // Pre-allocated scratch buffers (zero heap allocations in the real-time inference loop)
    private val stemBuf = FloatArray(sequenceLength * hiddenDim)
    private val dwBuf = FloatArray(sequenceLength * hiddenDim)
    private val convBuf = FloatArray(stridedLen * hiddenDim)
    private val hStates = FloatArray(stridedLen * hiddenDim)
    private val hPrev = FloatArray(hiddenDim)
    private val attWeights = FloatArray(stridedLen)
    private val embScratch = FloatArray(hiddenDim)
    private val logitsScratch = FloatArray(numClasses)
    private val probsScratch = FloatArray(numClasses)
    private val top5Indices = IntArray(5)
    private val top5Values = FloatArray(5)

    // User-recorded on-device prototypes (classId -> L2-normalized 64-dim centroid + boost)
    private val customPrototypes = LinkedHashMap<Int, Pair<FloatArray, Float>>()
    private val lock = Any()

    override val backendName: String
        get() = if (tfliteInterpreter != null) "LiteRT-TFLite-1024" else "TemporalNet-1024 (1D-CNN+GRU)"

    override fun encodeEmbedding(sequence: Array<FloatArray>): FloatArray = synchronized(lock) {
        forwardEncoderLocked(sequence)
        embScratch.copyOf()
    }

    override fun infer(sequence: Array<FloatArray>, lexicon: UzslLexicon): NeuralInferenceResult = synchronized(lock) {
        val startNs = System.nanoTime()

        // Always compute 64-dim neural sequence embedding (also powers custom prototype matching)
        forwardEncoderLocked(sequence)

        val interpreter = tfliteInterpreter
        val totalClasses: Int
        val activeProbs: FloatArray

        if (interpreter != null) {
            val tfliteInput = Array(1) { sequence }
            val tfliteOutput = Array(1) { FloatArray(numClasses) }
            interpreter.run(tfliteInput, tfliteOutput)
            System.arraycopy(tfliteOutput[0], 0, probsScratch, 0, numClasses)
            totalClasses = numClasses
            activeProbs = probsScratch
        } else {
            // Layer 4: 1025-class Dense Cosine-Linear Head + Temperature Softmax
            val invTemp = 1f / SOFTMAX_TEMPERATURE
            var maxLogit = Float.NEGATIVE_INFINITY

            for (c in 0 until numClasses) {
                val rowOff = c * hiddenDim
                var dot = 0f
                var i = 0
                while (i < hiddenDim) {
                    dot += wCls[rowOff + i] * embScratch[i]
                    i++
                }
                val custom = customPrototypes[c]
                if (custom != null) {
                    var cDot = 0f
                    val proto = custom.first
                    for (k in 0 until hiddenDim) cDot += proto[k] * embScratch[k]
                    if (cDot + custom.second > dot) {
                        dot = cDot + custom.second
                    }
                }
                val scaled = (dot + bCls[c]) * invTemp
                logitsScratch[c] = scaled
                if (scaled > maxLogit) maxLogit = scaled
            }

            // Extra custom classes beyond initial 1024
            val extraEntries = customPrototypes.entries.filter { it.key >= numClasses }
            val extraLogits = if (extraEntries.isNotEmpty()) {
                FloatArray(extraEntries.size) { idx ->
                    val proto = extraEntries[idx].value.first
                    val boost = extraEntries[idx].value.second
                    var dot = 0f
                    for (k in 0 until hiddenDim) dot += proto[k] * embScratch[k]
                    val scaled = (dot + boost) * invTemp
                    if (scaled > maxLogit) maxLogit = scaled
                    scaled
                }
            } else {
                null
            }

            var sumExp = 0.0
            for (c in 0 until numClasses) {
                val e = exp((logitsScratch[c] - maxLogit).toDouble())
                probsScratch[c] = e.toFloat()
                sumExp += e
            }
            if (extraLogits != null) {
                for (i in extraLogits.indices) {
                    val e = exp((extraLogits[i] - maxLogit).toDouble())
                    extraLogits[i] = e.toFloat()
                    sumExp += e
                }
            }
            val invSum = (1.0 / (sumExp + 1e-12)).toFloat()
            for (c in 0 until numClasses) {
                probsScratch[c] *= invSum
            }

            // Extract Top-5 gesture classes (excluding class 0 = _BLANK_)
            top5Indices.fill(-1)
            top5Values.fill(-1f)
            for (c in 1 until numClasses) {
                insertTop5(c, probsScratch[c])
            }
            if (extraLogits != null) {
                for (i in extraLogits.indices) {
                    val prob = extraLogits[i] * invSum
                    insertTop5(extraEntries[i].key, prob)
                }
            }

            val top5 = ArrayList<RankedPrediction>(5)
            for (k in 0 until 5) {
                val cid = top5Indices[k]
                if (cid > 0 && top5Values[k] > 0f) {
                    top5.add(
                        RankedPrediction(
                            classId = cid,
                            gesture = lexicon.getByClassId(cid),
                            probability = top5Values[k]
                        )
                    )
                }
            }

            val top1Cid = top5.firstOrNull()?.classId ?: -1
            val isCustomWinner = customPrototypes.containsKey(top1Cid)
            val elapsedMs = (System.nanoTime() - startNs) / 1_000_000f
            return NeuralInferenceResult(
                top5 = top5,
                blankProbability = probsScratch[0],
                inferenceTimeMs = elapsedMs,
                backendName = backendName,
                embedding = embScratch.copyOf(),
                isCustomOrTfliteMatch = isCustomWinner
            )
        }

        // TFLite path Top-5 extraction
        top5Indices.fill(-1)
        top5Values.fill(-1f)
        for (c in 1 until totalClasses) {
            insertTop5(c, activeProbs[c])
        }
        val top5 = ArrayList<RankedPrediction>(5)
        for (k in 0 until 5) {
            val cid = top5Indices[k]
            if (cid > 0 && top5Values[k] > 0f) {
                top5.add(
                    RankedPrediction(
                        classId = cid,
                        gesture = lexicon.getByClassId(cid),
                        probability = top5Values[k]
                    )
                )
            }
        }
        val elapsedMs = (System.nanoTime() - startNs) / 1_000_000f
        NeuralInferenceResult(
            top5 = top5,
            blankProbability = activeProbs[0],
            inferenceTimeMs = elapsedMs,
            backendName = backendName,
            embedding = embScratch.copyOf(),
            isCustomOrTfliteMatch = true
        )
    }

    private fun forwardEncoderLocked(sequence: Array<FloatArray>) {
        // Layer 0: Linear Stem [32, 166] -> [32, 64] + LeakyReLU
        for (t in 0 until sequenceLength) {
            val x = sequence[t]
            val outOff = t * hiddenDim
            for (c in 0 until hiddenDim) {
                var acc = bStem[c]
                val wOff = c * featureDim
                var i = 0
                while (i < featureDim) {
                    acc += wStem[wOff + i] * x[i]
                    i++
                }
                stemBuf[outOff + c] = if (acc > 0f) acc else 0.05f * acc
            }
        }

        // Layer 1a: Depthwise Conv1D (k=3)
        for (t in 0 until sequenceLength) {
            val tPrev = if (t > 0) (t - 1) * hiddenDim else 0
            val tCurr = t * hiddenDim
            val tNext = if (t + 1 < sequenceLength) (t + 1) * hiddenDim else (sequenceLength - 1) * hiddenDim
            for (c in 0 until hiddenDim) {
                val kOff = c * 3
                dwBuf[tCurr + c] = wDw[kOff] * stemBuf[tPrev + c] +
                    wDw[kOff + 1] * stemBuf[tCurr + c] +
                    wDw[kOff + 2] * stemBuf[tNext + c]
            }
        }

        // Layer 1b: Pointwise Conv1D + Residual + LeakyReLU at stride 2 (32 -> 16 steps)
        for (sIdx in 0 until stridedLen) {
            val tOff = (sIdx * 2) * hiddenDim
            val outOff = sIdx * hiddenDim
            for (c in 0 until hiddenDim) {
                var acc = bPw[c]
                val wOff = c * hiddenDim
                var j = 0
                while (j < hiddenDim) {
                    acc += wPw[wOff + j] * dwBuf[tOff + j]
                    j++
                }
                val v = acc + stemBuf[tOff + c]
                convBuf[outOff + c] = if (v > 0f) v else 0.05f * v
            }
        }

        // Layer 2: Gated Temporal GRU-Lite (16 steps, H=64)
        hPrev.fill(0f)
        for (sIdx in 0 until stridedLen) {
            val xOff = sIdx * hiddenDim
            val hOff = sIdx * hiddenDim
            for (c in 0 until hiddenDim) {
                var zPre = bGruZ[c]
                var hPre = bGruH[c]
                val wOff = c * hiddenDim
                var j = 0
                while (j < hiddenDim) {
                    val xj = convBuf[xOff + j]
                    val hpj = hPrev[j]
                    val idx = wOff + j
                    zPre += wGruZ[idx] * xj + uGruZ[idx] * hpj
                    hPre += wGruH[idx] * xj + uGruH[idx] * hpj
                    j++
                }
                val z = 1f / (1f + exp(-zPre.coerceIn(-12f, 12f).toDouble()).toFloat())
                val cand = tanh(hPre.coerceIn(-12f, 12f).toDouble()).toFloat()
                hStates[hOff + c] = (1f - z) * hPrev[c] + z * cand
            }
            System.arraycopy(hStates, hOff, hPrev, 0, hiddenDim)
        }

        // Layer 3: Temporal Attention Pooling + Max Pooling + L2 Norm
        var maxAtt = Float.NEGATIVE_INFINITY
        for (sIdx in 0 until stridedLen) {
            val hOff = sIdx * hiddenDim
            var score = 0f
            for (c in 0 until hiddenDim) {
                score += wAtt[c] * hStates[hOff + c]
            }
            attWeights[sIdx] = score
            if (score > maxAtt) maxAtt = score
        }
        var sumAtt = 0f
        for (sIdx in 0 until stridedLen) {
            val e = exp((attWeights[sIdx] - maxAtt).toDouble()).toFloat()
            attWeights[sIdx] = e
            sumAtt += e
        }
        val invAtt = 1f / (sumAtt + 1e-9f)
        for (sIdx in 0 until stridedLen) {
            attWeights[sIdx] *= invAtt
        }

        var sqNorm = 0f
        for (c in 0 until hiddenDim) {
            var weighted = 0f
            var maxV = Float.NEGATIVE_INFINITY
            for (sIdx in 0 until stridedLen) {
                val hv = hStates[sIdx * hiddenDim + c]
                weighted += attWeights[sIdx] * hv
                if (hv > maxV) maxV = hv
            }
            val combined = 0.7f * weighted + 0.3f * maxV
            embScratch[c] = combined
            sqNorm += combined * combined
        }
        val invNorm = 1f / (sqrt(sqNorm) + 1e-8f)
        for (c in 0 until hiddenDim) {
            embScratch[c] *= invNorm
        }
    }

    private fun insertTop5(classId: Int, prob: Float) {
        if (prob <= top5Values[4]) return
        var pos = 4
        while (pos > 0 && prob > top5Values[pos - 1]) {
            top5Values[pos] = top5Values[pos - 1]
            top5Indices[pos] = top5Indices[pos - 1]
            pos--
        }
        top5Values[pos] = prob
        top5Indices[pos] = classId
    }

    override fun registerCustomPrototype(classId: Int, embedding: FloatArray, weightBoost: Float) {
        if (embedding.size != hiddenDim) return
        // Ensure unit L2 norm
        var sq = 0f
        for (v in embedding) sq += v * v
        val inv = 1f / (sqrt(sq) + 1e-8f)
        val normalized = FloatArray(hiddenDim) { embedding[it] * inv }
        synchronized(lock) {
            customPrototypes[classId] = normalized to weightBoost
        }
    }

    override fun clearCustomPrototypes() = synchronized(lock) {
        customPrototypes.clear()
    }

    override fun close() {
        synchronized(lock) {
            try {
                tfliteInterpreter?.close()
            } catch (_: Throwable) {
            } finally {
                tfliteInterpreter = null
            }
        }
    }

    companion object {
        private const val TAG = "UzslTemporalNetEngine"
        const val WEIGHTS_ASSET = "uzsl_1024_weights.bin"
        const val OPTIONAL_TFLITE_ASSET = "uzsl_1024_seq.tflite"
        private const val SOFTMAX_TEMPERATURE = 0.08f
        private const val HEADER_BYTES = 24

        fun loadFromAssets(context: Context): UzslTemporalNetEngine {
            val interpreter = tryLoadOptionalTflite(context)
            return context.assets.open(WEIGHTS_ASSET).use { stream ->
                loadFromStream(stream, interpreter)
            }
        }

        private fun tryLoadOptionalTflite(context: Context): Interpreter? {
            return try {
                context.assets.openFd(OPTIONAL_TFLITE_ASSET).use { afd ->
                    FileInputStream(afd.fileDescriptor).use { fis ->
                        val mapped = fis.channel.map(
                            FileChannel.MapMode.READ_ONLY,
                            afd.startOffset,
                            afd.declaredLength
                        )
                        val options = Interpreter.Options().apply {
                            setNumThreads(4)
                        }
                        Interpreter(mapped, options)
                    }
                }
            } catch (_: Throwable) {
                // Standard behavior when external .tflite hasn't been exported yet — use bundled TemporalNet weights
                null
            }
        }

        fun loadFromStream(
            inputStream: InputStream,
            interpreter: Interpreter? = null
        ): UzslTemporalNetEngine {
            val bytes = DataInputStream(inputStream).use { it.readBytes() }
            require(bytes.size >= HEADER_BYTES) { "Truncated neural weight pack (${bytes.size} bytes)" }
            val buf = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN)

            val m0 = buf.get().toInt().toChar()
            val m1 = buf.get().toInt().toChar()
            val m2 = buf.get().toInt().toChar()
            val m3 = buf.get().toInt().toChar()
            val magic = "$m0$m1$m2$m3"
            require(magic == "UZSL") { "Invalid neural weight pack magic: $magic" }

            val version = buf.int
            require(version == 2) { "Unsupported weight pack version: $version" }

            val seqLen = buf.int
            val featDim = buf.int
            val hiddenDim = buf.int
            val numClasses = buf.int

            require(seqLen in 2..128 && seqLen % 2 == 0) { "Out-of-range seqLen: $seqLen" }
            require(featDim in 1..512) { "Out-of-range featDim: $featDim" }
            require(hiddenDim in 1..256) { "Out-of-range hiddenDim: $hiddenDim" }
            require(numClasses in 2..8192) { "Out-of-range numClasses: $numClasses" }

            val expectedFloats = (hiddenDim.toLong() * featDim) +
                hiddenDim +
                (hiddenDim.toLong() * 3) +
                (hiddenDim.toLong() * hiddenDim) +
                hiddenDim +
                (hiddenDim.toLong() * hiddenDim * 4) +
                (hiddenDim.toLong() * 2) +
                hiddenDim +
                (numClasses.toLong() * hiddenDim) +
                numClasses
            val expectedBytes = expectedFloats * 4L
            require(buf.remaining().toLong() >= expectedBytes) {
                "Corrupted weight pack: expected $expectedBytes payload bytes, found ${buf.remaining()}"
            }

            fun readFloats(n: Int): FloatArray {
                val arr = FloatArray(n)
                for (i in 0 until n) {
                    val v = buf.float
                    arr[i] = if (v.isFinite()) v else 0f
                }
                return arr
            }

            val wStem = readFloats(hiddenDim * featDim)
            val bStem = readFloats(hiddenDim)
            val wDw = readFloats(hiddenDim * 3)
            val wPw = readFloats(hiddenDim * hiddenDim)
            val bPw = readFloats(hiddenDim)
            val wGruZ = readFloats(hiddenDim * hiddenDim)
            val uGruZ = readFloats(hiddenDim * hiddenDim)
            val bGruZ = readFloats(hiddenDim)
            val wGruH = readFloats(hiddenDim * hiddenDim)
            val uGruH = readFloats(hiddenDim * hiddenDim)
            val bGruH = readFloats(hiddenDim)
            val wAtt = readFloats(hiddenDim)
            val wCls = readFloats(numClasses * hiddenDim)
            val bCls = readFloats(numClasses)

            Log.i(TAG, "Loaded TemporalNet v$version: seq=$seqLen, feat=$featDim, hidden=$hiddenDim, classes=$numClasses")

            return UzslTemporalNetEngine(
                sequenceLength = seqLen,
                featureDim = featDim,
                hiddenDim = hiddenDim,
                numClasses = numClasses,
                wStem = wStem,
                bStem = bStem,
                wDw = wDw,
                wPw = wPw,
                bPw = bPw,
                wGruZ = wGruZ,
                uGruZ = uGruZ,
                bGruZ = bGruZ,
                wGruH = wGruH,
                uGruH = uGruH,
                bGruH = bGruH,
                wAtt = wAtt,
                wCls = wCls,
                bCls = bCls,
                tfliteInterpreter = interpreter
            )
        }
    }
}
