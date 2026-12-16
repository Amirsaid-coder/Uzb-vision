package com.example.ml

import kotlin.math.min

/**
 * Post-processing pipeline for 1024+ class sequence predictions:
 *  1. Exponential Moving Average (EMA) probability smoothing across frames
 *  2. Sliding-window majority voting for temporal stability
 *  3. Blank / Idle / Conversational-gesticulation filter (class 0 + hand-presence + margin gate)
 *  4. Cooldown duplicate suppression
 */
class SequencePostProcessor(
    private val maxVoteWindow: Int = 16
) {
    private val emaMap = LinkedHashMap<Int, Float>(32)
    private var emaBlank = 1f
    private val voteRing = IntArray(maxVoteWindow)
    private var voteHead = 0
    private var voteCount = 0

    private var lastCommittedClassId: Int = -1
    private var lastCommittedTimeMs: Long = 0L
    private var consecutiveBlankFrames: Int = 0

    fun process(
        inference: NeuralInferenceResult,
        activeHandRatio: Float,
        config: CalibrationConfig,
        lexicon: UzslLexicon,
        nowMs: Long = System.currentTimeMillis()
    ): PostProcessResult {
        val alpha = config.emaAlpha.coerceIn(0.10f, 0.85f)
        val oneMinusAlpha = 1f - alpha

        // 1. Update EMA for _BLANK_ and top-K active candidates
        emaBlank = alpha * inference.blankProbability + oneMinusAlpha * emaBlank

        // Decay existing candidates
        val iter = emaMap.entries.iterator()
        while (iter.hasNext()) {
            val e = iter.next()
            val decayed = e.value * oneMinusAlpha
            if (decayed < 0.01f) {
                iter.remove()
            } else {
                e.setValue(decayed)
            }
        }
        // Blend current frame's top-5 probabilities
        for (pred in inference.top5) {
            val prev = emaMap[pred.classId] ?: 0f
            emaMap[pred.classId] = prev + alpha * pred.probability
        }

        // Fast-path when completely idle (no active candidates in EMA map)
        if (emaMap.isEmpty()) {
            consecutiveBlankFrames++
            pushVote(UzslLexicon.BLANK_CLASS_ID)
            if (consecutiveBlankFrames >= 4) {
                lastCommittedClassId = -1
            }
            return if (emaBlank > 0.995f && inference.inferenceTimeMs == 0f) {
                IDLE_BLANK_RESULT
            } else {
                PostProcessResult(
                    candidate = null,
                    confidence = 0f,
                    top3 = emptyList(),
                    blankProbability = emaBlank,
                    holdProgress = 0f,
                    isBlankFiltered = true,
                    newlyCommitted = null,
                    inferenceTimeMs = inference.inferenceTimeMs
                )
            }
        }

        // Find smoothed top-1 and top-2
        var bestId = -1
        var bestProb = 0f
        var secondProb = 0f
        for ((cid, prob) in emaMap) {
            if (prob > bestProb) {
                secondProb = bestProb
                bestProb = prob
                bestId = cid
            } else if (prob > secondProb) {
                secondProb = prob
            }
        }

        val smoothedTop3 = emaMap.entries
            .sortedByDescending { it.value }
            .take(3)
            .map { (cid, p) ->
                RankedPrediction(
                    classId = cid,
                    gesture = lexicon.getByClassId(cid),
                    probability = p
                )
            }

        // 2. Blank / Idle / Conversational-noise gate
        val margin = bestProb - secondProb
        val isBlankState = activeHandRatio < 0.35f ||
            emaBlank >= config.blankFilterThreshold ||
            bestId <= 0 ||
            bestProb < config.confidenceThreshold ||
            (bestProb < 0.82f && margin < 0.08f)

        if (isBlankState) {
            consecutiveBlankFrames++
            pushVote(UzslLexicon.BLANK_CLASS_ID)
            if (consecutiveBlankFrames >= 4) {
                lastCommittedClassId = -1
            }
            return PostProcessResult(
                candidate = null,
                confidence = bestProb,
                top3 = smoothedTop3,
                blankProbability = emaBlank,
                holdProgress = 0f,
                isBlankFiltered = true,
                newlyCommitted = null,
                inferenceTimeMs = inference.inferenceTimeMs
            )
        }

        consecutiveBlankFrames = 0
        pushVote(bestId)

        // 3. Fault-tolerant consensus voting across a slightly wider sliding window (tolerates 1-2 jittery frames)
        val requiredVotes = config.holdFramesRequired.coerceIn(3, maxVoteWindow)
        val voteWindow = min(maxVoteWindow, requiredVotes + 2)
        val matchingVotes = countVotes(bestId, voteWindow)
        val progress = (matchingVotes.toFloat() / requiredVotes.toFloat()).coerceIn(0f, 1f)
        val candidateGesture = lexicon.getByClassId(bestId)

        val cooldownElapsed = (nowMs - lastCommittedTimeMs) >= config.cooldownMs
        val canCommit = (bestId != lastCommittedClassId) || cooldownElapsed

        val committed = if (matchingVotes >= requiredVotes && canCommit && candidateGesture != null) {
            lastCommittedClassId = bestId
            lastCommittedTimeMs = nowMs
            voteRing.fill(UzslLexicon.BLANK_CLASS_ID)
            voteCount = 0
            candidateGesture
        } else {
            null
        }

        return PostProcessResult(
            candidate = candidateGesture,
            confidence = bestProb,
            top3 = smoothedTop3,
            blankProbability = emaBlank,
            holdProgress = if (canCommit) progress else 0f,
            isBlankFiltered = false,
            newlyCommitted = committed,
            inferenceTimeMs = inference.inferenceTimeMs
        )
    }

    private fun pushVote(classId: Int) {
        voteRing[voteHead] = classId
        voteHead = (voteHead + 1) % maxVoteWindow
        if (voteCount < maxVoteWindow) voteCount++
    }

    private fun countVotes(targetClassId: Int, window: Int): Int {
        val n = min(voteCount, window)
        var hits = 0
        val start = (voteHead - n + maxVoteWindow) % maxVoteWindow
        for (i in 0 until n) {
            if (voteRing[(start + i) % maxVoteWindow] == targetClassId) hits++
        }
        return hits
    }

    fun reset() {
        emaMap.clear()
        emaBlank = 1f
        voteRing.fill(UzslLexicon.BLANK_CLASS_ID)
        voteHead = 0
        voteCount = 0
        lastCommittedClassId = -1
        lastCommittedTimeMs = 0L
        consecutiveBlankFrames = 0
    }

    companion object {
        private val IDLE_BLANK_RESULT = PostProcessResult(
            candidate = null,
            confidence = 0f,
            top3 = emptyList(),
            blankProbability = 1f,
            holdProgress = 0f,
            isBlankFiltered = true,
            newlyCommitted = null,
            inferenceTimeMs = 0f
        )
    }
}

/**
 * Assembles recognized UzSL gesture tokens (phrases, words, and fingerspelled dactyl letters)
 * into clean, grammatically coherent Uzbek sentences.
 */
object UzslPhraseAssembler {

    fun assembleUzbekPhrase(tokens: List<UzslGesture>): String {
        return UzslSmartContextEngine.polishUzbekPhrase(tokens)
    }

    fun assembleRussianSummary(tokens: List<UzslGesture>): String {
        return UzslSmartContextEngine.polishRussianSummary(tokens)
    }
}

/**
 * End-to-end offline UzSL Neural Recognition Pipeline uniting:
 * HolisticFeatureEncoder -> TemporalSequenceWindow (30-60 frames) -> UzslTemporalNetEngine (1024+ classes)
 * -> SequencePostProcessor (EMA + Voting + Blank Filter).
 */
class UzslRecognitionPipeline(
    val lexicon: UzslLexicon,
    val engine: UzslSequenceEngine
) {
    val sequenceWindow = TemporalSequenceWindow(
        targetSeqLen = engine.sequenceLength,
        maxCapacity = 60,
        featureDim = engine.featureDim
    )
    private val postProcessor = SequencePostProcessor()
    private val bioDecoder = UzslBiomechanicalDecoder()
    private val phonoMatcher = UzslPhonologicalMatcher()
    private val featureScratch = FloatArray(HolisticFeatureEncoder.FEATURE_DIM)
    private val seenIdsScratch = HashSet<Int>(16)
    private val neuralProbScratch = HashMap<Int, Float>(16)

    private val blankInferenceResult = NeuralInferenceResult(
        top5 = emptyList(),
        blankProbability = 1f,
        inferenceTimeMs = 0f,
        backendName = engine.backendName
    )

    fun processHolisticFrame(
        frame: HolisticFrame,
        config: CalibrationConfig,
        nowMs: Long = System.currentTimeMillis(),
        lastCommitted: UzslGesture? = null
    ): PostProcessResult {
        sequenceWindow.setWindowSize(config.windowSizeFrames)
        HolisticFeatureEncoder.encode(frame, featureScratch)
        sequenceWindow.pushFrame(featureScratch, frame.hasAnyHand)

        val recentRatio = sequenceWindow.recentHandRatio
        val effectiveHandRatio = maxOf(sequenceWindow.activeHandRatio, recentRatio)
        val rawInference = if (!frame.hasAnyHand && effectiveHandRatio < 0.05f) {
            bioDecoder.evaluate(frame, lexicon)
            phonoMatcher.evaluate(frame, lexicon)
            blankInferenceResult
        } else {
            val resampled = sequenceWindow.snapshotResampled()
            val neural = engine.infer(resampled, lexicon)
            val bioPredictions = bioDecoder.evaluate(frame, lexicon)
            val phonoPredictions = if (config.fullVocabularyLiveMode) {
                phonoMatcher.evaluate(frame, lexicon)
            } else {
                emptyList()
            }

            // Priority:
            // (1) External .tflite model or user-recorded custom prototype matching above threshold
            // (2) Full 1,024+ live vocabulary fusion (Stokoe Phonological Matcher + TemporalNet-1024)
            //     for all 986 extended imo-ishora.uz signs with distinctive zone/orient/motion/2-hand cues
            // (3) High-precision Core-38 Biomechanical UzSL decoder for everyday conversational signs
            // (4) High-certainty TemporalNet-1024 fallback
            val strongCustomOrTflite = neural.isCustomOrTfliteMatch &&
                (neural.top1?.probability ?: 0f) >= config.confidenceThreshold

            val topBio = bioPredictions.firstOrNull()
            val topPhono = phonoPredictions.firstOrNull()
            val twoHandsVisible = frame.rightHand != null && frame.leftHand != null
            val hasExplicitTwoHandBio = twoHandsVisible && (topBio?.gesture?.handCount == 2)

            val phonoGesture = topPhono?.gesture
            val isNonCorePhono = phonoGesture != null && !phonoGesture.isCoreGesture
            val neuralMatchesTopPhono = topPhono != null && neural.top5.any { it.classId == topPhono.classId }
            val phonoHasDistinctiveCue = phonoGesture != null && (
                phonoGesture.zoneId != UzslPhonologicalMatcher.ZONE_CHEST ||
                    phonoGesture.orientId != UzslPhonologicalMatcher.ORIENT_UP ||
                    phonoGesture.motionId != UzslPhonologicalMatcher.MOTION_HOLD ||
                    (twoHandsVisible && !hasExplicitTwoHandBio) ||
                    (phonoGesture.secondHandMode == UzslPhonologicalMatcher.SECOND_BASE_FIST &&
                        (topBio?.classId != UzslBiomechanicalDecoder.CLASS_YORDAM ||
                            phonoGesture.handshapeId != UzslPhonologicalMatcher.HS_FIST))
                )

            val isStaticCoreBio = topBio?.gesture?.motionId == UzslPhonologicalMatcher.MOTION_HOLD
            val shouldSuppressCoreDuringMotionWarmup = config.fullVocabularyLiveMode &&
                phonoMatcher.lastIsMotionWarmup &&
                (isStaticCoreBio || phonoMatcher.lastHasNonCoreStaticCue)

            val shouldUseFull1024Fusion = config.fullVocabularyLiveMode &&
                topPhono != null &&
                isNonCorePhono &&
                (
                    (topPhono.probability >= 0.92f && phonoHasDistinctiveCue) ||
                        (topPhono.probability >= 0.84f && neuralMatchesTopPhono && !hasExplicitTwoHandBio) ||
                        (bioPredictions.isEmpty() && topPhono.probability >= 0.80f)
                    )

            when {
                strongCustomOrTflite -> neural
                shouldUseFull1024Fusion -> fusePhonologyAndNeural(phonoPredictions, neural)
                shouldSuppressCoreDuringMotionWarmup -> neural.copy(
                    top5 = emptyList(),
                    blankProbability = 0.85f
                )
                bioPredictions.isNotEmpty() -> {
                    val topBioConf = topBio!!.probability
                    val mergedTop5 = ArrayList<RankedPrediction>(5)
                    seenIdsScratch.clear()
                    for (bp in bioPredictions) {
                        if (mergedTop5.size < 5 && seenIdsScratch.add(bp.classId)) mergedTop5.add(bp)
                    }
                    // Include secondary 1,024-class alternatives from phonological + neural engines
                    for (pp in phonoPredictions) {
                        if (mergedTop5.size < 5 && seenIdsScratch.add(pp.classId)) {
                            mergedTop5.add(pp.copy(probability = pp.probability * 0.45f))
                        }
                    }
                    for (np in neural.top5) {
                        if (mergedTop5.size < 5 && seenIdsScratch.add(np.classId)) {
                            mergedTop5.add(np.copy(probability = np.probability * 0.25f))
                        }
                    }
                    neural.copy(
                        top5 = mergedTop5,
                        blankProbability = (1f - topBioConf).coerceIn(0.02f, 0.30f)
                    )
                }
                config.fullVocabularyLiveMode && topPhono != null && topPhono.probability >= 0.78f -> {
                    fusePhonologyAndNeural(phonoPredictions, neural)
                }
                (neural.top1?.probability ?: 0f) >= 0.85f && neural.blankProbability < 0.15f -> neural
                else -> neural.copy(
                    top5 = emptyList(),
                    blankProbability = maxOf(neural.blankProbability, 0.85f)
                )
            }
        }

        // Apply gentle conversational bigram prior only when active candidates already passed
        val inference = if (lastCommitted != null && rawInference.top5.isNotEmpty() && rawInference.blankProbability < 0.55f) {
            val reranked = rawInference.top5
                .map { pred ->
                    val bonus = UzslSmartContextEngine.contextBonus(lastCommitted, pred.classId)
                    if (bonus > 0f && pred.probability >= 0.40f) {
                        pred.copy(probability = (pred.probability + bonus).coerceAtMost(0.98f))
                    } else {
                        pred
                    }
                }
                .sortedByDescending { it.probability }
            rawInference.copy(top5 = reranked)
        } else {
            rawInference
        }

        return postProcessor.process(
            inference = inference,
            activeHandRatio = effectiveHandRatio,
            config = config,
            lexicon = lexicon,
            nowMs = nowMs
        )
    }

    private fun fusePhonologyAndNeural(
        phonoPredictions: List<RankedPrediction>,
        neural: NeuralInferenceResult
    ): NeuralInferenceResult {
        neuralProbScratch.clear()
        for (np in neural.top5) {
            neuralProbScratch[np.classId] = np.probability
        }

        val fused = ArrayList<RankedPrediction>(5)
        seenIdsScratch.clear()
        for (pp in phonoPredictions) {
            if (!seenIdsScratch.add(pp.classId)) continue
            val nProb = neuralProbScratch[pp.classId] ?: 0f
            // Preserve exact 5/5 phonology priority while letting neural agreement break close ties
            val neuralBoost = if (nProb > 0.05f) (nProb * 0.035f).coerceAtMost(0.03f) else 0f
            val blended = (pp.probability + neuralBoost).coerceIn(0f, 0.98f)
            fused.add(pp.copy(probability = blended))
            if (fused.size >= 5) break
        }
        for (np in neural.top5) {
            if (fused.size >= 5) break
            if (seenIdsScratch.add(np.classId)) {
                fused.add(np.copy(probability = np.probability * 0.48f))
            }
        }
        fused.sortByDescending { it.probability }
        val topConf = fused.firstOrNull()?.probability ?: 0f
        return neural.copy(
            top5 = fused,
            blankProbability = (1f - topConf).coerceIn(0.02f, 0.35f)
        )
    }

    /**
     * Evaluates a pre-recorded or synthetic [32, 166] sequence directly (used for benchmarks & dataset validation).
     */
    fun inferDirectSequence(sequence: Array<FloatArray>): NeuralInferenceResult {
        return engine.infer(sequence, lexicon)
    }

    fun registerRecordedSequence(classId: Int, sequence: Array<FloatArray>): FloatArray {
        val embedding = engine.encodeEmbedding(sequence)
        engine.registerCustomPrototype(classId = classId, embedding = embedding, weightBoost = 0.08f)
        return embedding
    }

    fun reset() {
        sequenceWindow.reset()
        postProcessor.reset()
        bioDecoder.reset()
        phonoMatcher.reset()
    }
}
