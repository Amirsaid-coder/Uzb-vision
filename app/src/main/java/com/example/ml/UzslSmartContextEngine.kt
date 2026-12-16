package com.example.ml

/**
 * Offline Smart Uzbek Context & Grammar Engine for UzSL (O'zbek imo-ishora tili).
 *
 * Works 100% on-device with zero network/API dependencies:
 *  1. Idiomatic Uzbek multi-sign sentence synthesis & stutter deduplication
 *  2. Matching natural Russian translation summary
 *  3. Lightweight conversational bigram prior for disambiguating close live candidates
 *  4. Context-aware offline next-phrase suggestions for rapid dialog completion
 */
object UzslSmartContextEngine {

    private val questionKeywords = setOf(
        "qayerda", "qayerga", "qayerdan", "qancha", "nechta",
        "nima", "kim", "qachon", "nega", "qanday", "qaysi", "mumkinmi", "bormi"
    )

    private val numberClassIds = setOf(
        UzslBiomechanicalDecoder.CLASS_NOL,
        UzslBiomechanicalDecoder.CLASS_BIR,
        UzslBiomechanicalDecoder.CLASS_IKKI,
        UzslBiomechanicalDecoder.CLASS_UCH,
        UzslBiomechanicalDecoder.CLASS_TORT,
        UzslBiomechanicalDecoder.CLASS_BESH,
        UzslBiomechanicalDecoder.CLASS_OLTI,
        UzslBiomechanicalDecoder.CLASS_YETTI,
        UzslBiomechanicalDecoder.CLASS_SAKKIZ,
        UzslBiomechanicalDecoder.CLASS_TOQQIZ,
        UzslBiomechanicalDecoder.CLASS_ON
    )

    private val greetingClassIds = setOf(
        UzslBiomechanicalDecoder.CLASS_SALOM,
        UzslBiomechanicalDecoder.CLASS_ASSALOMU_ALAYKUM
    )

    private const val CLASS_SHIFOKOR = 166
    private const val CLASS_KASALXONA = 168
    private const val CLASS_DORIXONA = 170
    private const val CLASS_NON = 378
    private const val CLASS_CHOY = 392

    private data class PolishedSentence(
        val uzbek: String,
        val russian: String
    )

    /**
     * Synthesizes natural, grammatically fluent Uzbek from recognized UzSL sign tokens,
     * removing accidental duplicate triggers and expanding common Uzbek conversational idioms.
     */
    fun polishUzbekPhrase(tokens: List<UzslGesture>): String {
        val cleaned = deduplicateStutter(tokens)
        if (cleaned.isEmpty()) return ""

        matchIdiomaticPattern(cleaned)?.let { return it.uzbek }
        return assembleDefaultUzbek(cleaned)
    }

    /**
     * Produces a natural Russian hint matching [polishUzbekPhrase].
     */
    fun polishRussianSummary(tokens: List<UzslGesture>): String {
        val cleaned = deduplicateStutter(tokens)
        if (cleaned.isEmpty()) return ""

        matchIdiomaticPattern(cleaned)?.let { return it.russian }
        return cleaned.joinToString(separator = " • ") { it.russianHint }
    }

    /**
     * Small, safe conversational prior (+0.04..+0.06) to help disambiguate close live candidates
     * without ever hallucinating a gesture from blank/idle frames.
     */
    fun contextBonus(lastCommitted: UzslGesture?, candidateClassId: Int): Float {
        if (lastCommitted == null || candidateClassId <= 0) return 0f
        if (candidateClassId == lastCommitted.classId) return 0f

        val preferredNext = bigramTransitions[lastCommitted.classId] ?: return 0f
        return when {
            preferredNext.firstOrNull() == candidateClassId -> 0.055f
            candidateClassId in preferredNext -> 0.040f
            else -> 0f
        }
    }

    /**
     * Computes up to 4 offline, context-aware next-phrase suggestions from the loaded 1,024-class lexicon.
     */
    fun suggestNextGestures(
        committedWords: List<UzslGesture>,
        lexicon: UzslLexicon,
        limit: Int = 4
    ): List<UzslGesture> {
        val last = committedWords.lastOrNull()
        val candidateIds = when {
            last == null -> listOf(
                UzslBiomechanicalDecoder.CLASS_ASSALOMU_ALAYKUM,
                UzslBiomechanicalDecoder.CLASS_YORDAM,
                UzslBiomechanicalDecoder.CLASS_SUV,
                UzslBiomechanicalDecoder.CLASS_QAYERDA
            )
            last.classId in greetingClassIds -> listOf(
                UzslBiomechanicalDecoder.CLASS_YAXSHI,
                UzslBiomechanicalDecoder.CLASS_YORDAM,
                UzslBiomechanicalDecoder.CLASS_ILTIMOS,
                UzslBiomechanicalDecoder.CLASS_QAYERDA
            )
            last.classId == UzslBiomechanicalDecoder.CLASS_MEN -> listOf(
                UzslBiomechanicalDecoder.CLASS_SUV,
                UzslBiomechanicalDecoder.CLASS_OVQAT,
                UzslBiomechanicalDecoder.CLASS_OGRIQ,
                UzslBiomechanicalDecoder.CLASS_QONGIROQ
            )
            last.classId == UzslBiomechanicalDecoder.CLASS_ILTIMOS -> listOf(
                UzslBiomechanicalDecoder.CLASS_SUV,
                UzslBiomechanicalDecoder.CLASS_TOXTANG,
                UzslBiomechanicalDecoder.CLASS_YORDAM,
                UzslBiomechanicalDecoder.CLASS_KATTA_RAHMAT
            )
            last.classId == UzslBiomechanicalDecoder.CLASS_YORDAM ||
                last.classId == UzslBiomechanicalDecoder.CLASS_OGRIQ -> listOf(
                CLASS_KASALXONA,
                CLASS_SHIFOKOR,
                CLASS_DORIXONA,
                UzslBiomechanicalDecoder.CLASS_SUV
            )
            last.classId == UzslBiomechanicalDecoder.CLASS_TUSHUNMADIM ||
                last.classId == UzslBiomechanicalDecoder.CLASS_KECHIRASIZ -> listOf(
                UzslBiomechanicalDecoder.CLASS_ILTIMOS,
                UzslBiomechanicalDecoder.CLASS_TUSHUNDIM,
                UzslBiomechanicalDecoder.CLASS_RAHMAT,
                UzslBiomechanicalDecoder.CLASS_YORDAM
            )
            last.classId in numberClassIds -> listOf(
                UzslBiomechanicalDecoder.CLASS_SUV,
                UzslBiomechanicalDecoder.CLASS_OVQAT,
                CLASS_NON,
                CLASS_CHOY
            )
            last.classId == UzslBiomechanicalDecoder.CLASS_SUV ||
                last.classId == UzslBiomechanicalDecoder.CLASS_OVQAT ||
                last.classId == CLASS_NON ||
                last.classId == CLASS_CHOY -> listOf(
                UzslBiomechanicalDecoder.CLASS_ILTIMOS,
                UzslBiomechanicalDecoder.CLASS_QAYERDA,
                UzslBiomechanicalDecoder.CLASS_RAHMAT,
                UzslBiomechanicalDecoder.CLASS_YAXSHI
            )
            else -> listOf(
                UzslBiomechanicalDecoder.CLASS_ILTIMOS,
                UzslBiomechanicalDecoder.CLASS_RAHMAT,
                UzslBiomechanicalDecoder.CLASS_HA,
                UzslBiomechanicalDecoder.CLASS_YOQ
            )
        }

        val recentIds = committedWords.takeLast(2).map { it.classId }.toSet()
        val result = ArrayList<UzslGesture>(limit)
        val seen = HashSet<Int>(limit * 2)

        for (cid in candidateIds) {
            if (result.size >= limit) break
            if (cid in recentIds && committedWords.isNotEmpty()) continue
            val g = lexicon.getByClassId(cid)
            if (g != null && seen.add(g.classId)) {
                result.add(g)
            }
        }
        // Top up from default polite phrases if any ID was skipped
        val fallbackIds = listOf(
            UzslBiomechanicalDecoder.CLASS_ILTIMOS,
            UzslBiomechanicalDecoder.CLASS_RAHMAT,
            UzslBiomechanicalDecoder.CLASS_YORDAM,
            UzslBiomechanicalDecoder.CLASS_TUSHUNDIM
        )
        for (cid in fallbackIds) {
            if (result.size >= limit) break
            val g = lexicon.getByClassId(cid)
            if (g != null && seen.add(g.classId)) {
                result.add(g)
            }
        }
        return result
    }

    private fun deduplicateStutter(tokens: List<UzslGesture>): List<UzslGesture> {
        if (tokens.size <= 1) return tokens
        val out = ArrayList<UzslGesture>(tokens.size)
        for (t in tokens) {
            val prev = out.lastOrNull()
            val allowRepeat = t.isDactyl || t.classId in numberClassIds
            if (prev != null && prev.classId == t.classId && !allowRepeat) {
                continue
            }
            out.add(t)
        }
        return out
    }

    private fun matchIdiomaticPattern(tokens: List<UzslGesture>): PolishedSentence? {
        val ids = tokens.map { it.classId }

        // Exact 2-sign & 3-sign natural Uzbek conversational idioms
        return when (ids) {
            listOf(UzslBiomechanicalDecoder.CLASS_MEN, UzslBiomechanicalDecoder.CLASS_SUV),
            listOf(UzslBiomechanicalDecoder.CLASS_SUV, UzslBiomechanicalDecoder.CLASS_ILTIMOS),
            listOf(UzslBiomechanicalDecoder.CLASS_ILTIMOS, UzslBiomechanicalDecoder.CLASS_SUV),
            listOf(UzslBiomechanicalDecoder.CLASS_MEN, UzslBiomechanicalDecoder.CLASS_SUV, UzslBiomechanicalDecoder.CLASS_ILTIMOS),
            listOf(UzslBiomechanicalDecoder.CLASS_ILTIMOS, UzslBiomechanicalDecoder.CLASS_MEN, UzslBiomechanicalDecoder.CLASS_SUV) ->
                PolishedSentence(
                    uzbek = "Iltimos, menga suv bering.",
                    russian = "Пожалуйста, дайте мне воды."
                )

            listOf(UzslBiomechanicalDecoder.CLASS_MEN, UzslBiomechanicalDecoder.CLASS_OVQAT),
            listOf(UzslBiomechanicalDecoder.CLASS_OVQAT, UzslBiomechanicalDecoder.CLASS_ILTIMOS),
            listOf(UzslBiomechanicalDecoder.CLASS_ILTIMOS, UzslBiomechanicalDecoder.CLASS_OVQAT),
            listOf(UzslBiomechanicalDecoder.CLASS_MEN, UzslBiomechanicalDecoder.CLASS_OVQAT, UzslBiomechanicalDecoder.CLASS_ILTIMOS) ->
                PolishedSentence(
                    uzbek = "Iltimos, menga ovqat kerak.",
                    russian = "Пожалуйста, мне нужна еда."
                )

            listOf(UzslBiomechanicalDecoder.CLASS_SALOM, UzslBiomechanicalDecoder.CLASS_YORDAM) ->
                PolishedSentence(
                    uzbek = "Salom! Menga yordam kerak.",
                    russian = "Привет! Мне нужна помощь."
                )

            listOf(UzslBiomechanicalDecoder.CLASS_ASSALOMU_ALAYKUM, UzslBiomechanicalDecoder.CLASS_YORDAM) ->
                PolishedSentence(
                    uzbek = "Assalomu alaykum! Menga yordam kerak.",
                    russian = "Здравствуйте! Мне нужна помощь."
                )

            listOf(UzslBiomechanicalDecoder.CLASS_SALOM, UzslBiomechanicalDecoder.CLASS_YAXSHI) ->
                PolishedSentence(
                    uzbek = "Salom! Hammasi yaxshi.",
                    russian = "Привет! Всё хорошо."
                )

            listOf(UzslBiomechanicalDecoder.CLASS_ASSALOMU_ALAYKUM, UzslBiomechanicalDecoder.CLASS_YAXSHI) ->
                PolishedSentence(
                    uzbek = "Assalomu alaykum! Hammasi yaxshi.",
                    russian = "Здравствуйте! Всё хорошо."
                )

            listOf(UzslBiomechanicalDecoder.CLASS_ILTIMOS, UzslBiomechanicalDecoder.CLASS_YORDAM),
            listOf(UzslBiomechanicalDecoder.CLASS_YORDAM, UzslBiomechanicalDecoder.CLASS_ILTIMOS),
            listOf(UzslBiomechanicalDecoder.CLASS_MEN, UzslBiomechanicalDecoder.CLASS_YORDAM) ->
                PolishedSentence(
                    uzbek = "Iltimos, menga yordam bering!",
                    russian = "Пожалуйста, помогите мне!"
                )

            listOf(UzslBiomechanicalDecoder.CLASS_TOXTANG, UzslBiomechanicalDecoder.CLASS_ILTIMOS),
            listOf(UzslBiomechanicalDecoder.CLASS_ILTIMOS, UzslBiomechanicalDecoder.CLASS_TOXTANG) ->
                PolishedSentence(
                    uzbek = "Iltimos, shu yerda to'xtang.",
                    russian = "Пожалуйста, остановитесь здесь."
                )

            listOf(UzslBiomechanicalDecoder.CLASS_KECHIRASIZ, UzslBiomechanicalDecoder.CLASS_TUSHUNMADIM),
            listOf(UzslBiomechanicalDecoder.CLASS_TUSHUNMADIM, UzslBiomechanicalDecoder.CLASS_ILTIMOS) ->
                PolishedSentence(
                    uzbek = "Kechirasiz, tushunmadim. Sekinroq ayting.",
                    russian = "Извините, я не понял. Скажите помедленнее."
                )

            listOf(UzslBiomechanicalDecoder.CLASS_MEN, UzslBiomechanicalDecoder.CLASS_TUSHUNMADIM) ->
                PolishedSentence(
                    uzbek = "Men tushunmadim, iltimos qaytaring.",
                    russian = "Я не понял, пожалуйста повторите."
                )

            listOf(UzslBiomechanicalDecoder.CLASS_MEN, UzslBiomechanicalDecoder.CLASS_TUSHUNDIM),
            listOf(UzslBiomechanicalDecoder.CLASS_HA, UzslBiomechanicalDecoder.CLASS_TUSHUNDIM) ->
                PolishedSentence(
                    uzbek = "Ha, men tushundim.",
                    russian = "Да, я понял."
                )

            listOf(UzslBiomechanicalDecoder.CLASS_MEN, UzslBiomechanicalDecoder.CLASS_OGRIQ),
            listOf(UzslBiomechanicalDecoder.CLASS_OGRIQ, UzslBiomechanicalDecoder.CLASS_YORDAM),
            listOf(UzslBiomechanicalDecoder.CLASS_MEN, UzslBiomechanicalDecoder.CLASS_OGRIQ, UzslBiomechanicalDecoder.CLASS_YORDAM) ->
                PolishedSentence(
                    uzbek = "Menda og'riq bor, shifokor kerak!",
                    russian = "У меня боль, нужен врач!"
                )

            listOf(UzslBiomechanicalDecoder.CLASS_RAHMAT, UzslBiomechanicalDecoder.CLASS_YAXSHI),
            listOf(UzslBiomechanicalDecoder.CLASS_KATTA_RAHMAT, UzslBiomechanicalDecoder.CLASS_YAXSHI) ->
                PolishedSentence(
                    uzbek = "Katta rahmat, hammasi yaxshi!",
                    russian = "Большое спасибо, всё хорошо!"
                )

            listOf(UzslBiomechanicalDecoder.CLASS_MEN, UzslBiomechanicalDecoder.CLASS_QONGIROQ) ->
                PolishedSentence(
                    uzbek = "Men hozir qo'ng'iroq qilaman.",
                    russian = "Я сейчас позвоню."
                )

            else -> matchCompositionalPattern(tokens)
        }
    }

    private fun matchCompositionalPattern(tokens: List<UzslGesture>): PolishedSentence? {
        // Pattern 1: "<Place/Object> + Qayerda?" -> "<Place/Object> qayerda?"
        if (tokens.size == 2 && tokens[1].classId == UzslBiomechanicalDecoder.CLASS_QAYERDA && !tokens[0].isDactyl) {
            val subjectUz = tokens[0].uzbekText.trim().replaceFirstChar { it.uppercaseChar() }
            val subjectRu = tokens[0].russianHint.trim()
            return PolishedSentence(
                uzbek = "$subjectUz qayerda?",
                russian = "Где находится: $subjectRu?"
            )
        }

        // Pattern 2: "Qayerda? + <Place/Object>" -> "<Place/Object> qayerda?"
        if (tokens.size == 2 && tokens[0].classId == UzslBiomechanicalDecoder.CLASS_QAYERDA && !tokens[1].isDactyl) {
            val subjectUz = tokens[1].uzbekText.trim().replaceFirstChar { it.uppercaseChar() }
            val subjectRu = tokens[1].russianHint.trim()
            return PolishedSentence(
                uzbek = "$subjectUz qayerda?",
                russian = "Где находится: $subjectRu?"
            )
        }

        // Pattern 3: "<Number 1..10> + <Item> (+ Iltimos)" -> "<Num> ta <item>, iltimos."
        if (tokens.size in 2..3 &&
            tokens[0].classId in numberClassIds &&
            tokens[0].classId != UzslBiomechanicalDecoder.CLASS_NOL &&
            !tokens[1].isDactyl &&
            tokens[1].classId !in numberClassIds &&
            tokens[1].classId != UzslBiomechanicalDecoder.CLASS_QAYERDA
        ) {
            val polite = tokens.size == 3 && tokens[2].classId == UzslBiomechanicalDecoder.CLASS_ILTIMOS
            if (tokens.size == 2 || polite) {
                val numUz = tokens[0].uzbekText.trim().replaceFirstChar { it.uppercaseChar() }
                val itemUz = tokens[1].uzbekText.trim().lowercase()
                val numRu = tokens[0].russianHint.substringBefore('(').trim()
                val itemRu = tokens[1].russianHint.trim().lowercase()
                return if (polite) {
                    PolishedSentence(
                        uzbek = "$numUz ta $itemUz, iltimos.",
                        russian = "$numRu $itemRu, пожалуйста."
                    )
                } else {
                    PolishedSentence(
                        uzbek = "$numUz ta $itemUz",
                        russian = "$numRu $itemRu"
                    )
                }
            }
        }

        return null
    }

    private fun assembleDefaultUzbek(tokens: List<UzslGesture>): String {
        val sb = StringBuilder()
        var previousWasDactylLetter = false

        for (i in tokens.indices) {
            val token = tokens[i]
            val raw = token.uzbekText.trim()
            if (raw.isEmpty()) continue

            val isSingleDactylLetter = token.isDactyl && raw.length <= 2 && raw.all { it.isLetter() || it == '\'' }
            if (sb.isNotEmpty()) {
                if (isSingleDactylLetter && previousWasDactylLetter) {
                    sb.append(raw.lowercase())
                    previousWasDactylLetter = true
                    continue
                } else {
                    sb.append(' ')
                }
            }

            if (sb.isEmpty()) {
                sb.append(raw.replaceFirstChar { it.uppercaseChar() })
            } else if (isSingleDactylLetter) {
                sb.append(raw.uppercase())
            } else {
                sb.append(raw)
            }
            previousWasDactylLetter = isSingleDactylLetter
        }

        val text = sb.toString().trim()
        if (text.isEmpty()) return ""
        val lastChar = text.last()
        if (lastChar == '?' || lastChar == '!' || lastChar == '.') return text

        val lowerWords = text.lowercase().split(' ')
        val isQuestion = lowerWords.any { w -> questionKeywords.any { kw -> w.startsWith(kw) } }
        return if (isQuestion) "$text?" else text
    }

    private val bigramTransitions: Map<Int, List<Int>> = mapOf(
        UzslBiomechanicalDecoder.CLASS_SALOM to listOf(
            UzslBiomechanicalDecoder.CLASS_YAXSHI,
            UzslBiomechanicalDecoder.CLASS_YORDAM,
            UzslBiomechanicalDecoder.CLASS_ILTIMOS,
            UzslBiomechanicalDecoder.CLASS_QAYERDA
        ),
        UzslBiomechanicalDecoder.CLASS_ASSALOMU_ALAYKUM to listOf(
            UzslBiomechanicalDecoder.CLASS_YAXSHI,
            UzslBiomechanicalDecoder.CLASS_YORDAM,
            UzslBiomechanicalDecoder.CLASS_ILTIMOS,
            UzslBiomechanicalDecoder.CLASS_RAHMAT
        ),
        UzslBiomechanicalDecoder.CLASS_MEN to listOf(
            UzslBiomechanicalDecoder.CLASS_SUV,
            UzslBiomechanicalDecoder.CLASS_OVQAT,
            UzslBiomechanicalDecoder.CLASS_OGRIQ,
            UzslBiomechanicalDecoder.CLASS_TUSHUNMADIM,
            UzslBiomechanicalDecoder.CLASS_YORDAM
        ),
        UzslBiomechanicalDecoder.CLASS_ILTIMOS to listOf(
            UzslBiomechanicalDecoder.CLASS_SUV,
            UzslBiomechanicalDecoder.CLASS_TOXTANG,
            UzslBiomechanicalDecoder.CLASS_YORDAM,
            UzslBiomechanicalDecoder.CLASS_OVQAT
        ),
        UzslBiomechanicalDecoder.CLASS_KECHIRASIZ to listOf(
            UzslBiomechanicalDecoder.CLASS_TUSHUNMADIM,
            UzslBiomechanicalDecoder.CLASS_ILTIMOS,
            UzslBiomechanicalDecoder.CLASS_QAYERDA
        ),
        UzslBiomechanicalDecoder.CLASS_OGRIQ to listOf(
            UzslBiomechanicalDecoder.CLASS_YORDAM,
            CLASS_KASALXONA,
            CLASS_SHIFOKOR,
            UzslBiomechanicalDecoder.CLASS_SUV
        ),
        UzslBiomechanicalDecoder.CLASS_SUV to listOf(
            UzslBiomechanicalDecoder.CLASS_ILTIMOS,
            UzslBiomechanicalDecoder.CLASS_QAYERDA,
            UzslBiomechanicalDecoder.CLASS_RAHMAT
        ),
        UzslBiomechanicalDecoder.CLASS_OVQAT to listOf(
            UzslBiomechanicalDecoder.CLASS_ILTIMOS,
            UzslBiomechanicalDecoder.CLASS_QAYERDA,
            UzslBiomechanicalDecoder.CLASS_RAHMAT
        ),
        UzslBiomechanicalDecoder.CLASS_UY to listOf(
            UzslBiomechanicalDecoder.CLASS_QAYERDA,
            UzslBiomechanicalDecoder.CLASS_KATTA
        )
    )
}
