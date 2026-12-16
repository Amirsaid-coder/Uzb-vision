package com.example

import android.content.Context
import androidx.room.Room
import androidx.test.core.app.ApplicationProvider
import com.example.data.AppDatabase
import com.example.data.GestureDatasetRepository
import com.example.data.NoteTags
import com.example.data.PhraseNoteRepository
import com.example.ml.CalibrationConfig
import com.example.ml.GestureCategory
import com.example.ml.UzslLexicon
import com.example.ml.UzslRecognitionPipeline
import com.example.ml.UzslTemporalNetEngine
import kotlinx.coroutines.flow.first
import kotlinx.coroutines.test.runTest
import org.junit.After
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertTrue
import org.junit.Before
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner
import org.robolectric.annotation.Config

@RunWith(RobolectricTestRunner::class)
@Config(sdk = [36])
class ExampleRobolectricTest {

    private lateinit var context: Context
    private lateinit var db: AppDatabase

    @Before
    fun setUp() {
        context = ApplicationProvider.getApplicationContext()
        db = Room.inMemoryDatabaseBuilder(context, AppDatabase::class.java)
            .allowMainThreadQueries()
            .build()
    }

    @After
    fun tearDown() {
        db.close()
    }

    @Test
    fun `read string from context`() {
        val appName = context.getString(R.string.app_name)
        assertEquals("ImoSign", appName)
    }

    @Test
    fun `loads 1024 UzSL classes and neural weights from Android assets`() {
        val lexicon = UzslLexicon.loadFromAssets(context)
        val engine = UzslTemporalNetEngine.loadFromAssets(context)
        try {
            assertEquals(1024, lexicon.size)
            assertEquals(1025, engine.numClasses)
            // Verify every requested category is populated in the lexicon
            for (cat in GestureCategory.lexiconCategories) {
                val count = lexicon.filter("", cat).size
                assertTrue("Category ${cat.code} must have entries", count >= 40)
            }
            val pipeline = UzslRecognitionPipeline(lexicon, engine)
            val sample = lexicon.getByClassId(1)
            assertNotNull(sample)
            val seq = SyntheticHolisticGenerator.generateCanonical(sample!!)
            repeat(5) { pipeline.inferDirectSequence(seq) }
            val result = pipeline.inferDirectSequence(seq)
            assertEquals(1, result.top1?.classId)
            assertTrue("Android asset inference latency should be < 20ms (got ${result.inferenceTimeMs}ms)", result.inferenceTimeMs < 20f)
        } finally {
            engine.close()
        }
    }

    @Test
    fun `persists phrase notes and recorded gesture samples in Room and exports TFLite JSON`() = runTest {
        val noteRepo = PhraseNoteRepository(db.phraseNoteDao())
        noteRepo.savePhraseNote("Salom, yordam kerak", "Тест", NoteTags.HELP)
        val notes = noteRepo.allNotes.first()
        assertEquals(1, notes.size)
        assertEquals("Salom, yordam kerak", notes.first().phraseText)

        val lexicon = UzslLexicon.loadFromAssets(context)
        val engine = UzslTemporalNetEngine.loadFromAssets(context)
        val datasetRepo = GestureDatasetRepository(context, db.gestureSampleDao())
        try {
            val target = lexicon.getByClassId(10)!!
            val seq = SyntheticHolisticGenerator.generateCanonical(target)
            val emb = engine.encodeEmbedding(seq)
            datasetRepo.saveRecordedSample(target, seq, emb)

            val saved = datasetRepo.getAllSamplesOnce()
            assertEquals(1, saved.size)
            assertEquals(target.classId, saved.first().classId)

            val exportedFile = datasetRepo.exportDatasetJson()
            assertTrue(exportedFile.exists())
            assertTrue(
                "Export must stay inside app-private filesDir/exports",
                exportedFile.canonicalPath.startsWith(
                    java.io.File(context.filesDir, GestureDatasetRepository.EXPORT_SUBDIR).canonicalPath + java.io.File.separator
                )
            )
            val content = exportedFile.readText()
            assertTrue(content.contains("\"class_id\":10"))
            exportedFile.delete()
        } finally {
            engine.close()
        }
    }

    @Test
    fun `enforces input sanitization path confinement and model header validation`() = runTest {
        // 1. PhraseNoteRepository strips control characters, caps lengths, and allowlists tags
        val noteRepo = PhraseNoteRepository(db.phraseNoteDao())
        val oversizedPhrase = "Salom\u0000\u0007 " + "a".repeat(800)
        noteRepo.savePhraseNote(oversizedPhrase, "Note\u0000", "UNTRUSTED_TAG")
        val savedNote = noteRepo.allNotes.first().first()
        assertTrue(savedNote.phraseText.length <= PhraseNoteRepository.MAX_PHRASE_LENGTH)
        assertTrue(!savedNote.phraseText.contains('\u0000'))
        assertEquals(NoteTags.DIALOG, savedNote.tag)

        // 2. Dataset export blocks path traversal filenames and stays confined to filesDir/exports
        val datasetRepo = GestureDatasetRepository(context, db.gestureSampleDao())
        val exported = datasetRepo.exportDatasetJson("../../etc/passwd")
        val expectedBase = java.io.File(context.filesDir, GestureDatasetRepository.EXPORT_SUBDIR).canonicalPath +
            java.io.File.separator
        assertTrue(exported.canonicalPath.startsWith(expectedBase))
        assertEquals("passwd.json", exported.name)
        exported.delete()

        // 3. Binary model loader rejects out-of-range dimensions before allocating memory
        val badHeader = java.nio.ByteBuffer.allocate(24).order(java.nio.ByteOrder.LITTLE_ENDIAN).apply {
            put('U'.code.toByte()); put('Z'.code.toByte()); put('S'.code.toByte()); put('L'.code.toByte())
            putInt(2)          // version
            putInt(32)         // seqLen
            putInt(166)        // featDim
            putInt(64)         // hiddenDim
            putInt(999_999)    // maliciously huge numClasses
        }.array()
        var rejected = false
        try {
            UzslTemporalNetEngine.loadFromStream(java.io.ByteArrayInputStream(badHeader))
        } catch (_: IllegalArgumentException) {
            rejected = true
        }
        assertTrue("Oversized binary model header must be rejected", rejected)
    }

    @Test
    fun `recognizes real MediaPipe 21-point UzSL gestures immediately after idle frames`() {
        val lexicon = UzslLexicon.loadFromAssets(context)
        val engine = UzslTemporalNetEngine.loadFromAssets(context)
        try {
            val pipeline = UzslRecognitionPipeline(lexicon, engine)
            val config = CalibrationConfig(
                confidenceThreshold = 0.62f,
                holdFramesRequired = 5,
                emaAlpha = 0.45f,
                cooldownMs = 400L
            )

            // Simulate 32 empty idle frames first (like phone sitting on table before user raises hand)
            var tMs = 1_000L
            repeat(32) {
                pipeline.processHolisticFrame(com.example.ml.HolisticFrame(timestampMs = tMs), config, tMs)
                tMs += 42L
            }

            fun runPoseAndExpect(expectedClassId: Int, frames: List<com.example.ml.HolisticFrame>) {
                var committedId: Int? = null
                for (f in frames) {
                    val res = pipeline.processHolisticFrame(f, config, tMs)
                    if (res.newlyCommitted != null) {
                        committedId = res.newlyCommitted.classId
                        break
                    }
                    tMs += 42L
                }
                assertEquals("Expected UzSL class #$expectedClassId to be recognized live", expectedClassId, committedId)
                // Brief pause between gestures
                repeat(6) {
                    pipeline.processHolisticFrame(com.example.ml.HolisticFrame(timestampMs = tMs), config, tMs)
                    tMs += 100L
                }
            }

            // 1. "Yaxshi" (#4) — Thumbs Up
            runPoseAndExpect(4, List(16) { makeHandFrame(thumbUp = true) })
            // 2. "Ikki" (#15) — V-sign (Index + Middle extended)
            runPoseAndExpect(15, List(16) { makeHandFrame(indexExt = true, middleExt = true) })
            // 3. "Bir" (#14) — Single upright Index finger
            runPoseAndExpect(14, List(16) { makeHandFrame(indexExt = true) })
            // 4. "To'rt" (#16) — 4 fingers extended, thumb tucked
            runPoseAndExpect(16, List(16) { makeHandFrame(indexExt = true, middleExt = true, ringExt = true, pinkyExt = true) })
            // 5. "Qo'ng'iroq qilaman" (#70) — Phone/Shaka (Thumb + Pinky extended)
            runPoseAndExpect(70, List(16) { makeHandFrame(thumbOut = true, pinkyExt = true) })
            // 6. "Salom" (#1) — Open hand waving side-to-side
            val waveFrames = List(18) { i ->
                val dx = kotlin.math.sin(i * 0.75).toFloat() * 0.14f
                makeHandFrame(
                    thumbOut = true,
                    indexExt = true,
                    middleExt = true,
                    ringExt = true,
                    pinkyExt = true,
                    offsetX = dx
                )
            }
            runPoseAndExpect(1, waveFrames)
        } finally {
            engine.close()
        }
    }

    @Test
    fun `imo-ishora uz lexicon metadata and biomechanical class IDs stay 100 percent aligned`() {
        val lexicon = UzslLexicon.loadFromAssets(context)
        assertEquals(1024, lexicon.size)

        // Verify authentic imo-ishora.uz sections and full 1,024-class live-ready phonology coverage
        val liveGestures = lexicon.filter("", GestureCategory.ALL, liveOnly = true)
        val coreGestures = lexicon.filter("", GestureCategory.ALL, coreOnly = true)
        assertEquals("All 1,024 UzSL gestures must be live-ready on camera", 1024, liveGestures.size)
        assertEquals("Expected 38 core everyday UzSL gestures", 38, coreGestures.size)
        val uniquePhonologies = liveGestures.map {
            listOf(it.handshapeId, it.secondHandMode, it.zoneId, it.orientId, it.motionId)
        }.toSet()
        assertEquals("All 1,024 gestures must have strictly unique 5-tuple Stokoe phonology", 1024, uniquePhonologies.size)
        assertTrue("Every gesture must include a non-empty Russian instruction", liveGestures.all { it.instruction.isNotBlank() })
        assertTrue("Toshkent must exist in lexicon", lexicon.filter("Toshkent").any { it.uzbekText == "Toshkent" })
        assertTrue("Samarqand must exist in lexicon", lexicon.filter("Samarqand").any { it.uzbekText == "Samarqand" })
        assertTrue("Palov must exist in lexicon", lexicon.filter("Palov").any { it.uzbekText == "Palov" })
        assertTrue("Do'ppi must exist in O'zbek urf-odatlari", lexicon.filter("O'zbek urf-odatlari").any { it.uzbekText == "Do'ppi" })

        // Every hardcoded UzslBiomechanicalDecoder constant MUST match its exact uzbekText in uzsl_lexicon_1024.json
        val expectedMappings = mapOf(
            com.example.ml.UzslBiomechanicalDecoder.CLASS_SALOM to "Salom",
            com.example.ml.UzslBiomechanicalDecoder.CLASS_RAHMAT to "Rahmat",
            com.example.ml.UzslBiomechanicalDecoder.CLASS_ILTIMOS to "Iltimos",
            com.example.ml.UzslBiomechanicalDecoder.CLASS_YAXSHI to "Yaxshi",
            com.example.ml.UzslBiomechanicalDecoder.CLASS_YOMON to "Yomon",
            com.example.ml.UzslBiomechanicalDecoder.CLASS_HA to "Ha",
            com.example.ml.UzslBiomechanicalDecoder.CLASS_YOQ to "Yo'q",
            com.example.ml.UzslBiomechanicalDecoder.CLASS_TUSHUNDIM to "Tushundim",
            com.example.ml.UzslBiomechanicalDecoder.CLASS_TOXTANG to "To'xtang",
            com.example.ml.UzslBiomechanicalDecoder.CLASS_YORDAM to "Yordam kerak",
            com.example.ml.UzslBiomechanicalDecoder.CLASS_SUV to "Suv",
            com.example.ml.UzslBiomechanicalDecoder.CLASS_KECHIRASIZ to "Kechirasiz",
            com.example.ml.UzslBiomechanicalDecoder.CLASS_MEN to "Men",
            com.example.ml.UzslBiomechanicalDecoder.CLASS_BIR to "Bir",
            com.example.ml.UzslBiomechanicalDecoder.CLASS_IKKI to "Ikki",
            com.example.ml.UzslBiomechanicalDecoder.CLASS_TORT to "To'rt",
            com.example.ml.UzslBiomechanicalDecoder.CLASS_ASSALOMU_ALAYKUM to "Assalomu alaykum",
            com.example.ml.UzslBiomechanicalDecoder.CLASS_KATTA_RAHMAT to "Katta rahmat",
            com.example.ml.UzslBiomechanicalDecoder.CLASS_TUSHUNMADIM to "Tushunmadim",
            com.example.ml.UzslBiomechanicalDecoder.CLASS_AJOYIB to "Ajoyib",
            com.example.ml.UzslBiomechanicalDecoder.CLASS_QONGIROQ to "Qo'ng'iroq qilaman",
            com.example.ml.UzslBiomechanicalDecoder.CLASS_DACTYL_A to "A",
            com.example.ml.UzslBiomechanicalDecoder.CLASS_DACTYL_I to "I",
            com.example.ml.UzslBiomechanicalDecoder.CLASS_DACTYL_L to "L",
            com.example.ml.UzslBiomechanicalDecoder.CLASS_DACTYL_U to "U",
            com.example.ml.UzslBiomechanicalDecoder.CLASS_NOL to "Nol",
            com.example.ml.UzslBiomechanicalDecoder.CLASS_UCH to "Uch",
            com.example.ml.UzslBiomechanicalDecoder.CLASS_BESH to "Besh",
            com.example.ml.UzslBiomechanicalDecoder.CLASS_OLTI to "Olti",
            com.example.ml.UzslBiomechanicalDecoder.CLASS_YETTI to "Yetti",
            com.example.ml.UzslBiomechanicalDecoder.CLASS_SAKKIZ to "Sakkiz",
            com.example.ml.UzslBiomechanicalDecoder.CLASS_TOQQIZ to "To'qqiz",
            com.example.ml.UzslBiomechanicalDecoder.CLASS_ON to "O'n",
            com.example.ml.UzslBiomechanicalDecoder.CLASS_OGRIQ to "Og'riq",
            com.example.ml.UzslBiomechanicalDecoder.CLASS_KATTA to "Katta",
            com.example.ml.UzslBiomechanicalDecoder.CLASS_UY to "Uy",
            com.example.ml.UzslBiomechanicalDecoder.CLASS_OVQAT to "Ovqat",
            com.example.ml.UzslBiomechanicalDecoder.CLASS_QAYERDA to "Qayerda?"
        )
        for ((classId, expectedUzbek) in expectedMappings) {
            val g = lexicon.getByClassId(classId)
            assertNotNull("Missing classId #$classId in lexicon", g)
            assertEquals("ClassId #$classId text mismatch", expectedUzbek, g!!.uzbekText)
            assertTrue("ClassId #$classId ($expectedUzbek) should have imoSection", g.imoSection.isNotBlank())
            assertTrue("ClassId #$classId ($expectedUzbek) should be liveReady", g.isLiveReady)
        }
    }

    @Test
    fun `live recognition passes portrait aspect ratio dropped frames jitter dynamic suppression and two-hand stress tests`() {
        val lexicon = UzslLexicon.loadFromAssets(context)
        val engine = UzslTemporalNetEngine.loadFromAssets(context)
        try {
            val pipeline = UzslRecognitionPipeline(lexicon, engine)
            val config = CalibrationConfig() // Tests actual production defaults!
            val rng = kotlin.random.Random(2026)
            var tMs = 10_000L

            fun pauseBetweenGestures() {
                repeat(8) {
                    pipeline.processHolisticFrame(
                        com.example.ml.HolisticFrame(timestampMs = tMs, sourceWidth = 360, sourceHeight = 480),
                        config,
                        tMs
                    )
                    tMs += 60L
                }
            }

            fun expectLiveCommit(label: String, expectedClassId: Int, frames: List<com.example.ml.HolisticFrame>) {
                val committedIds = mutableListOf<Int>()
                for (f in frames) {
                    val res = pipeline.processHolisticFrame(f, config, tMs)
                    if (res.newlyCommitted != null) {
                        committedIds.add(res.newlyCommitted.classId)
                    }
                    tMs += 40L
                }
                assertTrue(
                    "$label: expected first commit #$expectedClassId, got $committedIds",
                    committedIds.firstOrNull() == expectedClassId
                )
                pauseBetweenGestures()
            }

            // 1. Portrait 360x480 with hand jitter + 1 dropped frame mid-hold -> "Yaxshi" (#4)
            val jitteredThumbsUp = List(14) { i ->
                if (i == 5) {
                    com.example.ml.HolisticFrame(timestampMs = tMs, sourceWidth = 360, sourceHeight = 480)
                } else {
                    makeHandFrame(
                        thumbUp = true,
                        offsetX = (rng.nextFloat() - 0.5f) * 0.010f,
                        offsetY = (rng.nextFloat() - 0.5f) * 0.010f,
                        srcW = 360,
                        srcH = 480
                    )
                }
            }
            expectLiveCommit("Portrait Yaxshi with dropped frame", 4, jitteredThumbsUp)

            // 2. European/UzSL 3 fingers (Thumb clearly out + Index + Middle) -> "Uch" (#117), NOT "Ikki"
            expectLiveCommit(
                "Thumb+Index+Middle Uch",
                117,
                List(14) { makeHandFrame(thumbOut = true, indexExt = true, middleExt = true, srcW = 360, srcH = 480) }
            )

            // 3. Standard 3 fingers (Index + Middle + Ring) -> "Uch" (#117)
            expectLiveCommit(
                "Index+Middle+Ring Uch",
                117,
                List(14) { makeHandFrame(indexExt = true, middleExt = true, ringExt = true, srcW = 360, srcH = 480) }
            )

            // 4. Dactyl "U" (#106) — Index + Middle pressed tightly together
            expectLiveCommit(
                "Dactyl U pressed fingers",
                106,
                List(14) { makeHandFrame(indexExt = true, middleExt = true, tightIndexMiddle = true, srcW = 360, srcH = 480) }
            )

            // 5. "Ajoyib" (#59) — Thumb + Index + Pinky
            expectLiveCommit(
                "Ajoyib ILY sign",
                59,
                List(14) { makeHandFrame(thumbOut = true, indexExt = true, pinkyExt = true, srcW = 360, srcH = 480) }
            )

            // 6. "I" (#94) — Pinky alone
            expectLiveCommit(
                "Dactyl I pinky",
                94,
                List(14) { makeHandFrame(pinkyExt = true, srcW = 360, srcH = 480) }
            )

            // 7. "L" (#97) — Thumb + Index wide L-angle
            expectLiveCommit(
                "Dactyl L",
                97,
                List(14) { makeHandFrame(thumbOut = true, indexExt = true, srcW = 360, srcH = 480) }
            )

            // 8. "Salom" (#1) wave MUST NOT prematurely fire To'xtang (#9) or Besh (#118)
            val portraitWave = List(22) { i ->
                val dx = kotlin.math.sin(i * 0.72).toFloat() * 0.14f
                makeHandFrame(
                    thumbOut = true,
                    indexExt = true,
                    middleExt = true,
                    ringExt = true,
                    pinkyExt = true,
                    offsetX = dx,
                    srcW = 360,
                    srcH = 480
                )
            }
            expectLiveCommit("Portrait Salom wave without static misfire", 1, portraitWave)

            // 9. "Yo'q" (#7) index wag MUST NOT prematurely fire Bir (#14)
            val indexWag = List(22) { i ->
                val dx = kotlin.math.sin(i * 0.78).toFloat() * 0.12f
                makeHandFrame(indexExt = true, offsetX = dx, srcW = 360, srcH = 480)
            }
            expectLiveCommit("Portrait Yo'q wag without Bir misfire", 7, indexWag)

            // 10. Two-hand "Iltimos" (#3) — both open palms pressed closely together
            val twoHandIltimos = List(14) {
                val r = makeHandFrame(thumbOut = true, indexExt = true, middleExt = true, ringExt = true, pinkyExt = true, offsetX = 0.03f, srcW = 360, srcH = 480).rightHand!!
                val l = makeHandFrame(thumbOut = true, indexExt = true, middleExt = true, ringExt = true, pinkyExt = true, offsetX = -0.03f, srcW = 360, srcH = 480).rightHand!!
                com.example.ml.HolisticFrame(rightHand = r, leftHand = l, sourceWidth = 360, sourceHeight = 480)
            }
            expectLiveCommit("Two-hand Iltimos", 3, twoHandIltimos)

            // 11. Two-hand "Yordam kerak" (#10) — fist + open palm close together
            val twoHandYordam = List(14) {
                val r = makeHandFrame(offsetX = 0.04f, srcW = 360, srcH = 480).rightHand!!
                val l = makeHandFrame(thumbOut = true, indexExt = true, middleExt = true, ringExt = true, pinkyExt = true, offsetX = -0.04f, srcW = 360, srcH = 480).rightHand!!
                com.example.ml.HolisticFrame(rightHand = r, leftHand = l, sourceWidth = 360, sourceHeight = 480)
            }
            expectLiveCommit("Two-hand Yordam kerak", 10, twoHandYordam)

            // 12. Hand-switch safety: open hand jumps from right side to left side -> must NOT fire Salom (#1)
            val switchedFrames = List(14) { i ->
                val f = makeHandFrame(
                    thumbOut = true, indexExt = true, middleExt = true, ringExt = true, pinkyExt = true,
                    offsetX = if (i < 5) 0.18f else -0.18f,
                    srcW = 360, srcH = 480
                )
                if (i < 5) f else com.example.ml.HolisticFrame(leftHand = f.rightHand, sourceWidth = 360, sourceHeight = 480)
            }
            var falseSalom = false
            for (f in switchedFrames) {
                val res = pipeline.processHolisticFrame(f, config, tMs)
                if (res.newlyCommitted?.classId == 1) falseSalom = true
                tMs += 40L
            }
            assertTrue("Switching hand side must never trigger false Salom wave", !falseSalom)
            pauseBetweenGestures()

            // 13. "Rahmat" (#2): open palm moving smoothly downward from chin without misfiring To'xtang (#9)
            val rahmatFrames = List(18) { i ->
                val dy = -0.18f + i * 0.018f
                makeHandFrame(
                    thumbOut = true, indexExt = true, middleExt = true, ringExt = true, pinkyExt = true,
                    offsetY = dy,
                    srcW = 360, srcH = 480
                )
            }
            expectLiveCommit("Portrait Rahmat downward bow without static misfire", 2, rahmatFrames)

            // 14. "Ha" (#6): closed fist nodding vertically without misfiring static A (#87)
            val haFrames = List(18) { i ->
                val dy = kotlin.math.sin(i * 0.72).toFloat() * 0.08f
                makeHandFrame(offsetY = dy, srcW = 360, srcH = 480)
            }
            expectLiveCommit("Portrait Ha fist nod without A misfire", 6, haFrames)

            // 15. Static clenched fist -> Dactyl "A" (#87)
            expectLiveCommit(
                "Static clenched fist A",
                87,
                List(14) { makeHandFrame(srcW = 360, srcH = 480) }
            )

            // 16. "Tushunmadim" (#52): Index + Pinky with thumb tucked
            expectLiveCommit(
                "Tushunmadim index+pinky",
                52,
                List(14) { makeHandFrame(indexExt = true, pinkyExt = true, srcW = 360, srcH = 480) }
            )

            // 17. "Olti" (6, #119): 5 fingers on right + 1 index finger on left
            expectLiveCommit(
                "Two-hand Olti (6)",
                119,
                List(14) {
                    val r = makeHandFrame(thumbOut = true, indexExt = true, middleExt = true, ringExt = true, pinkyExt = true, offsetX = 0.14f, srcW = 360, srcH = 480).rightHand!!
                    val l = makeHandFrame(indexExt = true, offsetX = -0.14f, srcW = 360, srcH = 480).rightHand!!
                    com.example.ml.HolisticFrame(rightHand = r, leftHand = l, sourceWidth = 360, sourceHeight = 480)
                }
            )

            // 18. "Yetti" (7, #120): 5 fingers on right + 2 fingers on left
            expectLiveCommit(
                "Two-hand Yetti (7)",
                120,
                List(14) {
                    val r = makeHandFrame(thumbOut = true, indexExt = true, middleExt = true, ringExt = true, pinkyExt = true, offsetX = 0.14f, srcW = 360, srcH = 480).rightHand!!
                    val l = makeHandFrame(indexExt = true, middleExt = true, offsetX = -0.14f, srcW = 360, srcH = 480).rightHand!!
                    com.example.ml.HolisticFrame(rightHand = r, leftHand = l, sourceWidth = 360, sourceHeight = 480)
                }
            )

            // 19. "Sakkiz" (8, #121): 5 fingers on right + 3 fingers on left
            expectLiveCommit(
                "Two-hand Sakkiz (8)",
                121,
                List(14) {
                    val r = makeHandFrame(thumbOut = true, indexExt = true, middleExt = true, ringExt = true, pinkyExt = true, offsetX = 0.14f, srcW = 360, srcH = 480).rightHand!!
                    val l = makeHandFrame(indexExt = true, middleExt = true, ringExt = true, offsetX = -0.14f, srcW = 360, srcH = 480).rightHand!!
                    com.example.ml.HolisticFrame(rightHand = r, leftHand = l, sourceWidth = 360, sourceHeight = 480)
                }
            )

            // 20. "To'qqiz" (9, #122): 5 fingers on right + 4 fingers on left
            expectLiveCommit(
                "Two-hand To'qqiz (9)",
                122,
                List(14) {
                    val r = makeHandFrame(thumbOut = true, indexExt = true, middleExt = true, ringExt = true, pinkyExt = true, offsetX = 0.14f, srcW = 360, srcH = 480).rightHand!!
                    val l = makeHandFrame(indexExt = true, middleExt = true, ringExt = true, pinkyExt = true, offsetX = -0.14f, srcW = 360, srcH = 480).rightHand!!
                    com.example.ml.HolisticFrame(rightHand = r, leftHand = l, sourceWidth = 360, sourceHeight = 480)
                }
            )

            // 21. "O'n" (10, #123): Both hands splayed 5 fingers at medium distance
            expectLiveCommit(
                "Two-hand O'n (10)",
                123,
                List(14) {
                    val r = makeHandFrame(thumbOut = true, indexExt = true, middleExt = true, ringExt = true, pinkyExt = true, offsetX = 0.14f, srcW = 360, srcH = 480).rightHand!!
                    val l = makeHandFrame(thumbOut = true, indexExt = true, middleExt = true, ringExt = true, pinkyExt = true, offsetX = -0.14f, srcW = 360, srcH = 480).rightHand!!
                    com.example.ml.HolisticFrame(rightHand = r, leftHand = l, sourceWidth = 360, sourceHeight = 480)
                }
            )

            // 22. "Og'riq" (Боль, #178): Both index fingers close together
            expectLiveCommit(
                "Two-hand Og'riq",
                178,
                List(14) {
                    val r = makeHandFrame(indexExt = true, offsetX = 0.04f, srcW = 360, srcH = 480).rightHand!!
                    val l = makeHandFrame(indexExt = true, offsetX = -0.04f, srcW = 360, srcH = 480).rightHand!!
                    com.example.ml.HolisticFrame(rightHand = r, leftHand = l, sourceWidth = 360, sourceHeight = 480)
                }
            )
        } finally {
            engine.close()
        }
    }

    @Test
    fun `smart offline Uzbek context engine polishes sentences deduplicates stutters and suggests next signs`() {
        val lexicon = UzslLexicon.loadFromAssets(context)
        val men = lexicon.getByClassId(com.example.ml.UzslBiomechanicalDecoder.CLASS_MEN)!!
        val suv = lexicon.getByClassId(com.example.ml.UzslBiomechanicalDecoder.CLASS_SUV)!!
        val iltimos = lexicon.getByClassId(com.example.ml.UzslBiomechanicalDecoder.CLASS_ILTIMOS)!!
        val salom = lexicon.getByClassId(com.example.ml.UzslBiomechanicalDecoder.CLASS_SALOM)!!
        val yordam = lexicon.getByClassId(com.example.ml.UzslBiomechanicalDecoder.CLASS_YORDAM)!!
        val ikki = lexicon.getByClassId(com.example.ml.UzslBiomechanicalDecoder.CLASS_IKKI)!!
        val uy = lexicon.getByClassId(com.example.ml.UzslBiomechanicalDecoder.CLASS_UY)!!
        val qayerda = lexicon.getByClassId(com.example.ml.UzslBiomechanicalDecoder.CLASS_QAYERDA)!!

        // Idiomatic Uzbek synthesis + stutter deduplication
        assertEquals(
            "Iltimos, menga suv bering.",
            com.example.ml.UzslPhraseAssembler.assembleUzbekPhrase(listOf(men, suv, suv, iltimos))
        )
        assertEquals(
            "Пожалуйста, дайте мне воды.",
            com.example.ml.UzslPhraseAssembler.assembleRussianSummary(listOf(men, suv, iltimos))
        )
        assertEquals(
            "Salom! Menga yordam kerak.",
            com.example.ml.UzslPhraseAssembler.assembleUzbekPhrase(listOf(salom, yordam))
        )
        assertEquals(
            "Ikki ta suv, iltimos.",
            com.example.ml.UzslPhraseAssembler.assembleUzbekPhrase(listOf(ikki, suv, iltimos))
        )
        assertEquals(
            "Uy qayerda?",
            com.example.ml.UzslPhraseAssembler.assembleUzbekPhrase(listOf(uy, qayerda))
        )

        // Contextual next-phrase suggestions adapt to conversation state
        val initialSuggestions = com.example.ml.UzslSmartContextEngine.suggestNextGestures(emptyList(), lexicon)
        assertEquals(4, initialSuggestions.size)
        assertTrue(initialSuggestions.any { it.uzbekText == "Assalomu alaykum" })

        val afterMen = com.example.ml.UzslSmartContextEngine.suggestNextGestures(listOf(men), lexicon)
        assertEquals(4, afterMen.size)
        assertTrue(afterMen.any { it.uzbekText == "Suv" })
        assertTrue(afterMen.any { it.uzbekText == "Og'riq" })

        val afterYordam = com.example.ml.UzslSmartContextEngine.suggestNextGestures(listOf(yordam), lexicon)
        assertTrue(afterYordam.any { it.uzbekText == "Kasalxona" })
    }

    @Test
    fun `live camera pipeline recognizes 1000+ UzSL gestures across all categories from raw 21-point MediaPipe frames`() {
        val lexicon = UzslLexicon.loadFromAssets(context)
        val engine = UzslTemporalNetEngine.loadFromAssets(context)
        try {
            val pipeline = UzslRecognitionPipeline(lexicon, engine)
            val config = CalibrationConfig(fullVocabularyLiveMode = true)
            val nonCoreGestures = lexicon.allGestures().filter { !it.isCoreGesture }
            assertEquals(986, nonCoreGestures.size)

            // Sample 200 diverse non-core gestures spanning classId #40..#1024 across all 8 categories
            val sampled = (0 until 200).map { idx ->
                nonCoreGestures[(idx * 5) % nonCoreGestures.size]
            }
            var tMs = 20_000L
            var exactCommits = 0
            var top3Hits = 0
            val missedSamples = mutableListOf<String>()

            for (gesture in sampled) {
                pipeline.reset()
                val frames = SyntheticHolisticGenerator.generateLiveCameraFrames(
                    gesture = gesture,
                    frameCount = 32,
                    srcW = 480,
                    srcH = 480
                )
                var committedId: Int? = null
                var sawInTop3 = false
                for (f in frames) {
                    val res = pipeline.processHolisticFrame(f, config, tMs)
                    if (res.top3.any { it.classId == gesture.classId }) sawInTop3 = true
                    if (res.newlyCommitted != null && committedId == null) {
                        committedId = res.newlyCommitted.classId
                    }
                    tMs += 40L
                }
                if (committedId == gesture.classId) {
                    exactCommits++
                } else if (missedSamples.size < 10) {
                    missedSamples.add(
                        "#${gesture.classId}(${gesture.uzbekText}, phono=[${gesture.handshapeId},${gesture.secondHandMode},${gesture.zoneId},${gesture.orientId},${gesture.motionId}]) -> got #$committedId"
                    )
                }
                if (sawInTop3) top3Hits++
                tMs += 2_000L
            }

            // Also verify 0 false positives on 30 empty camera frames
            pipeline.reset()
            var emptyFps = 0
            repeat(30) {
                val res = pipeline.processHolisticFrame(
                    com.example.ml.HolisticFrame(timestampMs = tMs, sourceWidth = 480, sourceHeight = 480),
                    config,
                    tMs
                )
                if (res.newlyCommitted != null) emptyFps++
                tMs += 40L
            }

            val commitAcc = 100.0 * exactCommits / sampled.size
            val top3Acc = 100.0 * top3Hits / sampled.size
            println(
                String.format(
                    java.util.Locale.US,
                    "[METRIC][LIVE_1024_CAMERA] Sampled=%d | ExactLiveCommit=%.2f%% (%d/%d) | Top3Live=%.2f%% | EmptyFPs=%d | Missed=%s",
                    sampled.size, commitAcc, exactCommits, sampled.size, top3Acc, emptyFps, missedSamples
                )
            )

            assertEquals("Empty frames must produce 0 false commits", 0, emptyFps)
            assertTrue(
                "Expected >= 99% live camera exact commit accuracy across 1,024-class non-core sample, got $commitAcc% (missed: $missedSamples)",
                commitAcc >= 99.0
            )
            assertTrue(
                "Expected >= 99.5% live camera Top-3 accuracy across 1,024-class sample, got $top3Acc%",
                top3Acc >= 99.5
            )
        } finally {
            engine.close()
        }
    }

    @Test
    fun `adaptive device performance profile tunes Android 11 through Android 16 tiers cleanly`() {
        // Android 11 (API 30) 4GB mid/entry phone -> LOW_END (320x240, no blur, single-pass skeleton)
        val android11Entry = com.example.ui.camera.DevicePerformanceProfile.fromHardwareMetrics(
            sdkInt = 30,
            isLowRam = false,
            totalRamMb = 4096,
            cpuCores = 8,
            mediaPerformanceClass = 0
        )
        assertEquals(com.example.ui.camera.PerformanceTier.LOW_END, android11Entry.tier)
        assertEquals(320, android11Entry.analysisWidth)
        assertTrue(!android11Entry.supportsHardwareBlur)
        assertTrue(!android11Entry.enableSkeletonGlowPass)

        // Android 11 (API 30) 6GB phone -> BALANCED (480x360, blur still disabled on API 30)
        val android11Mid = com.example.ui.camera.DevicePerformanceProfile.fromHardwareMetrics(
            sdkInt = 30,
            isLowRam = false,
            totalRamMb = 6144,
            cpuCores = 8,
            mediaPerformanceClass = 0
        )
        assertEquals(com.example.ui.camera.PerformanceTier.BALANCED, android11Mid.tier)
        assertEquals(480, android11Mid.analysisWidth)
        assertTrue(!android11Mid.supportsHardwareBlur)

        // Android 12 (API 31) 4GB phone -> BALANCED with hardware blur enabled
        val android12Mid = com.example.ui.camera.DevicePerformanceProfile.fromHardwareMetrics(
            sdkInt = 31,
            isLowRam = false,
            totalRamMb = 4096,
            cpuCores = 8,
            mediaPerformanceClass = 31
        )
        assertEquals(com.example.ui.camera.PerformanceTier.BALANCED, android12Mid.tier)
        assertTrue(android12Mid.supportsHardwareBlur)

        // Android 14/15/16 (API 34..36) 8GB 8-core device -> HIGH_END (30 FPS pacing + blur + glow)
        for (api in listOf(33, 34, 35, 36)) {
            val modernFlagship = com.example.ui.camera.DevicePerformanceProfile.fromHardwareMetrics(
                sdkInt = api,
                isLowRam = false,
                totalRamMb = 8192,
                cpuCores = 8,
                mediaPerformanceClass = 33
            )
            assertEquals(com.example.ui.camera.PerformanceTier.HIGH_END, modernFlagship.tier)
            assertEquals(33L, modernFlagship.activeFrameIntervalMs)
            assertTrue(modernFlagship.supportsHardwareBlur)
            assertTrue(modernFlagship.enableSkeletonGlowPass)
        }

        // Android 15 (API 35) low-RAM Go device -> LOW_END (protects budget devices even on newest Android)
        val android15Go = com.example.ui.camera.DevicePerformanceProfile.fromHardwareMetrics(
            sdkInt = 35,
            isLowRam = true,
            totalRamMb = 3072,
            cpuCores = 4,
            mediaPerformanceClass = 0
        )
        assertEquals(com.example.ui.camera.PerformanceTier.LOW_END, android15Go.tier)
        assertEquals(320, android15Go.analysisWidth)
        assertTrue(!android15Go.supportsHardwareBlur)
    }

    private fun makeHandFrame(
        thumbUp: Boolean = false,
        thumbOut: Boolean = false,
        indexExt: Boolean = false,
        middleExt: Boolean = false,
        ringExt: Boolean = false,
        pinkyExt: Boolean = false,
        tightIndexMiddle: Boolean = false,
        offsetX: Float = 0f,
        offsetY: Float = 0f,
        srcW: Int = 480,
        srcH: Int = 360
    ): com.example.ml.HolisticFrame {
        val cx = 0.50f + offsetX
        val cy = 0.65f + offsetY
        val pts = ArrayList<com.example.ml.LandmarkPoint>(21)
        // 0: Wrist
        pts.add(com.example.ml.LandmarkPoint(cx, cy, 0f))

        // 1..4: Thumb
        if (thumbUp) {
            pts.add(com.example.ml.LandmarkPoint(cx - 0.04f, cy - 0.04f, 0f))
            pts.add(com.example.ml.LandmarkPoint(cx - 0.05f, cy - 0.10f, 0f))
            pts.add(com.example.ml.LandmarkPoint(cx - 0.05f, cy - 0.17f, 0f))
            pts.add(com.example.ml.LandmarkPoint(cx - 0.05f, cy - 0.24f, 0f))
        } else if (thumbOut) {
            pts.add(com.example.ml.LandmarkPoint(cx - 0.04f, cy - 0.03f, 0f))
            pts.add(com.example.ml.LandmarkPoint(cx - 0.09f, cy - 0.07f, 0f))
            pts.add(com.example.ml.LandmarkPoint(cx - 0.14f, cy - 0.11f, 0f))
            pts.add(com.example.ml.LandmarkPoint(cx - 0.19f, cy - 0.14f, 0f))
        } else {
            // Thumb tucked across palm
            pts.add(com.example.ml.LandmarkPoint(cx - 0.03f, cy - 0.03f, 0f))
            pts.add(com.example.ml.LandmarkPoint(cx - 0.02f, cy - 0.07f, 0f))
            pts.add(com.example.ml.LandmarkPoint(cx + 0.01f, cy - 0.09f, 0f))
            pts.add(com.example.ml.LandmarkPoint(cx + 0.03f, cy - 0.10f, 0f))
        }

        fun addFinger(baseX: Float, baseY: Float, tipSpreadX: Float, extended: Boolean) {
            // MCP
            pts.add(com.example.ml.LandmarkPoint(baseX, baseY, 0f))
            if (extended) {
                pts.add(com.example.ml.LandmarkPoint(baseX + tipSpreadX * 0.35f, baseY - 0.06f, 0f))
                pts.add(com.example.ml.LandmarkPoint(baseX + tipSpreadX * 0.70f, baseY - 0.11f, 0f))
                pts.add(com.example.ml.LandmarkPoint(baseX + tipSpreadX, baseY - 0.16f, 0f))
            } else {
                // Curled tightly into palm
                pts.add(com.example.ml.LandmarkPoint(baseX, baseY - 0.03f, 0f))
                pts.add(com.example.ml.LandmarkPoint(baseX, baseY + 0.01f, 0f))
                pts.add(com.example.ml.LandmarkPoint(baseX, baseY + 0.03f, 0f))
            }
        }

        val indexSpread = if (tightIndexMiddle) 0.012f else -0.042f
        val middleSpread = if (tightIndexMiddle) -0.010f else 0.005f
        addFinger(cx - 0.045f, cy - 0.12f, indexSpread, indexExt)
        addFinger(cx - 0.010f, cy - 0.13f, middleSpread, middleExt)
        addFinger(cx + 0.025f, cy - 0.12f, 0.020f, ringExt)
        addFinger(cx + 0.055f, cy - 0.10f, 0.045f, pinkyExt)

        return com.example.ml.HolisticFrame(
            rightHand = com.example.ml.HandFrame(landmarks = pts, sourceWidth = srcW, sourceHeight = srcH),
            sourceWidth = srcW,
            sourceHeight = srcH
        )
    }
}
