package com.example.data

import android.content.Context
import com.example.ml.GestureCategory
import com.example.ml.UzslGesture
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.withContext
import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.util.Locale
import kotlin.math.sqrt

class GestureDatasetRepository(
    private val context: Context,
    private val dao: GestureSampleDao
) {
    val allSamples: Flow<List<GestureSampleEntity>> = dao.observeAllSamples()
    val sampleCount: Flow<Int> = dao.observeSampleCount()

    suspend fun getAllSamplesOnce(): List<GestureSampleEntity> = dao.getAllSamplesOnce()

    suspend fun saveRecordedSample(
        gesture: UzslGesture,
        sequence: Array<FloatArray>,
        embedding: FloatArray
    ): Long = withContext(Dispatchers.IO) {
        require(gesture.classId > 0) { "Invalid gesture classId" }
        val seqJson = encodeSequenceJson(sequence)
        val embCsv = embedding.joinToString(",") { value ->
            val safe = if (value.isFinite()) value else 0f
            String.format(Locale.US, "%.6f", safe)
        }
        dao.insertSample(
            GestureSampleEntity(
                classId = gesture.classId,
                uzbekText = PhraseNoteRepository.sanitizeText(gesture.uzbekText, MAX_LABEL_LENGTH),
                russianHint = PhraseNoteRepository.sanitizeText(gesture.russianHint, MAX_HINT_LENGTH),
                categoryCode = gesture.category.code,
                sequenceJson = seqJson,
                embeddingCsv = embCsv,
                createdAtMillis = System.currentTimeMillis()
            )
        )
    }

    suspend fun deleteSample(id: Long) {
        dao.deleteSampleById(id)
    }

    /**
     * Exports all recorded sequences into strictly app-private internal storage (`filesDir/exports`)
     * with canonical path confinement, atomic write, and owner-only file permissions (0600).
     */
    suspend fun exportDatasetJson(fileName: String = DEFAULT_EXPORT_FILENAME): File = withContext(Dispatchers.IO) {
        val safeName = sanitizeExportFileName(fileName)
        val samples = dao.getAllSamplesOnce()
        val root = JSONObject()
        root.put("schema_version", 2)
        root.put("exported_at_ms", System.currentTimeMillis())
        root.put("sample_count", samples.size)

        val arr = JSONArray()
        for (item in samples) {
            val framesArray = try {
                JSONArray(item.sequenceJson)
            } catch (_: Throwable) {
                continue
            }
            val obj = JSONObject()
            obj.put("class_id", item.classId)
            obj.put("uzbek_text", item.uzbekText)
            obj.put("russian_hint", item.russianHint)
            obj.put("category", item.categoryCode)
            obj.put("frames", framesArray)
            arr.put(obj)
        }
        root.put("samples", arr)

        val exportDir = File(context.filesDir, EXPORT_SUBDIR).apply { mkdirs() }
        val canonicalBase = exportDir.canonicalFile
        val outFile = File(canonicalBase, safeName).canonicalFile
        val basePrefix = canonicalBase.path.trimEnd(File.separatorChar) + File.separator
        require(outFile.path.startsWith(basePrefix)) { "Export path escapes app-private directory" }

        val tempFile = File(canonicalBase, "$safeName.tmp").canonicalFile
        require(tempFile.path.startsWith(basePrefix)) { "Temp export path escapes app-private directory" }

        tempFile.writeText(root.toString(), Charsets.UTF_8)
        applyOwnerOnlyPermissions(tempFile)
        if (!tempFile.renameTo(outFile)) {
            outFile.writeText(root.toString(), Charsets.UTF_8)
            tempFile.delete()
        }
        applyOwnerOnlyPermissions(outFile)
        outFile
    }

    private fun applyOwnerOnlyPermissions(file: File) {
        file.setReadable(false, false)
        file.setReadable(true, true)
        file.setWritable(false, false)
        file.setWritable(true, true)
        file.setExecutable(false, false)
    }

    companion object {
        const val EXPORT_SUBDIR = "exports"
        const val DEFAULT_EXPORT_FILENAME = "uzsl_recorded_dataset.json"
        private const val MAX_LABEL_LENGTH = 80
        private const val MAX_HINT_LENGTH = 120

        internal fun sanitizeExportFileName(rawName: String): String {
            val baseOnly = rawName.substringAfterLast('/').substringAfterLast('\\')
            val cleaned = baseOnly.replace(Regex("[^A-Za-z0-9._-]"), "_")
            if (cleaned.isBlank() || cleaned.startsWith(".") || cleaned.contains("..")) {
                return DEFAULT_EXPORT_FILENAME
            }
            return if (cleaned.endsWith(".json", ignoreCase = true)) cleaned else "$cleaned.json"
        }

        fun encodeSequenceJson(sequence: Array<FloatArray>): String {
            val sb = StringBuilder(sequence.size * 900)
            sb.append('[')
            for (t in sequence.indices) {
                if (t > 0) sb.append(',')
                sb.append('[')
                val row = sequence[t]
                for (d in row.indices) {
                    if (d > 0) sb.append(',')
                    val safe = if (row[d].isFinite()) row[d] else 0f
                    sb.append(String.format(Locale.US, "%.4f", safe))
                }
                sb.append(']')
            }
            sb.append(']')
            return sb.toString()
        }

        fun parseEmbedding(csv: String): FloatArray? {
            if (csv.isBlank()) return null
            val parts = csv.split(',')
            val arr = FloatArray(parts.size)
            for (i in parts.indices) {
                val parsed = parts[i].toFloatOrNull() ?: return null
                if (!parsed.isFinite()) return null
                arr[i] = parsed
            }
            return arr
        }

        /**
         * Computes L2-normalized centroid embedding across multiple samples for the same class.
         */
        fun computeClassCentroids(samples: List<GestureSampleEntity>): Map<Int, Pair<UzslGesture, FloatArray>> {
            val grouped = samples.groupBy { it.classId }
            val result = LinkedHashMap<Int, Pair<UzslGesture, FloatArray>>()
            for ((classId, items) in grouped) {
                val parsed = items.mapNotNull { parseEmbedding(it.embeddingCsv) }
                if (parsed.isEmpty()) continue
                val dim = parsed.first().size
                val centroid = FloatArray(dim)
                for (vec in parsed) {
                    if (vec.size == dim) {
                        for (i in 0 until dim) centroid[i] += vec[i]
                    }
                }
                var sq = 0f
                for (i in 0 until dim) sq += centroid[i] * centroid[i]
                val inv = 1f / (sqrt(sq) + 1e-8f)
                for (i in 0 until dim) centroid[i] *= inv

                val latest = items.first()
                val gesture = UzslGesture(
                    classId = classId,
                    id = "custom_$classId",
                    uzbekText = latest.uzbekText,
                    russianHint = latest.russianHint,
                    category = GestureCategory.fromCode(latest.categoryCode),
                    instruction = "Записано пользователем (${items.size} семпл.)",
                    isDynamic = true,
                    isCustomUserTrained = true
                )
                result[classId] = gesture to centroid
            }
            return result
        }
    }
}
