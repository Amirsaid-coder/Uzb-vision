package com.example.ml

import android.content.Context
import androidx.compose.runtime.Immutable
import org.json.JSONObject
import java.io.InputStream

enum class GestureCategory(val code: String, val titleRu: String) {
    ALL("ALL", "Все"),
    GREETING("GREETING", "Приветствия"),
    DACTYL_NUMBERS("DACTYL_NUMBERS", "Дактиль и цифры"),
    MEDICINE("MEDICINE", "Медицина"),
    TRANSPORT("TRANSPORT", "Транспорт"),
    SHOPPING("SHOPPING", "Покупки"),
    EVERYDAY("EVERYDAY", "Быт"),
    EMERGENCY("EMERGENCY", "Экстренные"),
    QUESTIONS("QUESTIONS", "Вопросы");

    companion object {
        fun fromCode(code: String): GestureCategory {
            return entries.firstOrNull { it.code.equals(code, ignoreCase = true) } ?: EVERYDAY
        }

        val lexiconCategories: List<GestureCategory> = entries.filter { it != ALL }
    }
}

@Immutable
data class UzslGesture(
    val classId: Int,
    val id: String,
    val uzbekText: String,
    val russianHint: String,
    val category: GestureCategory,
    val instruction: String = "",
    val imoSection: String = "",
    val isLiveReady: Boolean = false,
    val isCoreGesture: Boolean = false,
    val isDynamic: Boolean = false,
    val isDactyl: Boolean = false,
    val handCount: Int = 1,
    val handshapeId: Int = -1,
    val secondHandMode: Int = 0,
    val zoneId: Int = 1,
    val orientId: Int = 0,
    val motionId: Int = 0,
    val isCustomUserTrained: Boolean = false
) {
    val hasPhonology: Boolean
        get() = handshapeId in 0..17
}

/**
 * Offline 1,024+ class UzSL lexicon backed by assets/uzsl_lexicon_1024.json
 * with support for runtime user-defined custom classes.
 */
class UzslLexicon(
    initialGestures: List<UzslGesture>
) {
    private val byId = java.util.concurrent.ConcurrentHashMap<Int, UzslGesture>(initialGestures.size + 32).apply {
        initialGestures.forEach { if (it.classId > 0) put(it.classId, it) }
    }

    @Volatile
    private var cachedSortedList: List<UzslGesture> = initialGestures
        .filter { it.classId > 0 }
        .sortedBy { it.classId }

    val size: Int
        get() = byId.size

    fun allGestures(): List<UzslGesture> = cachedSortedList

    fun getByClassId(classId: Int): UzslGesture? = byId[classId]

    fun getBySlug(slug: String): UzslGesture? = byId.values.firstOrNull { it.id == slug }

    fun registerCustomGesture(gesture: UzslGesture) {
        if (gesture.classId <= 0) return
        byId[gesture.classId] = gesture
        cachedSortedList = byId.values.sortedBy { it.classId }
    }

    fun nextCustomClassId(): Int {
        val maxExisting = byId.keys.maxOrNull() ?: 1024
        return maxOf(1025, maxExisting + 1)
    }

    fun filter(
        query: String,
        category: GestureCategory = GestureCategory.ALL,
        liveOnly: Boolean = false,
        coreOnly: Boolean = false
    ): List<UzslGesture> {
        val q = query.trim().lowercase()
        return cachedSortedList
            .filter { g ->
                val catOk = category == GestureCategory.ALL || g.category == category
                val liveOk = !liveOnly || g.isLiveReady || g.isCustomUserTrained
                val coreOk = !coreOnly || g.isCoreGesture || g.isCustomUserTrained
                val textOk = q.isEmpty() ||
                    g.uzbekText.lowercase().contains(q) ||
                    g.russianHint.lowercase().contains(q) ||
                    g.imoSection.lowercase().contains(q) ||
                    g.classId.toString() == q
                catOk && liveOk && coreOk && textOk
            }
    }

    companion object {
        const val ASSET_FILE = "uzsl_lexicon_1024.json"
        const val BLANK_CLASS_ID = 0

        fun loadFromAssets(context: Context): UzslLexicon {
            return context.assets.open(ASSET_FILE).use { loadFromStream(it) }
        }

        fun loadFromStream(inputStream: InputStream): UzslLexicon {
            val raw = inputStream.bufferedReader(Charsets.UTF_8).use { it.readText() }
            val root = JSONObject(raw)
            val classes = root.getJSONArray("classes")
            val list = ArrayList<UzslGesture>(classes.length())
            for (i in 0 until classes.length()) {
                val obj = classes.getJSONObject(i)
                val cat = GestureCategory.fromCode(obj.optString("category", "EVERYDAY"))
                val isDyn = obj.optBoolean("is_dynamic", false)
                val hands = obj.optInt("hand_count", 1)
                val defaultInstruction = if (isDyn) {
                    if (hands == 2) "Динамический жест двумя руками (32–60 кадров)"
                    else "Динамический жест с движением кисти"
                } else {
                    "Статический жест (удерживайте положение кисти)"
                }
                val phonoArr = obj.optJSONArray("phonology")
                val hasPhono = phonoArr != null && phonoArr.length() >= 5
                list.add(
                    UzslGesture(
                        classId = obj.getInt("class_id"),
                        id = obj.getString("id"),
                        uzbekText = obj.getString("uzbek_text"),
                        russianHint = obj.getString("russian_hint"),
                        category = cat,
                        instruction = obj.optString("instruction", defaultInstruction),
                        imoSection = obj.optString("imo_section", ""),
                        isLiveReady = obj.optBoolean("live_ready", false),
                        isCoreGesture = obj.optBoolean("core_gesture", false),
                        isDynamic = isDyn,
                        isDactyl = obj.optBoolean("is_dactyl", false),
                        handCount = hands,
                        handshapeId = if (hasPhono) phonoArr.optInt(0, -1) else -1,
                        secondHandMode = if (hasPhono) phonoArr.optInt(1, 0) else 0,
                        zoneId = if (hasPhono) phonoArr.optInt(2, 1) else 1,
                        orientId = if (hasPhono) phonoArr.optInt(3, 0) else 0,
                        motionId = if (hasPhono) phonoArr.optInt(4, 0) else 0
                    )
                )
            }
            return UzslLexicon(list)
        }
    }
}
