package com.example.data

import androidx.compose.runtime.Immutable
import androidx.room.Entity
import androidx.room.PrimaryKey

@Immutable
@Entity(tableName = "phrase_notes")
data class PhraseNoteEntity(
    @PrimaryKey(autoGenerate = true)
    val id: Long = 0L,
    val phraseText: String,
    val note: String = "",
    val tag: String = NoteTags.DIALOG,
    val createdAtMillis: Long = System.currentTimeMillis()
)

object NoteTags {
    const val ALL = "Все"
    const val DIALOG = "Диалог"
    const val IMPORTANT = "Важное"
    const val SHOP = "Магазин"
    const val HELP = "Помощь"
    const val PERSONAL = "Личное"

    val selectableTags: List<String> = listOf(
        DIALOG,
        IMPORTANT,
        SHOP,
        HELP,
        PERSONAL
    )

    val filterTags: List<String> = listOf(ALL) + selectableTags
}
