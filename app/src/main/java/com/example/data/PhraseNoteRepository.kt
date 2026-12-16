package com.example.data

import kotlinx.coroutines.flow.Flow

class PhraseNoteRepository(
    private val dao: PhraseNoteDao
) {
    val allNotes: Flow<List<PhraseNoteEntity>> = dao.observeAllNotes()
    val notesCount: Flow<Int> = dao.observeNotesCount()

    suspend fun savePhraseNote(
        phraseText: String,
        note: String,
        tag: String
    ): Long {
        val cleanedPhrase = sanitizeText(phraseText, MAX_PHRASE_LENGTH)
        require(cleanedPhrase.isNotEmpty()) { "Phrase cannot be empty" }
        val cleanedNote = sanitizeText(note, MAX_NOTE_LENGTH)
        val validatedTag = tag.trim().takeIf { it in NoteTags.selectableTags } ?: NoteTags.DIALOG
        return dao.insertNote(
            PhraseNoteEntity(
                phraseText = cleanedPhrase,
                note = cleanedNote,
                tag = validatedTag,
                createdAtMillis = System.currentTimeMillis()
            )
        )
    }

    suspend fun deleteNote(id: Long) {
        dao.deleteNoteById(id)
    }

    companion object {
        const val MAX_PHRASE_LENGTH = 500
        const val MAX_NOTE_LENGTH = 1000

        internal fun sanitizeText(raw: String, maxLength: Int): String {
            val cleaned = buildString(raw.length.coerceAtMost(maxLength)) {
                for (ch in raw) {
                    if (ch == '\n' || ch == '\t' || !ch.isISOControl()) {
                        append(ch)
                    }
                    if (length >= maxLength) break
                }
            }
            return cleaned.trim()
        }
    }
}
