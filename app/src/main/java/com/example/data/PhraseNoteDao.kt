package com.example.data

import androidx.room.Dao
import androidx.room.Insert
import androidx.room.OnConflictStrategy
import androidx.room.Query
import kotlinx.coroutines.flow.Flow

@Dao
interface PhraseNoteDao {

    @Query("SELECT * FROM phrase_notes ORDER BY createdAtMillis DESC")
    fun observeAllNotes(): Flow<List<PhraseNoteEntity>>

    @Query("SELECT COUNT(*) FROM phrase_notes")
    fun observeNotesCount(): Flow<Int>

    @Insert(onConflict = OnConflictStrategy.REPLACE)
    suspend fun insertNote(note: PhraseNoteEntity): Long

    @Query("DELETE FROM phrase_notes WHERE id = :id")
    suspend fun deleteNoteById(id: Long)
}
