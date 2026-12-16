package com.example.data

import androidx.compose.runtime.Immutable
import androidx.room.Dao
import androidx.room.Entity
import androidx.room.Insert
import androidx.room.OnConflictStrategy
import androidx.room.PrimaryKey
import androidx.room.Query
import kotlinx.coroutines.flow.Flow

@Immutable
@Entity(tableName = "gesture_samples")
data class GestureSampleEntity(
    @PrimaryKey(autoGenerate = true)
    val id: Long = 0L,
    val classId: Int,
    val uzbekText: String,
    val russianHint: String,
    val categoryCode: String,
    val sequenceJson: String,
    val embeddingCsv: String,
    val createdAtMillis: Long = System.currentTimeMillis()
)

@Dao
interface GestureSampleDao {
    @Query("SELECT * FROM gesture_samples ORDER BY createdAtMillis DESC")
    fun observeAllSamples(): Flow<List<GestureSampleEntity>>

    @Query("SELECT * FROM gesture_samples")
    suspend fun getAllSamplesOnce(): List<GestureSampleEntity>

    @Query("SELECT COUNT(*) FROM gesture_samples")
    fun observeSampleCount(): Flow<Int>

    @Insert(onConflict = OnConflictStrategy.REPLACE)
    suspend fun insertSample(sample: GestureSampleEntity): Long

    @Query("DELETE FROM gesture_samples WHERE id = :id")
    suspend fun deleteSampleById(id: Long)
}
