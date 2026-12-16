package com.example.ui.screens

import android.content.ClipData
import android.content.ClipboardManager
import android.content.Context
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.WindowInsets
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.navigationBarsPadding
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.statusBarsPadding
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.layout.widthIn
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.LazyRow
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.automirrored.rounded.ArrowBack
import androidx.compose.material.icons.automirrored.rounded.VolumeUp
import androidx.compose.material.icons.rounded.BookmarkBorder
import androidx.compose.material.icons.rounded.Close
import androidx.compose.material.icons.rounded.ContentCopy
import androidx.compose.material.icons.rounded.DeleteOutline
import androidx.compose.material.icons.rounded.Search
import androidx.compose.material.icons.rounded.Stop
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Scaffold
import androidx.compose.material3.SnackbarHost
import androidx.compose.material3.SnackbarHostState
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import com.example.R
import com.example.data.NoteTags
import com.example.data.PhraseNoteEntity
import com.example.tts.TtsUiState
import com.example.ui.components.LiquidGlassAtmosphereBackground
import com.example.ui.components.LiquidGlassBadge
import com.example.ui.components.LiquidGlassIconButton
import com.example.ui.components.LiquidGlassPill
import com.example.ui.components.LiquidGlassSurface
import com.example.ui.theme.CoralGlass
import com.example.ui.theme.GlacierMist
import com.example.ui.theme.GlacierWhite
import com.example.ui.theme.GlassScrimDark
import com.example.ui.theme.ObsidianDeep
import com.example.ui.theme.SamarkandTeal
import com.example.viewmodel.NotesUiState
import kotlinx.coroutines.launch
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale

@Composable
fun NotesScreen(
    uiState: NotesUiState,
    ttsState: TtsUiState,
    onNavigateBack: () -> Unit,
    onSearchChanged: (String) -> Unit,
    onTagSelected: (String) -> Unit,
    onSpeakNote: (PhraseNoteEntity) -> Unit,
    onDeleteNote: (Long) -> Unit
) {
    val context = LocalContext.current
    val scope = rememberCoroutineScope()
    val snackbarHostState = remember { SnackbarHostState() }
    val copiedMessage = stringResource(R.string.notes_copied_toast)
    val deletedMessage = stringResource(R.string.notes_deleted_toast)

    val dateFormatter = remember {
        SimpleDateFormat("dd MMM, HH:mm", Locale.forLanguageTag("ru"))
    }

    Scaffold(
        containerColor = ObsidianDeep,
        contentWindowInsets = WindowInsets(0, 0, 0, 0),
        snackbarHost = {
            SnackbarHost(
                hostState = snackbarHostState,
                modifier = Modifier.navigationBarsPadding()
            )
        }
    ) { _ ->
        Box(modifier = Modifier.fillMaxSize()) {
            LiquidGlassAtmosphereBackground(modifier = Modifier.fillMaxSize())

            Column(
                modifier = Modifier
                    .fillMaxSize()
                    .statusBarsPadding()
                    .navigationBarsPadding()
                    .padding(horizontal = 16.dp, vertical = 12.dp),
                horizontalAlignment = Alignment.CenterHorizontally
            ) {
                Column(
                    modifier = Modifier
                        .fillMaxWidth()
                        .widthIn(max = 640.dp),
                    verticalArrangement = Arrangement.spacedBy(12.dp)
                ) {
                    // Header Row
                    Row(
                        modifier = Modifier.fillMaxWidth(),
                        verticalAlignment = Alignment.CenterVertically,
                        horizontalArrangement = Arrangement.spacedBy(12.dp)
                    ) {
                        LiquidGlassIconButton(
                            icon = Icons.AutoMirrored.Rounded.ArrowBack,
                            contentDescription = stringResource(R.string.cd_navigate_back),
                            onClick = onNavigateBack,
                            testTag = "notes_back_button"
                        )
                        Column(modifier = Modifier.weight(1f)) {
                            Text(
                                text = stringResource(R.string.notes_screen_title),
                                style = MaterialTheme.typography.titleLarge,
                                color = GlacierWhite
                            )
                            Text(
                                text = "${uiState.allNotes.size} · ${stringResource(R.string.mode_offline_badge)}",
                                style = MaterialTheme.typography.labelSmall,
                                color = SamarkandTeal
                            )
                        }
                        LiquidGlassBadge(
                            text = ttsState.activeLocaleLabel,
                            dotColor = SamarkandTeal,
                            accentColor = GlacierWhite
                        )
                    }

                    // Search Bar
                    OutlinedTextField(
                        value = uiState.searchQuery,
                        onValueChange = onSearchChanged,
                        placeholder = { Text(stringResource(R.string.notes_search_placeholder)) },
                        leadingIcon = {
                            Icon(
                                imageVector = Icons.Rounded.Search,
                                contentDescription = null,
                                tint = GlacierMist
                            )
                        },
                        trailingIcon = {
                            if (uiState.searchQuery.isNotEmpty()) {
                                IconButton(onClick = { onSearchChanged("") }) {
                                    Icon(
                                        imageVector = Icons.Rounded.Close,
                                        contentDescription = stringResource(R.string.btn_clear),
                                        tint = GlacierMist
                                    )
                                }
                            }
                        },
                        singleLine = true,
                        shape = RoundedCornerShape(22.dp),
                        colors = glassTextFieldColors(),
                        modifier = Modifier
                            .fillMaxWidth()
                            .testTag("notes_search_input")
                    )

                    // Tag Filter Chips
                    LazyRow(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                        items(NoteTags.filterTags) { tag ->
                            val isSelected = uiState.selectedTag == tag
                            LiquidGlassPill(
                                onClick = { onTagSelected(tag) },
                                active = isSelected,
                                contentPadding = PaddingValues(horizontal = 14.dp, vertical = 9.dp),
                                testTag = "notes_filter_$tag"
                            ) {
                                Text(
                                    text = tag,
                                    style = MaterialTheme.typography.labelLarge,
                                    color = if (isSelected) SamarkandTeal else GlacierWhite
                                )
                            }
                        }
                    }
                }

                Spacer(modifier = Modifier.height(14.dp))

                // Notes List or Empty State
                if (uiState.filteredNotes.isEmpty()) {
                    Box(
                        modifier = Modifier
                            .weight(1f)
                            .fillMaxWidth()
                            .widthIn(max = 460.dp),
                        contentAlignment = Alignment.Center
                    ) {
                        LiquidGlassSurface(
                            modifier = Modifier.fillMaxWidth(),
                            shape = RoundedCornerShape(28.dp),
                            scrimColor = GlassScrimDark,
                            contentPadding = PaddingValues(26.dp)
                        ) {
                            Column(
                                horizontalAlignment = Alignment.CenterHorizontally,
                                verticalArrangement = Arrangement.spacedBy(12.dp)
                            ) {
                                Icon(
                                    imageVector = Icons.Rounded.BookmarkBorder,
                                    contentDescription = null,
                                    tint = SamarkandTeal,
                                    modifier = Modifier.size(44.dp)
                                )
                                Text(
                                    text = stringResource(R.string.notes_empty_title),
                                    style = MaterialTheme.typography.titleMedium,
                                    color = GlacierWhite,
                                    textAlign = TextAlign.Center
                                )
                                Text(
                                    text = stringResource(R.string.notes_empty_body),
                                    style = MaterialTheme.typography.bodyMedium,
                                    color = GlacierMist,
                                    textAlign = TextAlign.Center
                                )
                            }
                        }
                    }
                } else {
                    LazyColumn(
                        modifier = Modifier
                            .weight(1f)
                            .fillMaxWidth()
                            .widthIn(max = 640.dp)
                            .testTag("notes_list"),
                        verticalArrangement = Arrangement.spacedBy(12.dp),
                        contentPadding = PaddingValues(bottom = 20.dp)
                    ) {
                        items(uiState.filteredNotes, key = { it.id }) { item ->
                            val isSpeakingThis = ttsState.isSpeaking &&
                                ttsState.speakingUtteranceId == "note_${item.id}"
                            PhraseNoteGlassCard(
                                item = item,
                                formattedTime = dateFormatter.format(Date(item.createdAtMillis)),
                                isSpeaking = isSpeakingThis,
                                ttsReady = ttsState.isReady,
                                onSpeak = { onSpeakNote(item) },
                                onCopy = {
                                    copyToClipboard(context, item.phraseText)
                                    scope.launch {
                                        snackbarHostState.showSnackbar(copiedMessage)
                                    }
                                },
                                onDelete = {
                                    onDeleteNote(item.id)
                                    scope.launch {
                                        snackbarHostState.showSnackbar(deletedMessage)
                                    }
                                }
                            )
                        }
                    }
                }
            }
        }
    }
}

@Composable
private fun PhraseNoteGlassCard(
    item: PhraseNoteEntity,
    formattedTime: String,
    isSpeaking: Boolean,
    ttsReady: Boolean,
    onSpeak: () -> Unit,
    onCopy: () -> Unit,
    onDelete: () -> Unit
) {
    LiquidGlassSurface(
        modifier = Modifier
            .fillMaxWidth()
            .testTag("note_card_${item.id}"),
        shape = RoundedCornerShape(24.dp),
        scrimColor = GlassScrimDark,
        accentGlow = if (isSpeaking) SamarkandTeal else null,
        contentPadding = PaddingValues(16.dp)
    ) {
        Column(verticalArrangement = Arrangement.spacedBy(10.dp)) {
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.SpaceBetween,
                verticalAlignment = Alignment.CenterVertically
            ) {
                LiquidGlassBadge(
                    text = item.tag,
                    dotColor = SamarkandTeal,
                    accentColor = SamarkandTeal
                )
                Text(
                    text = formattedTime,
                    style = MaterialTheme.typography.labelSmall,
                    color = GlacierMist
                )
            }

            Text(
                text = item.phraseText,
                style = MaterialTheme.typography.headlineMedium,
                color = GlacierWhite
            )

            if (item.note.isNotBlank()) {
                Text(
                    text = item.note,
                    style = MaterialTheme.typography.bodyMedium,
                    color = GlacierMist,
                    maxLines = 3,
                    overflow = TextOverflow.Ellipsis
                )
            }

            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.spacedBy(8.dp),
                verticalAlignment = Alignment.CenterVertically
            ) {
                LiquidGlassPill(
                    onClick = onSpeak,
                    active = isSpeaking,
                    enabled = ttsReady,
                    modifier = Modifier.weight(1f),
                    contentPadding = PaddingValues(horizontal = 12.dp, vertical = 10.dp),
                    testTag = "note_speak_${item.id}"
                ) {
                    Icon(
                        imageVector = if (isSpeaking) Icons.Rounded.Stop else Icons.AutoMirrored.Rounded.VolumeUp,
                        contentDescription = stringResource(R.string.cd_speak_phrase),
                        tint = if (isSpeaking) SamarkandTeal else GlacierWhite,
                        modifier = Modifier.size(18.dp)
                    )
                    Spacer(modifier = Modifier.width(6.dp))
                    Text(
                        text = stringResource(R.string.btn_speak),
                        style = MaterialTheme.typography.labelLarge,
                        color = if (isSpeaking) SamarkandTeal else GlacierWhite
                    )
                }

                LiquidGlassIconButton(
                    icon = Icons.Rounded.ContentCopy,
                    contentDescription = stringResource(R.string.cd_copy_note),
                    onClick = onCopy,
                    testTag = "note_copy_${item.id}"
                )

                LiquidGlassIconButton(
                    icon = Icons.Rounded.DeleteOutline,
                    contentDescription = stringResource(R.string.cd_delete_note),
                    onClick = onDelete,
                    active = false,
                    activeTint = CoralGlass,
                    testTag = "note_delete_${item.id}"
                )
            }
        }
    }
}

private fun copyToClipboard(context: Context, text: String) {
    val clipboard = context.getSystemService(Context.CLIPBOARD_SERVICE) as? ClipboardManager
    clipboard?.setPrimaryClip(ClipData.newPlainText("ImoSign Phrase", text))
}
