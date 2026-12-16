package com.example.ui.screens

import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.navigationBarsPadding
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.LazyRow
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.automirrored.rounded.VolumeUp
import androidx.compose.material.icons.rounded.Add
import androidx.compose.material.icons.rounded.Check
import androidx.compose.material.icons.rounded.Close
import androidx.compose.material.icons.rounded.RecordVoiceOver
import androidx.compose.material.icons.rounded.Refresh
import androidx.compose.material.icons.rounded.Search
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.ModalBottomSheet
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.OutlinedTextFieldDefaults
import androidx.compose.material3.Slider
import androidx.compose.material3.SliderDefaults
import androidx.compose.material3.Surface
import androidx.compose.material3.Switch
import androidx.compose.material3.SwitchDefaults
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.material3.rememberModalBottomSheetState
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.compose.ui.window.Dialog
import com.example.R
import com.example.data.NoteTags
import com.example.ml.CalibrationConfig
import com.example.ml.GestureCategory
import com.example.ml.UzslGesture
import com.example.tts.TtsUiState
import com.example.tts.TtsVoiceItem
import com.example.ui.components.LiquidGlassBadge
import com.example.ui.components.LiquidGlassPill
import com.example.ui.components.LiquidGlassSurface
import com.example.ui.theme.AmberGlass
import com.example.ui.theme.GlacierMist
import com.example.ui.theme.GlacierWhite
import com.example.ui.theme.GlassHighlightBottom
import com.example.ui.theme.GlassHighlightMid
import com.example.ui.theme.GlassHighlightTop
import com.example.ui.theme.GlassScrimDark
import com.example.ui.theme.GlassScrimMedium
import com.example.ui.theme.ObsidianDeep
import com.example.ui.theme.ObsidianElevated
import com.example.ui.theme.ObsidianSurface
import com.example.ui.theme.SamarkandTeal
import com.example.ui.theme.SamarkandTealContainer
import kotlin.math.roundToInt

@Composable
fun SavePhraseNoteDialog(
    initialPhrase: String,
    onDismiss: () -> Unit,
    onConfirmSave: (phrase: String, note: String, tag: String) -> Unit
) {
    var phrase by remember(initialPhrase) { mutableStateOf(initialPhrase) }
    var noteText by remember { mutableStateOf("") }
    var selectedTag by remember { mutableStateOf(NoteTags.DIALOG) }

    Dialog(onDismissRequest = onDismiss) {
        LiquidGlassSurface(
            modifier = Modifier.fillMaxWidth(),
            shape = RoundedCornerShape(28.dp),
            scrimColor = ObsidianSurface.copy(alpha = 0.94f),
            contentPadding = PaddingValues(20.dp)
        ) {
            Column(verticalArrangement = Arrangement.spacedBy(14.dp)) {
                Text(
                    text = stringResource(R.string.dialog_save_note_title),
                    style = MaterialTheme.typography.titleLarge,
                    color = GlacierWhite
                )

                OutlinedTextField(
                    value = phrase,
                    onValueChange = { phrase = it },
                    label = { Text(stringResource(R.string.dialog_phrase_label)) },
                    singleLine = false,
                    maxLines = 3,
                    colors = glassTextFieldColors(),
                    shape = RoundedCornerShape(18.dp),
                    modifier = Modifier
                        .fillMaxWidth()
                        .testTag("save_dialog_phrase_input")
                )

                OutlinedTextField(
                    value = noteText,
                    onValueChange = { noteText = it },
                    label = { Text(stringResource(R.string.dialog_note_label)) },
                    placeholder = { Text(stringResource(R.string.dialog_note_placeholder)) },
                    singleLine = false,
                    maxLines = 3,
                    colors = glassTextFieldColors(),
                    shape = RoundedCornerShape(18.dp),
                    modifier = Modifier
                        .fillMaxWidth()
                        .testTag("save_dialog_note_input")
                )

                Column(verticalArrangement = Arrangement.spacedBy(8.dp)) {
                    Text(
                        text = stringResource(R.string.dialog_tag_label),
                        style = MaterialTheme.typography.labelLarge,
                        color = GlacierMist
                    )
                    LazyRow(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                        items(NoteTags.selectableTags) { tag ->
                            LiquidGlassPill(
                                onClick = { selectedTag = tag },
                                active = selectedTag == tag,
                                contentPadding = PaddingValues(horizontal = 14.dp, vertical = 8.dp),
                                testTag = "save_tag_$tag"
                            ) {
                                Text(
                                    text = tag,
                                    style = MaterialTheme.typography.labelLarge,
                                    color = if (selectedTag == tag) SamarkandTeal else GlacierWhite
                                )
                            }
                        }
                    }
                }

                Spacer(modifier = Modifier.height(4.dp))

                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.End,
                    verticalAlignment = Alignment.CenterVertically
                ) {
                    TextButton(
                        onClick = onDismiss,
                        modifier = Modifier.testTag("save_dialog_cancel")
                    ) {
                        Text(
                            text = stringResource(R.string.btn_cancel),
                            color = GlacierMist
                        )
                    }
                    Spacer(modifier = Modifier.width(8.dp))
                    Button(
                        onClick = { onConfirmSave(phrase, noteText, selectedTag) },
                        enabled = phrase.isNotBlank(),
                        shape = RoundedCornerShape(20.dp),
                        colors = ButtonDefaults.buttonColors(
                            containerColor = SamarkandTeal,
                            contentColor = ObsidianDeep
                        ),
                        modifier = Modifier.testTag("save_dialog_confirm")
                    ) {
                        Text(
                            text = stringResource(R.string.btn_save),
                            style = MaterialTheme.typography.labelLarge
                        )
                    }
                }
            }
        }
    }
}

@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun CalibrationAndDictionarySheet(
    calibration: CalibrationConfig,
    lexiconSize: Int,
    backendName: String,
    searchLexicon: (String, GestureCategory, Boolean) -> List<UzslGesture>,
    onConfidenceChange: (Float) -> Unit,
    onHoldFramesChange: (Int) -> Unit,
    onWindowFramesChange: (Int) -> Unit,
    onEmaAlphaChange: (Float) -> Unit,
    onBlankFilterChange: (Float) -> Unit,
    onCooldownChange: (Long) -> Unit,
    onToggleSkeleton: () -> Unit,
    onToggleTabletop: () -> Unit,
    onToggleMirror: () -> Unit,
    onToggleRussianHints: () -> Unit,
    onToggleFullVocabulary: () -> Unit,
    onResetDefaults: () -> Unit,
    onInsertGesture: (UzslGesture) -> Unit,
    onDismiss: () -> Unit
) {
    val sheetState = rememberModalBottomSheetState(skipPartiallyExpanded = true)
    var selectedTab by remember { mutableIntStateOf(0) }
    var dictQuery by remember { mutableStateOf("") }
    var dictCategory by remember { mutableStateOf(GestureCategory.ALL) }
    var coreOnly by remember { mutableStateOf(false) }
    val filteredGestures = remember(dictQuery, dictCategory, coreOnly, lexiconSize) {
        searchLexicon(dictQuery, dictCategory, coreOnly)
    }

    ModalBottomSheet(
        onDismissRequest = onDismiss,
        sheetState = sheetState,
        containerColor = ObsidianSurface.copy(alpha = 0.96f),
        contentColor = GlacierWhite,
        shape = RoundedCornerShape(topStart = 32.dp, topEnd = 32.dp)
    ) {
        Column(
            modifier = Modifier
                .fillMaxWidth()
                .navigationBarsPadding()
                .padding(horizontal = 20.dp, vertical = 8.dp),
            verticalArrangement = Arrangement.spacedBy(14.dp)
        ) {
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.SpaceBetween,
                verticalAlignment = Alignment.CenterVertically
            ) {
                Column(modifier = Modifier.weight(1f)) {
                    Text(
                        text = stringResource(R.string.calibration_title),
                        style = MaterialTheme.typography.titleLarge,
                        color = GlacierWhite
                    )
                    Text(
                        text = "$backendName · $lexiconSize жестов на камере · imo-ishora.uz",
                        style = MaterialTheme.typography.labelSmall,
                        color = SamarkandTeal,
                        maxLines = 1,
                        overflow = TextOverflow.Ellipsis
                    )
                }
                if (selectedTab == 0) {
                    TextButton(
                        onClick = onResetDefaults,
                        modifier = Modifier.testTag("calibration_reset_button")
                    ) {
                        Icon(
                            imageVector = Icons.Rounded.Refresh,
                            contentDescription = null,
                            tint = SamarkandTeal,
                            modifier = Modifier.size(18.dp)
                        )
                        Spacer(modifier = Modifier.width(4.dp))
                        Text(
                            text = stringResource(R.string.btn_reset_defaults),
                            color = SamarkandTeal
                        )
                    }
                }
            }

            Row(
                modifier = Modifier
                    .fillMaxWidth()
                    .clip(RoundedCornerShape(22.dp))
                    .background(ObsidianDeep.copy(alpha = 0.7f))
                    .padding(4.dp),
                horizontalArrangement = Arrangement.spacedBy(6.dp)
            ) {
                SegmentedGlassTab(
                    title = stringResource(R.string.calibration_tab_tuning),
                    selected = selectedTab == 0,
                    onClick = { selectedTab = 0 },
                    modifier = Modifier
                        .weight(1f)
                        .testTag("tab_calibration")
                )
                SegmentedGlassTab(
                    title = "${stringResource(R.string.calibration_tab_dictionary)} ($lexiconSize)",
                    selected = selectedTab == 1,
                    onClick = { selectedTab = 1 },
                    modifier = Modifier
                        .weight(1f)
                        .testTag("tab_dictionary")
                )
            }

            if (selectedTab == 0) {
                LazyColumn(
                    modifier = Modifier
                        .fillMaxWidth()
                        .heightIn(max = 460.dp),
                    verticalArrangement = Arrangement.spacedBy(12.dp),
                    contentPadding = PaddingValues(bottom = 16.dp)
                ) {
                    item {
                        CalibrationSliderRow(
                            label = stringResource(R.string.calibration_confidence_label),
                            valueLabel = "${(calibration.confidenceThreshold * 100).roundToInt()}%",
                            value = calibration.confidenceThreshold,
                            valueRange = 0.35f..0.95f,
                            onValueChange = onConfidenceChange
                        )
                    }
                    item {
                        CalibrationSliderRow(
                            label = stringResource(R.string.calibration_window_label),
                            valueLabel = "${calibration.windowSizeFrames} кдр",
                            value = calibration.windowSizeFrames.toFloat(),
                            valueRange = 30f..60f,
                            steps = 29,
                            onValueChange = { onWindowFramesChange(it.roundToInt()) }
                        )
                    }
                    item {
                        CalibrationSliderRow(
                            label = stringResource(R.string.calibration_hold_frames_label),
                            valueLabel = "${calibration.holdFramesRequired} кдр",
                            value = calibration.holdFramesRequired.toFloat(),
                            valueRange = 3f..16f,
                            steps = 12,
                            onValueChange = { onHoldFramesChange(it.roundToInt()) }
                        )
                    }
                    item {
                        CalibrationSliderRow(
                            label = stringResource(R.string.calibration_ema_label),
                            valueLabel = "${(calibration.emaAlpha * 100).roundToInt()}%",
                            value = calibration.emaAlpha,
                            valueRange = 0.15f..0.75f,
                            onValueChange = onEmaAlphaChange
                        )
                    }
                    item {
                        CalibrationSliderRow(
                            label = stringResource(R.string.calibration_blank_filter_label),
                            valueLabel = "${(calibration.blankFilterThreshold * 100).roundToInt()}%",
                            value = calibration.blankFilterThreshold,
                            valueRange = 0.20f..0.80f,
                            onValueChange = onBlankFilterChange
                        )
                    }
                    item {
                        CalibrationSliderRow(
                            label = stringResource(R.string.calibration_cooldown_label),
                            valueLabel = "${calibration.cooldownMs} мс",
                            value = calibration.cooldownMs.toFloat(),
                            valueRange = 600f..4000f,
                            steps = 16,
                            onValueChange = { onCooldownChange(((it / 200f).roundToInt() * 200L)) }
                        )
                    }
                    item { HorizontalDivider(color = GlassHighlightBottom) }
                    item {
                        CalibrationSwitchRow(
                            label = stringResource(R.string.calibration_tabletop_toggle),
                            checked = calibration.tabletopFlipped,
                            onCheckedChange = { onToggleTabletop() }
                        )
                    }
                    item {
                        CalibrationSwitchRow(
                            label = stringResource(R.string.calibration_mirror_toggle),
                            checked = calibration.mirrorPreview,
                            onCheckedChange = { onToggleMirror() }
                        )
                    }
                    item {
                        CalibrationSwitchRow(
                            label = stringResource(R.string.calibration_skeleton_toggle),
                            checked = calibration.showSkeleton,
                            onCheckedChange = { onToggleSkeleton() }
                        )
                    }
                    item {
                        CalibrationSwitchRow(
                            label = stringResource(R.string.calibration_hints_toggle),
                            checked = calibration.showRussianHints,
                            onCheckedChange = { onToggleRussianHints() }
                        )
                    }
                    item {
                        CalibrationSwitchRow(
                            label = stringResource(R.string.calibration_full_vocab_toggle),
                            checked = calibration.fullVocabularyLiveMode,
                            onCheckedChange = { onToggleFullVocabulary() }
                        )
                    }
                }
            } else {
                OutlinedTextField(
                    value = dictQuery,
                    onValueChange = { dictQuery = it },
                    placeholder = { Text(stringResource(R.string.trainer_search_hint)) },
                    leadingIcon = { Icon(Icons.Rounded.Search, contentDescription = null, tint = GlacierMist) },
                    trailingIcon = {
                        if (dictQuery.isNotEmpty()) {
                            IconButton(onClick = { dictQuery = "" }) {
                                Icon(Icons.Rounded.Close, contentDescription = null, tint = GlacierMist)
                            }
                        }
                    },
                    singleLine = true,
                    shape = RoundedCornerShape(18.dp),
                    colors = glassTextFieldColors(),
                    modifier = Modifier.fillMaxWidth()
                )
                LazyRow(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                    item {
                        LiquidGlassPill(
                            onClick = { coreOnly = !coreOnly },
                            active = coreOnly,
                            contentPadding = PaddingValues(horizontal = 12.dp, vertical = 7.dp),
                            testTag = "dict_live_only_filter"
                        ) {
                            Text(
                                text = "Базовые (38)",
                                style = MaterialTheme.typography.labelLarge,
                                color = if (coreOnly) SamarkandTeal else AmberGlass
                            )
                        }
                    }
                    items(GestureCategory.entries) { cat ->
                        val active = dictCategory == cat
                        LiquidGlassPill(
                            onClick = { dictCategory = cat },
                            active = active,
                            contentPadding = PaddingValues(horizontal = 12.dp, vertical = 7.dp)
                        ) {
                            Text(
                                text = cat.titleRu,
                                style = MaterialTheme.typography.labelLarge,
                                color = if (active) SamarkandTeal else GlacierWhite
                            )
                        }
                    }
                }
                LazyColumn(
                    modifier = Modifier
                        .fillMaxWidth()
                        .heightIn(max = 360.dp),
                    verticalArrangement = Arrangement.spacedBy(8.dp),
                    contentPadding = PaddingValues(bottom = 20.dp)
                ) {
                    items(filteredGestures, key = { it.classId }) { gesture ->
                        GestureDictionaryRow(
                            gesture = gesture,
                            onInsert = { onInsertGesture(gesture) }
                        )
                    }
                }
            }
        }
    }
}

@Composable
private fun GestureDictionaryRow(
    gesture: UzslGesture,
    onInsert: () -> Unit
) {
    Surface(
        shape = RoundedCornerShape(20.dp),
        color = ObsidianElevated.copy(alpha = 0.72f),
        border = BorderStroke(
            1.dp,
            Brush.linearGradient(listOf(GlassHighlightMid, GlassHighlightBottom))
        ),
        modifier = Modifier.fillMaxWidth()
    ) {
        Row(
            modifier = Modifier
                .fillMaxWidth()
                .padding(horizontal = 14.dp, vertical = 11.dp),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.spacedBy(12.dp)
        ) {
            Column(
                modifier = Modifier.weight(1f),
                verticalArrangement = Arrangement.spacedBy(3.dp)
            ) {
                Row(
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.spacedBy(8.dp)
                ) {
                    Text(
                        text = gesture.uzbekText,
                        style = MaterialTheme.typography.titleMedium,
                        color = GlacierWhite
                    )
                    Text(
                        text = "#${gesture.classId}",
                        style = MaterialTheme.typography.labelSmall,
                        color = GlacierMist
                    )
                }
                Text(
                    text = gesture.russianHint,
                    style = MaterialTheme.typography.bodySmall,
                    color = SamarkandTeal,
                    maxLines = 1,
                    overflow = TextOverflow.Ellipsis
                )
                if (gesture.instruction.isNotBlank()) {
                    Text(
                        text = gesture.instruction,
                        style = MaterialTheme.typography.labelSmall,
                        color = GlacierMist,
                        maxLines = 2,
                        overflow = TextOverflow.Ellipsis
                    )
                }
                Row(horizontalArrangement = Arrangement.spacedBy(6.dp)) {
                    val sectionLabel = gesture.imoSection.takeIf { it.isNotBlank() }
                        ?: gesture.category.titleRu
                    LiquidGlassBadge(text = sectionLabel, accentColor = GlacierMist)
                    if (gesture.isLiveReady) {
                        LiquidGlassBadge(
                            text = if (gesture.isCoreGesture) "Базовый · камера" else "На камере",
                            dotColor = SamarkandTeal,
                            accentColor = SamarkandTeal
                        )
                    }
                    if (gesture.handCount == 2) {
                        LiquidGlassBadge(
                            text = if (gesture.isDynamic) "2 руки · дин." else "2 руки",
                            dotColor = AmberGlass,
                            accentColor = AmberGlass
                        )
                    }
                }
            }
            Surface(
                onClick = onInsert,
                shape = CircleShape,
                color = SamarkandTealContainer,
                border = BorderStroke(1.dp, SamarkandTeal.copy(alpha = 0.5f)),
                modifier = Modifier
                    .size(48.dp)
                    .testTag("insert_gesture_${gesture.id}")
            ) {
                Box(contentAlignment = Alignment.Center) {
                    Icon(
                        imageVector = Icons.Rounded.Add,
                        contentDescription = "Добавить ${gesture.uzbekText}",
                        tint = SamarkandTeal
                    )
                }
            }
        }
    }
}

@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun VoicePickerSheet(
    ttsState: TtsUiState,
    onSelectVoice: (String?) -> Unit,
    onTestVoice: () -> Unit,
    onDismiss: () -> Unit
) {
    val sheetState = rememberModalBottomSheetState(skipPartiallyExpanded = true)

    ModalBottomSheet(
        onDismissRequest = onDismiss,
        sheetState = sheetState,
        containerColor = ObsidianSurface.copy(alpha = 0.96f),
        contentColor = GlacierWhite,
        shape = RoundedCornerShape(topStart = 32.dp, topEnd = 32.dp)
    ) {
        Column(
            modifier = Modifier
                .fillMaxWidth()
                .navigationBarsPadding()
                .padding(horizontal = 20.dp, vertical = 8.dp),
            verticalArrangement = Arrangement.spacedBy(14.dp)
        ) {
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.SpaceBetween,
                verticalAlignment = Alignment.CenterVertically
            ) {
                Text(
                    text = stringResource(R.string.voice_sheet_title),
                    style = MaterialTheme.typography.titleLarge,
                    color = GlacierWhite,
                    modifier = Modifier.weight(1f)
                )
                LiquidGlassPill(
                    onClick = onTestVoice,
                    active = true,
                    contentPadding = PaddingValues(horizontal = 12.dp, vertical = 8.dp),
                    testTag = "voice_test_button"
                ) {
                    Icon(
                        imageVector = Icons.AutoMirrored.Rounded.VolumeUp,
                        contentDescription = null,
                        tint = SamarkandTeal,
                        modifier = Modifier.size(18.dp)
                    )
                    Spacer(modifier = Modifier.width(6.dp))
                    Text(
                        text = stringResource(R.string.voice_test_button),
                        style = MaterialTheme.typography.labelLarge,
                        color = SamarkandTeal
                    )
                }
            }

            Surface(
                shape = RoundedCornerShape(18.dp),
                color = if (ttsState.hasUzbekVoice) {
                    SamarkandTealContainer.copy(alpha = 0.65f)
                } else {
                    ObsidianElevated.copy(alpha = 0.78f)
                },
                border = BorderStroke(
                    1.dp,
                    if (ttsState.hasUzbekVoice) SamarkandTeal.copy(alpha = 0.5f) else AmberGlass.copy(alpha = 0.45f)
                )
            ) {
                Row(
                    modifier = Modifier
                        .fillMaxWidth()
                        .padding(14.dp),
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.spacedBy(10.dp)
                ) {
                    Icon(
                        imageVector = Icons.Rounded.RecordVoiceOver,
                        contentDescription = null,
                        tint = if (ttsState.hasUzbekVoice) SamarkandTeal else AmberGlass
                    )
                    Text(
                        text = stringResource(
                            if (ttsState.hasUzbekVoice) R.string.voice_uzbek_available
                            else R.string.voice_uzbek_fallback
                        ),
                        style = MaterialTheme.typography.bodySmall,
                        color = GlacierWhite
                    )
                }
            }

            LazyColumn(
                modifier = Modifier
                    .fillMaxWidth()
                    .heightIn(max = 380.dp),
                verticalArrangement = Arrangement.spacedBy(8.dp),
                contentPadding = PaddingValues(bottom = 20.dp)
            ) {
                item {
                    VoiceOptionRow(
                        title = stringResource(R.string.voice_system_default),
                        subtitle = "Автовыбор (uz-UZ → ru-RU)",
                        isOffline = true,
                        selected = ttsState.activeVoiceName == null,
                        onClick = { onSelectVoice(null) }
                    )
                }
                items(ttsState.availableVoices, key = { it.name }) { voice: TtsVoiceItem ->
                    VoiceOptionRow(
                        title = voice.displayTitle,
                        subtitle = "${voice.localeTag} • ${voice.name.take(28)}",
                        isOffline = voice.isOffline,
                        selected = ttsState.activeVoiceName == voice.name,
                        onClick = { onSelectVoice(voice.name) }
                    )
                }
            }
        }
    }
}

@Composable
private fun VoiceOptionRow(
    title: String,
    subtitle: String,
    isOffline: Boolean,
    selected: Boolean,
    onClick: () -> Unit
) {
    Surface(
        shape = RoundedCornerShape(18.dp),
        color = if (selected) SamarkandTealContainer.copy(alpha = 0.72f) else ObsidianElevated.copy(alpha = 0.65f),
        border = BorderStroke(
            1.dp,
            if (selected) SamarkandTeal.copy(alpha = 0.75f) else GlassHighlightBottom
        ),
        modifier = Modifier
            .fillMaxWidth()
            .clickable(onClick = onClick)
    ) {
        Row(
            modifier = Modifier
                .fillMaxWidth()
                .padding(horizontal = 14.dp, vertical = 12.dp),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.spacedBy(12.dp)
        ) {
            Column(modifier = Modifier.weight(1f)) {
                Text(
                    text = title,
                    style = MaterialTheme.typography.titleSmall,
                    color = GlacierWhite,
                    maxLines = 1,
                    overflow = TextOverflow.Ellipsis
                )
                Text(
                    text = subtitle,
                    style = MaterialTheme.typography.labelSmall,
                    color = GlacierMist,
                    maxLines = 1,
                    overflow = TextOverflow.Ellipsis
                )
            }
            if (isOffline) {
                LiquidGlassBadge(
                    text = stringResource(R.string.voice_offline_tag),
                    dotColor = SamarkandTeal,
                    accentColor = SamarkandTeal
                )
            }
            if (selected) {
                Icon(
                    imageVector = Icons.Rounded.Check,
                    contentDescription = null,
                    tint = SamarkandTeal,
                    modifier = Modifier.size(20.dp)
                )
            }
        }
    }
}

@Composable
private fun SegmentedGlassTab(
    title: String,
    selected: Boolean,
    onClick: () -> Unit,
    modifier: Modifier = Modifier
) {
    Surface(
        onClick = onClick,
        shape = RoundedCornerShape(18.dp),
        color = if (selected) SamarkandTealContainer else Color.Transparent,
        border = if (selected) BorderStroke(1.dp, SamarkandTeal.copy(alpha = 0.65f)) else null,
        modifier = modifier.height(44.dp)
    ) {
        Box(contentAlignment = Alignment.Center) {
            Text(
                text = title,
                style = MaterialTheme.typography.labelLarge,
                color = if (selected) SamarkandTeal else GlacierMist,
                maxLines = 1,
                overflow = TextOverflow.Ellipsis
            )
        }
    }
}

@Composable
private fun CalibrationSliderRow(
    label: String,
    valueLabel: String,
    value: Float,
    valueRange: ClosedFloatingPointRange<Float>,
    steps: Int = 0,
    onValueChange: (Float) -> Unit
) {
    Column(verticalArrangement = Arrangement.spacedBy(4.dp)) {
        Row(
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.SpaceBetween,
            verticalAlignment = Alignment.CenterVertically
        ) {
            Text(
                text = label,
                style = MaterialTheme.typography.bodyMedium,
                color = GlacierWhite
            )
            Text(
                text = valueLabel,
                style = MaterialTheme.typography.labelMedium,
                color = SamarkandTeal
            )
        }
        Slider(
            value = value,
            onValueChange = onValueChange,
            valueRange = valueRange,
            steps = steps,
            colors = SliderDefaults.colors(
                thumbColor = SamarkandTeal,
                activeTrackColor = SamarkandTeal,
                inactiveTrackColor = GlassScrimMedium
            )
        )
    }
}

@Composable
private fun CalibrationSwitchRow(
    label: String,
    checked: Boolean,
    onCheckedChange: (Boolean) -> Unit
) {
    Row(
        modifier = Modifier
            .fillMaxWidth()
            .padding(vertical = 2.dp),
        horizontalArrangement = Arrangement.SpaceBetween,
        verticalAlignment = Alignment.CenterVertically
    ) {
        Text(
            text = label,
            style = MaterialTheme.typography.bodyMedium,
            color = GlacierWhite,
            modifier = Modifier.weight(1f)
        )
        Spacer(modifier = Modifier.width(12.dp))
        Switch(
            checked = checked,
            onCheckedChange = onCheckedChange,
            colors = SwitchDefaults.colors(
                checkedThumbColor = ObsidianDeep,
                checkedTrackColor = SamarkandTeal,
                uncheckedThumbColor = GlacierMist,
                uncheckedTrackColor = GlassScrimDark
            )
        )
    }
}

@Composable
fun glassTextFieldColors() = OutlinedTextFieldDefaults.colors(
    focusedTextColor = GlacierWhite,
    unfocusedTextColor = GlacierWhite,
    focusedBorderColor = SamarkandTeal,
    unfocusedBorderColor = GlassHighlightTop.copy(alpha = 0.25f),
    focusedLabelColor = SamarkandTeal,
    unfocusedLabelColor = GlacierMist,
    cursorColor = SamarkandTeal,
    focusedPlaceholderColor = GlacierMist.copy(alpha = 0.6f),
    unfocusedPlaceholderColor = GlacierMist.copy(alpha = 0.6f),
    focusedContainerColor = ObsidianDeep.copy(alpha = 0.55f),
    unfocusedContainerColor = ObsidianDeep.copy(alpha = 0.42f)
)
