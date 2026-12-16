package com.example.ui.screens

import androidx.activity.compose.BackHandler
import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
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
import androidx.compose.material.icons.rounded.Add
import androidx.compose.material.icons.rounded.CheckCircle
import androidx.compose.material.icons.rounded.Close
import androidx.compose.material.icons.rounded.DeleteOutline
import androidx.compose.material.icons.rounded.FileDownload
import androidx.compose.material.icons.rounded.FiberManualRecord
import androidx.compose.material.icons.rounded.Search
import androidx.compose.material.icons.rounded.Stop
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Scaffold
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.compose.ui.window.Dialog
import com.example.R
import com.example.data.GestureSampleEntity
import com.example.ml.CalibrationConfig
import com.example.ml.GestureCategory
import com.example.ml.HolisticFrame
import com.example.ml.TrackerStatus
import com.example.ml.UzslGesture
import com.example.ui.camera.CameraHandPreview
import com.example.ui.components.LiquidGlassAtmosphereBackground
import com.example.ui.components.LiquidGlassBadge
import com.example.ui.components.LiquidGlassIconButton
import com.example.ui.components.LiquidGlassPill
import com.example.ui.components.LiquidGlassSurface
import com.example.ui.theme.AmberGlass
import com.example.ui.theme.CoralGlass
import com.example.ui.theme.GlacierMist
import com.example.ui.theme.GlacierWhite
import com.example.ui.theme.GlassHighlightBottom
import com.example.ui.theme.GlassScrimDark
import com.example.ui.theme.ObsidianDeep
import com.example.ui.theme.ObsidianElevated
import com.example.ui.theme.ObsidianSurface
import com.example.ui.theme.SamarkandTeal
import com.example.ui.theme.SamarkandTealContainer
import com.example.viewmodel.TrainerUiState
import com.example.viewmodel.TranslateUiState
import kotlinx.coroutines.flow.StateFlow

@Composable
fun TrainerScreen(
    translateState: TranslateUiState,
    trainerState: TrainerUiState,
    liveHolisticFrame: StateFlow<HolisticFrame?>,
    hasCameraPermission: Boolean,
    onHolisticFrame: (HolisticFrame) -> Unit,
    onTrackerStatusChanged: (TrackerStatus, String?) -> Unit,
    onNavigateBack: () -> Unit,
    onSearchChanged: (String) -> Unit,
    onCategorySelected: (GestureCategory) -> Unit,
    onSelectGesture: (UzslGesture) -> Unit,
    onStartRecording: () -> Unit,
    onCancelRecording: () -> Unit,
    onCreateCustomGesture: (uzbekText: String, russianHint: String, category: GestureCategory) -> Unit,
    onDeleteSample: (Long) -> Unit,
    onExportDataset: () -> Unit
) {
    var activeTab by remember { mutableIntStateOf(0) }
    var showNewGestureDialog by remember { mutableStateOf(false) }

    BackHandler(enabled = trainerState.isRecording) {
        onCancelRecording()
    }

    DisposableEffect(Unit) {
        onDispose {
            onCancelRecording()
        }
    }

    Scaffold(
        containerColor = ObsidianDeep,
        contentWindowInsets = WindowInsets(0, 0, 0, 0)
    ) { _ ->
        Box(modifier = Modifier.fillMaxSize()) {
            LiquidGlassAtmosphereBackground(modifier = Modifier.fillMaxSize())

            Column(
                modifier = Modifier
                    .fillMaxSize()
                    .statusBarsPadding()
                    .navigationBarsPadding()
                    .padding(horizontal = 16.dp, vertical = 12.dp),
                horizontalAlignment = Alignment.CenterHorizontally,
                verticalArrangement = Arrangement.spacedBy(12.dp)
            ) {
                // Header
                Row(
                    modifier = Modifier
                        .fillMaxWidth()
                        .widthIn(max = 640.dp),
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.spacedBy(10.dp)
                ) {
                    LiquidGlassIconButton(
                        icon = Icons.AutoMirrored.Rounded.ArrowBack,
                        contentDescription = stringResource(R.string.cd_navigate_back),
                        onClick = onNavigateBack,
                        testTag = "trainer_back_button"
                    )
                    Column(modifier = Modifier.weight(1f)) {
                        Text(
                            text = stringResource(R.string.trainer_title),
                            style = MaterialTheme.typography.titleLarge,
                            color = GlacierWhite
                        )
                        Text(
                            text = "${translateState.lexiconSize} классов · ${translateState.neuralBackendName}",
                            style = MaterialTheme.typography.labelSmall,
                            color = SamarkandTeal,
                            maxLines = 1,
                            overflow = TextOverflow.Ellipsis
                        )
                    }
                    LiquidGlassIconButton(
                        icon = Icons.Rounded.Add,
                        contentDescription = stringResource(R.string.trainer_add_custom),
                        onClick = { showNewGestureDialog = true },
                        active = true,
                        testTag = "trainer_add_custom_button"
                    )
                    LiquidGlassIconButton(
                        icon = Icons.Rounded.FileDownload,
                        contentDescription = stringResource(R.string.trainer_export_json),
                        onClick = onExportDataset,
                        enabled = trainerState.recordedSamples.isNotEmpty(),
                        testTag = "trainer_export_button"
                    )
                }

                // Live Recording Camera Card + 32-frame Capture Controls
                LiquidGlassSurface(
                    modifier = Modifier
                        .fillMaxWidth()
                        .widthIn(max = 640.dp),
                    shape = RoundedCornerShape(26.dp),
                    scrimColor = GlassScrimDark,
                    accentGlow = if (trainerState.isRecording) CoralGlass else SamarkandTeal,
                    contentPadding = PaddingValues(12.dp)
                ) {
                    Column(verticalArrangement = Arrangement.spacedBy(10.dp)) {
                        Box(
                            modifier = Modifier
                                .fillMaxWidth()
                                .height(168.dp)
                                .clip(RoundedCornerShape(18.dp))
                                .background(ObsidianDeep),
                            contentAlignment = Alignment.Center
                        ) {
                            if (hasCameraPermission) {
                                CameraHandPreview(
                                    useFrontCamera = translateState.useFrontCamera,
                                    calibration = translateState.calibration,
                                    holisticFrameFlow = liveHolisticFrame,
                                    holdProgress = if (trainerState.isRecording) {
                                        trainerState.recordedFrameCount.toFloat() / trainerState.targetFrameCount
                                    } else 0f,
                                    onHolisticFrame = onHolisticFrame,
                                    onTrackerStatusChanged = onTrackerStatusChanged,
                                    modifier = Modifier.fillMaxSize()
                                )
                            } else {
                                Text(
                                    text = stringResource(R.string.trainer_camera_needed),
                                    style = MaterialTheme.typography.bodyMedium,
                                    color = GlacierMist
                                )
                            }

                            Row(
                                modifier = Modifier
                                    .align(Alignment.TopStart)
                                    .padding(8.dp),
                                horizontalArrangement = Arrangement.spacedBy(6.dp)
                            ) {
                                val handCount = translateState.activeHandCount
                                LiquidGlassBadge(
                                    text = if (handCount > 0) "Рук в кадре: $handCount" else "Покажите руки",
                                    dotColor = if (handCount > 0) SamarkandTeal else AmberGlass,
                                    accentColor = GlacierWhite
                                )
                            }
                        }

                        // Target gesture & Record button
                        Row(
                            modifier = Modifier.fillMaxWidth(),
                            verticalAlignment = Alignment.CenterVertically,
                            horizontalArrangement = Arrangement.SpaceBetween
                        ) {
                            Column(modifier = Modifier.weight(1f)) {
                                val target = trainerState.targetGesture
                                Text(
                                    text = target?.uzbekText ?: stringResource(R.string.trainer_select_prompt),
                                    style = MaterialTheme.typography.titleMedium,
                                    color = GlacierWhite,
                                    maxLines = 1,
                                    overflow = TextOverflow.Ellipsis
                                )
                                Text(
                                    text = if (target != null) {
                                        "#${target.classId} · ${target.russianHint}"
                                    } else {
                                        "Выберите класс ниже"
                                    },
                                    style = MaterialTheme.typography.bodySmall,
                                    color = GlacierMist,
                                    maxLines = 1,
                                    overflow = TextOverflow.Ellipsis
                                )
                            }
                            Spacer(modifier = Modifier.width(8.dp))
                            if (trainerState.isRecording) {
                                Button(
                                    onClick = onCancelRecording,
                                    shape = RoundedCornerShape(20.dp),
                                    colors = ButtonDefaults.buttonColors(
                                        containerColor = CoralGlass,
                                        contentColor = ObsidianDeep
                                    ),
                                    modifier = Modifier.testTag("trainer_stop_record")
                                ) {
                                    Icon(Icons.Rounded.Stop, contentDescription = null, modifier = Modifier.size(18.dp))
                                    Spacer(modifier = Modifier.width(6.dp))
                                    Text("${trainerState.recordedFrameCount}/${trainerState.targetFrameCount}")
                                }
                            } else {
                                Button(
                                    onClick = onStartRecording,
                                    enabled = trainerState.targetGesture != null && hasCameraPermission,
                                    shape = RoundedCornerShape(20.dp),
                                    colors = ButtonDefaults.buttonColors(
                                        containerColor = SamarkandTeal,
                                        contentColor = ObsidianDeep
                                    ),
                                    modifier = Modifier.testTag("trainer_start_record")
                                ) {
                                    Icon(
                                        Icons.Rounded.FiberManualRecord,
                                        contentDescription = null,
                                        modifier = Modifier.size(16.dp)
                                    )
                                    Spacer(modifier = Modifier.width(6.dp))
                                    Text(stringResource(R.string.trainer_record_32))
                                }
                            }
                        }

                        if (trainerState.isRecording) {
                            LinearProgressIndicator(
                                progress = {
                                    (trainerState.recordedFrameCount.toFloat() / trainerState.targetFrameCount)
                                        .coerceIn(0f, 1f)
                                },
                                color = CoralGlass,
                                trackColor = ObsidianElevated,
                                modifier = Modifier
                                    .fillMaxWidth()
                                    .height(6.dp)
                                    .clip(RoundedCornerShape(3.dp))
                            )
                        }

                        trainerState.statusMessage?.let { msg ->
                            Text(
                                text = msg,
                                style = MaterialTheme.typography.labelMedium,
                                color = SamarkandTeal
                            )
                        }
                    }
                }

                // Tab Switcher: 1024+ Lexicon vs Recorded Dataset
                Row(
                    modifier = Modifier
                        .fillMaxWidth()
                        .widthIn(max = 640.dp)
                        .clip(RoundedCornerShape(20.dp))
                        .background(ObsidianSurface.copy(alpha = 0.85f))
                        .padding(4.dp),
                    horizontalArrangement = Arrangement.spacedBy(6.dp)
                ) {
                    TrainerTabPill(
                        title = "Словарь (${translateState.lexiconSize})",
                        selected = activeTab == 0,
                        onClick = { activeTab = 0 },
                        modifier = Modifier.weight(1f)
                    )
                    TrainerTabPill(
                        title = "Записано (${trainerState.recordedSamples.size})",
                        selected = activeTab == 1,
                        onClick = { activeTab = 1 },
                        modifier = Modifier.weight(1f)
                    )
                }

                if (activeTab == 0) {
                    // Search + Category Filter
                    Column(
                        modifier = Modifier
                            .fillMaxWidth()
                            .widthIn(max = 640.dp),
                        verticalArrangement = Arrangement.spacedBy(8.dp)
                    ) {
                        OutlinedTextField(
                            value = trainerState.searchQuery,
                            onValueChange = onSearchChanged,
                            placeholder = { Text(stringResource(R.string.trainer_search_hint)) },
                            leadingIcon = { Icon(Icons.Rounded.Search, contentDescription = null, tint = GlacierMist) },
                            trailingIcon = {
                                if (trainerState.searchQuery.isNotEmpty()) {
                                    IconButton(onClick = { onSearchChanged("") }) {
                                        Icon(Icons.Rounded.Close, contentDescription = null, tint = GlacierMist)
                                    }
                                }
                            },
                            singleLine = true,
                            shape = RoundedCornerShape(20.dp),
                            colors = glassTextFieldColors(),
                            modifier = Modifier
                                .fillMaxWidth()
                                .testTag("trainer_search_input")
                        )

                        LazyRow(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                            items(GestureCategory.entries) { category ->
                                val selected = trainerState.selectedCategory == category
                                LiquidGlassPill(
                                    onClick = { onCategorySelected(category) },
                                    active = selected,
                                    contentPadding = PaddingValues(horizontal = 12.dp, vertical = 8.dp)
                                ) {
                                    Text(
                                        text = category.titleRu,
                                        style = MaterialTheme.typography.labelLarge,
                                        color = if (selected) SamarkandTeal else GlacierWhite
                                    )
                                }
                            }
                        }
                    }

                    LazyColumn(
                        modifier = Modifier
                            .weight(1f)
                            .fillMaxWidth()
                            .widthIn(max = 640.dp),
                        verticalArrangement = Arrangement.spacedBy(8.dp),
                        contentPadding = PaddingValues(bottom = 18.dp)
                    ) {
                        items(trainerState.filteredLexicon, key = { it.classId }) { gesture ->
                            val isSelected = trainerState.targetGesture?.classId == gesture.classId
                            Surface(
                                shape = RoundedCornerShape(18.dp),
                                color = if (isSelected) SamarkandTealContainer.copy(alpha = 0.72f)
                                else ObsidianSurface.copy(alpha = 0.78f),
                                border = BorderStroke(
                                    1.dp,
                                    if (isSelected) SamarkandTeal else GlassHighlightBottom
                                ),
                                modifier = Modifier
                                    .fillMaxWidth()
                                    .clickable { onSelectGesture(gesture) }
                            ) {
                                Row(
                                    modifier = Modifier
                                        .fillMaxWidth()
                                        .padding(horizontal = 14.dp, vertical = 11.dp),
                                    verticalAlignment = Alignment.CenterVertically,
                                    horizontalArrangement = Arrangement.SpaceBetween
                                ) {
                                    Column(modifier = Modifier.weight(1f)) {
                                        Row(
                                            verticalAlignment = Alignment.CenterVertically,
                                            horizontalArrangement = Arrangement.spacedBy(6.dp)
                                        ) {
                                            Text(
                                                text = gesture.uzbekText,
                                                style = MaterialTheme.typography.titleSmall,
                                                color = GlacierWhite
                                            )
                                            if (gesture.isLiveReady) {
                                                LiquidGlassBadge(
                                                    text = "Камера",
                                                    dotColor = SamarkandTeal,
                                                    accentColor = SamarkandTeal
                                                )
                                            }
                                        }
                                        val sectionSuffix = gesture.imoSection.takeIf { it.isNotBlank() }
                                            ?: gesture.category.titleRu
                                        Text(
                                            text = "#${gesture.classId} · ${gesture.russianHint} · $sectionSuffix",
                                            style = MaterialTheme.typography.bodySmall,
                                            color = GlacierMist,
                                            maxLines = 1,
                                            overflow = TextOverflow.Ellipsis
                                        )
                                    }
                                    if (isSelected) {
                                        Icon(
                                            imageVector = Icons.Rounded.CheckCircle,
                                            contentDescription = null,
                                            tint = SamarkandTeal
                                        )
                                    }
                                }
                            }
                        }
                    }
                } else {
                    LazyColumn(
                        modifier = Modifier
                            .weight(1f)
                            .fillMaxWidth()
                            .widthIn(max = 640.dp),
                        verticalArrangement = Arrangement.spacedBy(8.dp),
                        contentPadding = PaddingValues(bottom = 18.dp)
                    ) {
                        if (trainerState.recordedSamples.isEmpty()) {
                            item {
                                LiquidGlassSurface(
                                    modifier = Modifier.fillMaxWidth(),
                                    shape = RoundedCornerShape(22.dp),
                                    contentPadding = PaddingValues(20.dp)
                                ) {
                                    Text(
                                        text = stringResource(R.string.trainer_empty_recorded),
                                        style = MaterialTheme.typography.bodyMedium,
                                        color = GlacierMist
                                    )
                                }
                            }
                        } else {
                            items(trainerState.recordedSamples, key = { it.id }) { sample: GestureSampleEntity ->
                                Surface(
                                    shape = RoundedCornerShape(18.dp),
                                    color = ObsidianSurface.copy(alpha = 0.8f),
                                    border = BorderStroke(1.dp, GlassHighlightBottom),
                                    modifier = Modifier.fillMaxWidth()
                                ) {
                                    Row(
                                        modifier = Modifier
                                            .fillMaxWidth()
                                            .padding(horizontal = 14.dp, vertical = 11.dp),
                                        verticalAlignment = Alignment.CenterVertically,
                                        horizontalArrangement = Arrangement.SpaceBetween
                                    ) {
                                        Column(modifier = Modifier.weight(1f)) {
                                            Text(
                                                text = sample.uzbekText,
                                                style = MaterialTheme.typography.titleSmall,
                                                color = GlacierWhite
                                            )
                                            Text(
                                                text = "Класс #${sample.classId} · ${sample.russianHint} · 32×166",
                                                style = MaterialTheme.typography.labelSmall,
                                                color = SamarkandTeal
                                            )
                                        }
                                        IconButton(onClick = { onDeleteSample(sample.id) }) {
                                            Icon(
                                                imageVector = Icons.Rounded.DeleteOutline,
                                                contentDescription = stringResource(R.string.cd_delete_note),
                                                tint = CoralGlass
                                            )
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    if (showNewGestureDialog) {
        CreateCustomGestureDialog(
            onDismiss = { showNewGestureDialog = false },
            onCreate = { uz, ru, cat ->
                onCreateCustomGesture(uz, ru, cat)
                showNewGestureDialog = false
            }
        )
    }
}

@Composable
private fun TrainerTabPill(
    title: String,
    selected: Boolean,
    onClick: () -> Unit,
    modifier: Modifier = Modifier
) {
    Surface(
        onClick = onClick,
        shape = RoundedCornerShape(16.dp),
        color = if (selected) SamarkandTealContainer else Color.Transparent,
        border = if (selected) BorderStroke(1.dp, SamarkandTeal.copy(alpha = 0.65f)) else null,
        modifier = modifier.height(42.dp)
    ) {
        Box(contentAlignment = Alignment.Center) {
            Text(
                text = title,
                style = MaterialTheme.typography.labelLarge,
                color = if (selected) SamarkandTeal else GlacierMist
            )
        }
    }
}

@Composable
private fun CreateCustomGestureDialog(
    onDismiss: () -> Unit,
    onCreate: (uzbekText: String, russianHint: String, category: GestureCategory) -> Unit
) {
    var uzText by remember { mutableStateOf("") }
    var ruHint by remember { mutableStateOf("") }
    var selectedCat by remember { mutableStateOf(GestureCategory.EVERYDAY) }

    Dialog(onDismissRequest = onDismiss) {
        LiquidGlassSurface(
            modifier = Modifier.fillMaxWidth(),
            shape = RoundedCornerShape(28.dp),
            scrimColor = ObsidianSurface.copy(alpha = 0.95f),
            contentPadding = PaddingValues(20.dp)
        ) {
            Column(verticalArrangement = Arrangement.spacedBy(12.dp)) {
                Text(
                    text = stringResource(R.string.trainer_add_custom),
                    style = MaterialTheme.typography.titleLarge,
                    color = GlacierWhite
                )
                OutlinedTextField(
                    value = uzText,
                    onValueChange = { uzText = it },
                    label = { Text("Фраза на узбекском (UzSL)") },
                    singleLine = true,
                    shape = RoundedCornerShape(16.dp),
                    colors = glassTextFieldColors(),
                    modifier = Modifier.fillMaxWidth()
                )
                OutlinedTextField(
                    value = ruHint,
                    onValueChange = { ruHint = it },
                    label = { Text("Перевод / подсказка (рус.)") },
                    singleLine = true,
                    shape = RoundedCornerShape(16.dp),
                    colors = glassTextFieldColors(),
                    modifier = Modifier.fillMaxWidth()
                )
                LazyRow(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                    items(GestureCategory.lexiconCategories) { cat ->
                        LiquidGlassPill(
                            onClick = { selectedCat = cat },
                            active = selectedCat == cat,
                            contentPadding = PaddingValues(horizontal = 12.dp, vertical = 8.dp)
                        ) {
                            Text(
                                text = cat.titleRu,
                                style = MaterialTheme.typography.labelLarge,
                                color = if (selectedCat == cat) SamarkandTeal else GlacierWhite
                            )
                        }
                    }
                }
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.End
                ) {
                    TextButton(onClick = onDismiss) {
                        Text(stringResource(R.string.btn_cancel), color = GlacierMist)
                    }
                    Spacer(modifier = Modifier.width(8.dp))
                    Button(
                        onClick = { onCreate(uzText, ruHint, selectedCat) },
                        enabled = uzText.isNotBlank(),
                        shape = RoundedCornerShape(18.dp),
                        colors = ButtonDefaults.buttonColors(
                            containerColor = SamarkandTeal,
                            contentColor = ObsidianDeep
                        )
                    ) {
                        Text(stringResource(R.string.btn_save))
                    }
                }
            }
        }
    }
}
