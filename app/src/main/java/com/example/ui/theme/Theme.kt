package com.example.ui.theme

import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Shapes
import androidx.compose.material3.darkColorScheme
import androidx.compose.runtime.Composable
import androidx.compose.ui.unit.dp

private val ImoSignColorScheme = darkColorScheme(
    primary = SamarkandTeal,
    onPrimary = ObsidianDeep,
    primaryContainer = SamarkandTealContainer,
    onPrimaryContainer = SamarkandTealSoft,
    secondary = AmberGlass,
    onSecondary = ObsidianDeep,
    secondaryContainer = AmberGlassDeep,
    onSecondaryContainer = AmberGlass,
    tertiary = GlacierMist,
    onTertiary = ObsidianDeep,
    background = ObsidianDeep,
    onBackground = GlacierWhite,
    surface = ObsidianSurface,
    onSurface = GlacierWhite,
    surfaceVariant = ObsidianElevated,
    onSurfaceVariant = GlacierMist,
    outline = GlassHighlightMid,
    outlineVariant = GlassHighlightBottom,
    error = CoralGlass,
    onError = ObsidianDeep,
    errorContainer = CoralGlassDeep,
    onErrorContainer = CoralGlass
)

private val ImoSignShapes = Shapes(
    small = RoundedCornerShape(14.dp),
    medium = RoundedCornerShape(22.dp),
    large = RoundedCornerShape(28.dp),
    extraLarge = RoundedCornerShape(34.dp)
)

@Composable
fun ImoSignTheme(
    content: @Composable () -> Unit
) {
    MaterialTheme(
        colorScheme = ImoSignColorScheme,
        typography = Typography,
        shapes = ImoSignShapes,
        content = content
    )
}
