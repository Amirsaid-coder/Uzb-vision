package com.example.ui.components

import androidx.compose.animation.animateColorAsState
import androidx.compose.animation.core.Spring
import androidx.compose.animation.core.animateFloatAsState
import androidx.compose.animation.core.spring
import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.BoxScope
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.RowScope
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.Icon
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.material3.minimumInteractiveComponentSize
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.remember
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.blur
import androidx.compose.ui.draw.clip
import androidx.compose.ui.draw.drawBehind
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.Shape
import androidx.compose.ui.graphics.StrokeCap
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.graphics.vector.ImageVector
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.platform.LocalDensity
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.res.painterResource
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.unit.Dp
import androidx.compose.ui.unit.dp
import com.example.R
import com.example.ui.camera.DevicePerformanceProfile
import com.example.ui.theme.AmberGlass
import com.example.ui.theme.GlacierWhite
import com.example.ui.theme.GlassHighlightBottom
import com.example.ui.theme.GlassHighlightMid
import com.example.ui.theme.GlassHighlightTop
import com.example.ui.theme.GlassScrimDark
import com.example.ui.theme.GlassScrimMedium
import com.example.ui.theme.GlassSheenEnd
import com.example.ui.theme.GlassSheenStart
import com.example.ui.theme.ObsidianDeep
import com.example.ui.theme.SamarkandTeal
import com.example.ui.theme.SamarkandTealContainer

private val DefaultGlassBorderBrush = Brush.linearGradient(
    colors = listOf(GlassHighlightTop, GlassHighlightMid, GlassHighlightBottom)
)
private val InactiveGlassBorderBrush = Brush.linearGradient(
    colors = listOf(GlassHighlightTop, GlassHighlightBottom)
)
private val DefaultGlassSheenBrush = Brush.verticalGradient(
    colors = listOf(GlassSheenStart, GlassSheenEnd)
)
private val TopSpecularSheenBrush = Brush.horizontalGradient(
    colors = listOf(Color.Transparent, Color.White.copy(alpha = 0.34f), Color.Transparent)
)
private val HoldRingTrackColor = GlacierWhite.copy(alpha = 0.16f)
private val HoldRingSweepBrush = Brush.sweepGradient(
    colors = listOf(SamarkandTeal, AmberGlass, SamarkandTeal)
)
private val AtmosphereVerticalScrimBrush = Brush.verticalGradient(
    colors = listOf(
        ObsidianDeep.copy(alpha = 0.45f),
        ObsidianDeep.copy(alpha = 0.72f),
        ObsidianDeep.copy(alpha = 0.92f)
    )
)
private val BadgePillShape = RoundedCornerShape(50)
private val PillButtonShape = RoundedCornerShape(24.dp)

/**
 * Primary Liquid Glass frosted container with refracted sheen, subtle dark readability scrim,
 * and specular top-left-to-bottom-right rim highlight.
 */
@Composable
fun LiquidGlassSurface(
    modifier: Modifier = Modifier,
    shape: Shape = RoundedCornerShape(28.dp),
    scrimColor: Color = GlassScrimDark,
    accentGlow: Color? = null,
    borderWidth: Dp = 1.dp,
    contentPadding: PaddingValues = PaddingValues(16.dp),
    content: @Composable BoxScope.() -> Unit
) {
    val borderBrush = if (accentGlow == null) {
        DefaultGlassBorderBrush
    } else {
        remember(accentGlow) {
            Brush.linearGradient(
                colors = listOf(
                    accentGlow.copy(alpha = 0.65f),
                    GlassHighlightMid,
                    GlassHighlightBottom
                )
            )
        }
    }

    Box(
        modifier = modifier
            .clip(shape)
            .background(scrimColor)
            .background(DefaultGlassSheenBrush)
            .border(BorderStroke(borderWidth, borderBrush), shape)
            .drawBehind {
                drawLine(
                    brush = TopSpecularSheenBrush,
                    start = Offset(size.width * 0.12f, 1.5f),
                    end = Offset(size.width * 0.88f, 1.5f),
                    strokeWidth = 2f
                )
            }
            .padding(contentPadding),
        content = content
    )
}

/**
 * Tactile 48dp circular Liquid Glass icon button with active glass state and ripple.
 */
@Composable
fun LiquidGlassIconButton(
    icon: ImageVector,
    contentDescription: String,
    onClick: () -> Unit,
    modifier: Modifier = Modifier,
    active: Boolean = false,
    enabled: Boolean = true,
    activeTint: Color = SamarkandTeal,
    testTag: String? = null
) {
    val bgColor by animateColorAsState(
        targetValue = when {
            !enabled -> GlassScrimMedium.copy(alpha = 0.38f)
            active -> activeTint.copy(alpha = 0.24f)
            else -> GlassScrimMedium
        },
        label = "glass_icon_bg"
    )
    val iconColor by animateColorAsState(
        targetValue = when {
            !enabled -> GlacierWhite.copy(alpha = 0.35f)
            active -> activeTint
            else -> GlacierWhite
        },
        label = "glass_icon_fg"
    )
    val borderBrush = if (active) {
        remember(activeTint) {
            Brush.linearGradient(
                colors = listOf(activeTint.copy(alpha = 0.85f), activeTint.copy(alpha = 0.25f))
            )
        }
    } else {
        InactiveGlassBorderBrush
    }

    Surface(
        onClick = onClick,
        enabled = enabled,
        shape = CircleShape,
        color = bgColor,
        border = BorderStroke(1.dp, borderBrush),
        modifier = modifier
            .minimumInteractiveComponentSize()
            .size(48.dp)
            .then(if (testTag != null) Modifier.testTag(testTag) else Modifier)
    ) {
        Box(contentAlignment = Alignment.Center) {
            Icon(
                imageVector = icon,
                contentDescription = contentDescription,
                tint = iconColor,
                modifier = Modifier.size(22.dp)
            )
        }
    }
}

/**
 * Interactive Liquid Glass pill button with minimum 48dp touch target.
 */
@Composable
fun LiquidGlassPill(
    onClick: () -> Unit,
    modifier: Modifier = Modifier,
    active: Boolean = false,
    enabled: Boolean = true,
    activeColor: Color = SamarkandTeal,
    testTag: String? = null,
    contentPadding: PaddingValues = PaddingValues(horizontal = 16.dp, vertical = 12.dp),
    content: @Composable RowScope.() -> Unit
) {
    val bg by animateColorAsState(
        targetValue = when {
            !enabled -> GlassScrimMedium.copy(alpha = 0.35f)
            active -> activeColor.copy(alpha = 0.24f)
            else -> GlassScrimMedium
        },
        label = "pill_bg"
    )
    val borderBrush = if (active) {
        remember(activeColor) {
            Brush.linearGradient(
                colors = listOf(activeColor.copy(alpha = 0.85f), activeColor.copy(alpha = 0.28f))
            )
        }
    } else {
        InactiveGlassBorderBrush
    }

    Surface(
        onClick = onClick,
        enabled = enabled,
        shape = PillButtonShape,
        color = bg,
        border = BorderStroke(1.dp, borderBrush),
        modifier = modifier
            .minimumInteractiveComponentSize()
            .then(if (testTag != null) Modifier.testTag(testTag) else Modifier)
    ) {
        Row(
            modifier = Modifier.padding(contentPadding),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.Center,
            content = content
        )
    }
}

/**
 * Small status glass badge (non-clickable or clickable).
 */
@Composable
fun LiquidGlassBadge(
    text: String,
    modifier: Modifier = Modifier,
    dotColor: Color? = null,
    accentColor: Color = GlacierWhite,
    onClick: (() -> Unit)? = null
) {
    Row(
        modifier = modifier
            .clip(BadgePillShape)
            .background(GlassScrimMedium)
            .border(
                width = 1.dp,
                brush = InactiveGlassBorderBrush,
                shape = BadgePillShape
            )
            .then(
                if (onClick != null) {
                    Modifier.clickable(role = Role.Button, onClick = onClick)
                } else {
                    Modifier
                }
            )
            .padding(horizontal = 11.dp, vertical = 6.dp),
        verticalAlignment = Alignment.CenterVertically
    ) {
        if (dotColor != null) {
            Box(
                modifier = Modifier
                    .size(7.dp)
                    .clip(CircleShape)
                    .background(dotColor)
            )
            Spacer(modifier = Modifier.width(6.dp))
        }
        Text(
            text = text,
            style = MaterialTheme.typography.labelSmall,
            color = accentColor
        )
    }
}

/**
 * Animated circular hold-progress ring indicating anti-jitter frame accumulation.
 */
@Composable
fun GestureHoldRing(
    progress: Float,
    modifier: Modifier = Modifier,
    size: Dp = 36.dp
) {
    val animatedProgress by animateFloatAsState(
        targetValue = progress.coerceIn(0f, 1f),
        animationSpec = spring(stiffness = Spring.StiffnessMediumLow),
        label = "hold_ring"
    )
    val density = LocalDensity.current
    val strokePx = remember(density) { with(density) { 3.5.dp.toPx() } }
    val ringStroke = remember(strokePx) { Stroke(width = strokePx, cap = StrokeCap.Round) }

    Canvas(modifier = modifier.size(size)) {
        val inset = strokePx / 2f
        val arcSize = Size(this.size.width - strokePx, this.size.height - strokePx)
        drawArc(
            color = HoldRingTrackColor,
            startAngle = 0f,
            sweepAngle = 360f,
            useCenter = false,
            topLeft = Offset(inset, inset),
            size = arcSize,
            style = ringStroke
        )
        if (animatedProgress > 0.01f) {
            drawArc(
                brush = HoldRingSweepBrush,
                startAngle = -90f,
                sweepAngle = 360f * animatedProgress,
                useCenter = false,
                topLeft = Offset(inset, inset),
                size = arcSize,
                style = ringStroke
            )
        }
    }
}

/**
 * Atmospheric Liquid Glass backdrop using the bundled crystal glass ribbon art + adaptive scrim.
 * Gates heavy hardware blur on Android 12+ non-low-RAM tiers so Android 11 and entry devices stay silky smooth.
 */
@Composable
fun LiquidGlassAtmosphereBackground(
    modifier: Modifier = Modifier
) {
    val context = LocalContext.current
    val perfProfile = remember(context) { DevicePerformanceProfile.resolve(context) }

    Box(
        modifier = modifier
            .fillMaxSize()
            .background(ObsidianDeep)
    ) {
        val blurModifier = if (perfProfile.supportsHardwareBlur) {
            Modifier.blur(20.dp)
        } else {
            Modifier
        }
        Image(
            painter = painterResource(id = R.drawable.img_glass_standby_1797330264382),
            contentDescription = stringResource(id = R.string.cd_standby_backdrop),
            contentScale = ContentScale.Crop,
            alpha = 0.42f,
            modifier = Modifier
                .fillMaxSize()
                .then(blurModifier)
        )
        Box(
            modifier = Modifier
                .fillMaxSize()
                .drawBehind {
                    drawCircle(
                        brush = Brush.radialGradient(
                            colors = listOf(
                                SamarkandTealContainer.copy(alpha = 0.32f),
                                Color.Transparent
                            ),
                            center = Offset(size.width * 0.85f, size.height * 0.12f),
                            radius = size.width * 0.75f
                        )
                    )
                    drawCircle(
                        brush = Brush.radialGradient(
                            colors = listOf(
                                AmberGlass.copy(alpha = 0.08f),
                                Color.Transparent
                            ),
                            center = Offset(size.width * 0.15f, size.height * 0.88f),
                            radius = size.width * 0.65f
                        )
                    )
                }
                .background(AtmosphereVerticalScrimBrush)
        )
    }
}
