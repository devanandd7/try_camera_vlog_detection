package com.primadex.blogcamera.ui

import android.graphics.RectF
import android.util.Size
import android.widget.Toast
import androidx.camera.core.CameraSelector
import androidx.camera.core.ConcurrentCamera
import androidx.camera.core.FocusMeteringAction
import androidx.camera.core.Preview
import androidx.camera.core.UseCaseGroup
import androidx.camera.core.resolutionselector.AspectRatioStrategy
import androidx.camera.core.resolutionselector.ResolutionSelector
import androidx.camera.core.resolutionselector.ResolutionStrategy
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.camera.view.PreviewView
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.gestures.detectDragGestures
import androidx.compose.foundation.gestures.detectTapGestures
import androidx.compose.foundation.gestures.detectTransformGestures
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.aspectRatio
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxHeight
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.offset
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.rememberUpdatedState
import androidx.compose.runtime.setValue
import androidx.compose.runtime.SideEffect
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.layout.onSizeChanged
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.platform.LocalDensity
import androidx.compose.ui.platform.LocalLifecycleOwner
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.unit.IntOffset
import androidx.compose.ui.unit.IntSize
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.compose.ui.viewinterop.AndroidView
import androidx.core.content.ContextCompat
import com.primadex.blogcamera.camera.CameraCapabilities
import com.primadex.blogcamera.camera.CollageComposer
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import kotlin.math.roundToInt

enum class LayoutMode(val label: String) {
    SPLIT_70_30("70 | 30"),
    SPLIT_30_70("30 | 70"),
    OVERLAY("PiP")
}

private sealed interface SupportState {
    data object Checking : SupportState
    data object Concurrent : SupportState
    data object SingleCamera : SupportState
    data class Error(val message: String) : SupportState
}

private enum class CaptureState {
    Idle, Saving, Saved, Error
}

private class CameraSession(
    val backPreview: Preview,
    val frontPreview: Preview?
)

private const val OVERLAY_WIDTH_FRACTION = 0.30f
private const val OVERLAY_ASPECT = 4f / 3f // portrait-ish card (3:4)

@Composable
fun DualCameraScreen() {
    val context = LocalContext.current
    val lifecycleOwner = LocalLifecycleOwner.current
    val density = LocalDensity.current
    val scope = rememberCoroutineScope()

    // Phase 4: TextureView (COMPATIBLE) is required so PreviewView.bitmap works.
    val backPreviewView = remember {
        PreviewView(context).apply {
            implementationMode = PreviewView.ImplementationMode.COMPATIBLE
            scaleType = PreviewView.ScaleType.FILL_CENTER
        }
    }
    val frontPreviewView = remember {
        PreviewView(context).apply {
            implementationMode = PreviewView.ImplementationMode.COMPATIBLE
            scaleType = PreviewView.ScaleType.FILL_CENTER
        }
    }

    var provider by remember { mutableStateOf<ProcessCameraProvider?>(null) }
    var supportState by remember { mutableStateOf<SupportState>(SupportState.Checking) }

    var layoutMode by remember { mutableStateOf(LayoutMode.SPLIT_70_30) }
    var isSwapped by remember { mutableStateOf(false) }
    var useFrontCamera by remember { mutableStateOf(false) }
    var overlayOffset by remember { mutableStateOf(Offset.Zero) }
    var overlayInitialized by remember { mutableStateOf(false) }
    var containerSize by remember { mutableStateOf(IntSize.Zero) }
    var captureState by remember { mutableStateOf(CaptureState.Idle) }
    var session by remember { mutableStateOf<CameraSession?>(null) }

    val cornerRadiusPx = with(density) { 20.dp.toPx() }

    // ---------------------------------------------------------------------
    // Phase 1: initialise the camera provider + detect concurrent support.
    // ---------------------------------------------------------------------
    DisposableEffect(context) {
        val future = ProcessCameraProvider.getInstance(context)
        future.addListener({
            try {
                val p = future.get()
                provider = p

                // Authoritative check: CameraX exposes the exact camera combinations
                // that can be opened together. Look for a front + back pair.
                supportState = if (CameraCapabilities.findFrontBackConcurrentPair(p) != null) {
                    SupportState.Concurrent
                } else {
                    SupportState.SingleCamera
                }
            } catch (e: Exception) {
                supportState = SupportState.Error(e.message ?: "Camera initialisation failed")
            }
        }, ContextCompat.getMainExecutor(context))

        onDispose { }
    }

    // ---------------------------------------------------------------------
    // Phase 2/3: bind cameras. Concurrent -> two Preview use cases.
    // Fallback -> single back camera (no crash).
    // ---------------------------------------------------------------------
    DisposableEffect(provider, supportState, lifecycleOwner, useFrontCamera) {
        val p = provider ?: return@DisposableEffect onDispose { }
        if (supportState != SupportState.Concurrent && supportState != SupportState.SingleCamera) {
            return@DisposableEffect onDispose { }
        }

        // Native 4:3 preview capped around 1080p (1440x1080) for thermal/smoothness.
        val resolutionSelector = ResolutionSelector.Builder()
            .setAspectRatioStrategy(AspectRatioStrategy.RATIO_4_3_FALLBACK_AUTO_STRATEGY)
            .setResolutionStrategy(
                ResolutionStrategy(Size(1440, 1080), ResolutionStrategy.FALLBACK_RULE_CLOSEST_LOWER_THEN_HIGHER)
            )
            .build()

        val backPreview = Preview.Builder().setResolutionSelector(resolutionSelector).build()
        val frontPreview = Preview.Builder().setResolutionSelector(resolutionSelector).build()
        backPreview.setSurfaceProvider(backPreviewView.surfaceProvider)
        frontPreview.setSurfaceProvider(frontPreviewView.surfaceProvider)

        if (supportState == SupportState.Concurrent) {
            val pair = CameraCapabilities.findFrontBackConcurrentPair(p)
            if (pair != null) {
                val backGroup = UseCaseGroup.Builder().addUseCase(backPreview).build()
                val frontGroup = UseCaseGroup.Builder().addUseCase(frontPreview).build()
                p.bindToLifecycle(
                    listOf(
                        ConcurrentCamera.SingleCameraConfig(pair.backSelector, backGroup, lifecycleOwner),
                        ConcurrentCamera.SingleCameraConfig(pair.frontSelector, frontGroup, lifecycleOwner)
                    )
                )
                session = CameraSession(backPreview, frontPreview)
            } else {
                supportState = SupportState.Error("Concurrent camera pair disappeared")
            }
        } else {
            val facing = if (useFrontCamera) CameraSelector.LENS_FACING_FRONT else CameraSelector.LENS_FACING_BACK
            val camera = p.availableCameraInfos.firstOrNull { it.lensFacing == facing }
                ?: p.availableCameraInfos.firstOrNull()
            val cameraSelector = camera?.cameraSelector
            if (cameraSelector != null) {
                p.bindToLifecycle(lifecycleOwner, cameraSelector, backPreview)
                session = CameraSession(backPreview, null)
            } else {
                supportState = SupportState.Error("No camera found on this device")
            }
        }

        onDispose {
            p.unbindAll()
            session = null
        }
    }

    // Initial placement of the draggable PiP card, once the container is measured.
    LaunchedEffect(containerSize) {
        if (!overlayInitialized && containerSize.width > 0 && containerSize.height > 0) {
            val cardW = containerSize.width * OVERLAY_WIDTH_FRACTION
            val cardH = cardW * OVERLAY_ASPECT
            val marginPx = with(density) { 16.dp.toPx() }
            val bottomPx = with(density) { 200.dp.toPx() }
            overlayOffset = Offset(
                (containerSize.width - cardW - marginPx).coerceAtLeast(0f),
                (containerSize.height - cardH - bottomPx).coerceAtLeast(0f)
            )
            overlayInitialized = true
        }
    }

    // Native camera feel: single mode shows the full 4:3 frame (no zoom/crop);
    // dual split/overlay fill their slots.
    SideEffect {
        val scale = if (supportState == SupportState.SingleCamera) {
            PreviewView.ScaleType.FIT_CENTER
        } else {
            PreviewView.ScaleType.FILL_CENTER
        }
        backPreviewView.scaleType = scale
        frontPreviewView.scaleType = scale
    }

    // ---------------------------------------------------------------------
    // UI
    // ---------------------------------------------------------------------
    Box(
        modifier = Modifier
            .fillMaxSize()
            .background(Color.Black)
            .onSizeChanged { containerSize = it }
    ) {
        val currentSupport = supportState
        when (currentSupport) {
            SupportState.Checking -> CenterMessage("Checking camera support…")

            SupportState.SingleCamera -> {
                AndroidView(
                    factory = { backPreviewView },
                    modifier = Modifier
                        .align(Alignment.Center)
                        .fillMaxWidth()
                        .aspectRatio(3f / 4f)
                        .cameraGestures(backPreviewView, session?.backPreview)
                )
                StatusBanner(
                    "Single camera — ${if (useFrontCamera) "Front" else "Rear"}",
                    Modifier.align(Alignment.TopCenter)
                )
            }

            is SupportState.Error -> CenterMessage(currentSupport.message)

            SupportState.Concurrent -> {
                val cardW = (containerSize.width * OVERLAY_WIDTH_FRACTION).takeIf { it > 0f }
                    ?: (0.30f * 1000f)
                val cardH = cardW * OVERLAY_ASPECT
                val overlayW = with(density) { cardW.toDp() }
                val overlayH = with(density) { cardH.toDp() }
                val overlayX = overlayOffset.x.roundToInt()
                val overlayY = overlayOffset.y.roundToInt()

                val dragBounds by rememberUpdatedState(
                    DragBounds(
                        maxX = (containerSize.width - cardW).coerceAtLeast(0f),
                        maxY = (containerSize.height - cardH).coerceAtLeast(0f)
                    )
                )

                // Slot A (dominant) and Slot B (minor). Swapping only flips which
                // camera occupies each slot — the previews stay bound, so it is instant.
                val backModifier: Modifier
                val frontModifier: Modifier
                when (layoutMode) {
                    LayoutMode.SPLIT_70_30 -> {
                        backModifier = if (!isSwapped) {
                            Modifier.fillMaxHeight().fillMaxWidth(0.70f).align(Alignment.CenterStart)
                        } else {
                            Modifier.fillMaxHeight().fillMaxWidth(0.30f).align(Alignment.CenterEnd)
                        }
                        frontModifier = if (!isSwapped) {
                            Modifier.fillMaxHeight().fillMaxWidth(0.30f).align(Alignment.CenterEnd)
                        } else {
                            Modifier.fillMaxHeight().fillMaxWidth(0.70f).align(Alignment.CenterStart)
                        }
                    }
                    LayoutMode.SPLIT_30_70 -> {
                        backModifier = if (!isSwapped) {
                            Modifier.fillMaxHeight().fillMaxWidth(0.30f).align(Alignment.CenterStart)
                        } else {
                            Modifier.fillMaxHeight().fillMaxWidth(0.70f).align(Alignment.CenterEnd)
                        }
                        frontModifier = if (!isSwapped) {
                            Modifier.fillMaxHeight().fillMaxWidth(0.70f).align(Alignment.CenterEnd)
                        } else {
                            Modifier.fillMaxHeight().fillMaxWidth(0.30f).align(Alignment.CenterStart)
                        }
                    }
                    LayoutMode.OVERLAY -> {
                        val cardModifier = Modifier
                            .width(overlayW)
                            .height(overlayH)
                            .offset { IntOffset(overlayX, overlayY) }
                            .clip(RoundedCornerShape(20.dp))
                            .border(2.dp, Color.White.copy(alpha = 0.9f), RoundedCornerShape(20.dp))
                            .pointerInput(Unit) {
                                detectDragGestures { change, dragAmount ->
                                    change.consume()
                                    val bounds = dragBounds
                                    overlayOffset = Offset(
                                        (overlayOffset.x + dragAmount.x).coerceIn(0f, bounds.maxX),
                                        (overlayOffset.y + dragAmount.y).coerceIn(0f, bounds.maxY)
                                    )
                                }
                            }
                        backModifier = if (!isSwapped) Modifier.fillMaxSize() else cardModifier
                        frontModifier = if (!isSwapped) cardModifier else Modifier.fillMaxSize()
                    }
                }

                AndroidView(factory = { backPreviewView }, modifier = backModifier)
                AndroidView(factory = { frontPreviewView }, modifier = frontModifier)

                StatusBanner(
                    text = "Front + back live" + if (layoutMode == LayoutMode.OVERLAY) " — drag the card" else "",
                    modifier = Modifier.align(Alignment.TopCenter)
                )
            }
        }

        CameraControls(
            layoutMode = layoutMode,
            isSwapped = isSwapped,
            useFrontCamera = useFrontCamera,
            captureState = captureState,
            concurrentActive = supportState == SupportState.Concurrent,
            onCycleLayout = {
                layoutMode = when (layoutMode) {
                    LayoutMode.SPLIT_70_30 -> LayoutMode.SPLIT_30_70
                    LayoutMode.SPLIT_30_70 -> LayoutMode.OVERLAY
                    LayoutMode.OVERLAY -> LayoutMode.SPLIT_70_30
                }
            },
            onSwap = { isSwapped = !isSwapped },
            onFlip = { useFrontCamera = !useFrontCamera },
            onCapture = {
                if (captureState == CaptureState.Saving) return@CameraControls
                if (containerSize.width <= 0 || containerSize.height <= 0) return@CameraControls
                captureState = CaptureState.Saving
                scope.launch {
                    captureState = try {
                        captureCollage(
                            mode = layoutMode,
                            swapped = isSwapped,
                            overlayOffset = overlayOffset,
                            cornerRadiusPx = cornerRadiusPx,
                            containerSize = containerSize,
                            backView = backPreviewView,
                            frontView = frontPreviewView,
                            isConcurrent = supportState == SupportState.Concurrent
                        )
                    } catch (e: Exception) {
                        CaptureState.Error
                    }
                }
            },
            modifier = Modifier.align(Alignment.BottomCenter)
        )
    }

    // Toast feedback after a save completes.
    LaunchedEffect(captureState) {
        when (captureState) {
            CaptureState.Saved -> {
                Toast.makeText(context, "Collage saved to Pictures/BlogCamera", Toast.LENGTH_SHORT).show()
                captureState = CaptureState.Idle
            }
            CaptureState.Error -> {
                Toast.makeText(context, "Capture failed — try again", Toast.LENGTH_SHORT).show()
                captureState = CaptureState.Idle
            }
            else -> Unit
        }
    }
}

private data class DragBounds(val maxX: Float, val maxY: Float)

/** Native tap-to-focus + pinch-to-zoom gestures. */
private fun Modifier.cameraGestures(previewView: PreviewView, preview: Preview?): Modifier {
    if (preview == null) return this
    return this
        .pointerInput(preview) {
            detectTapGestures { offset ->
                val camera = preview.camera ?: return@detectTapGestures
                val point = previewView.meteringPointFactory.createPoint(offset.x, offset.y)
                val action = FocusMeteringAction.Builder(
                    point,
                    FocusMeteringAction.FLAG_AF or FocusMeteringAction.FLAG_AE
                ).build()
                camera.cameraControl.startFocusAndMetering(action)
            }
        }
        .pointerInput(preview) {
            detectTransformGestures { _, _, zoom, _ ->
                val camera = preview.camera ?: return@detectTransformGestures
                val state = camera.cameraInfo.zoomState.value ?: return@detectTransformGestures
                val newRatio = (state.zoomRatio * zoom).coerceIn(state.minZoomRatio, state.maxZoomRatio)
                camera.cameraControl.setZoomRatio(newRatio)
            }
        }
}

@Composable
private fun CenterMessage(message: String) {
    Box(modifier = Modifier.fillMaxSize(), contentAlignment = Alignment.Center) {
        Text(
            text = message,
            color = Color.White,
            style = MaterialTheme.typography.bodyLarge,
            textAlign = TextAlign.Center,
            modifier = Modifier.padding(24.dp)
        )
    }
}

@Composable
private fun StatusBanner(text: String, modifier: Modifier = Modifier) {
    Text(
        text = text,
        color = Color.White,
        fontSize = 13.sp,
        modifier = modifier
            .padding(top = 24.dp)
            .clip(RoundedCornerShape(50))
            .background(Color.Black.copy(alpha = 0.55f))
            .padding(horizontal = 14.dp, vertical = 6.dp)
    )
}

@Composable
private fun CameraControls(
    layoutMode: LayoutMode,
    isSwapped: Boolean,
    useFrontCamera: Boolean,
    captureState: CaptureState,
    concurrentActive: Boolean,
    onCycleLayout: () -> Unit,
    onSwap: () -> Unit,
    onFlip: () -> Unit,
    onCapture: () -> Unit,
    modifier: Modifier = Modifier
) {
    Row(
        modifier = modifier
            .fillMaxWidth()
            .background(Color.Black.copy(alpha = 0.55f))
            .padding(horizontal = 24.dp, vertical = 20.dp),
        verticalAlignment = Alignment.CenterVertically,
        horizontalArrangement = Arrangement.SpaceBetween
    ) {
        ControlButton(
            label = layoutMode.label,
            enabled = concurrentActive,
            onClick = onCycleLayout
        )

        Box(
            modifier = Modifier
                .size(72.dp)
                .clip(CircleShape)
                .background(Color.White)
                .clickable { onCapture() },
            contentAlignment = Alignment.Center
        ) {
            Box(
                modifier = Modifier
                    .size(60.dp)
                    .clip(CircleShape)
                    .background(if (captureState == CaptureState.Saving) Color.Gray else Color.White)
            )
        }

        if (concurrentActive) {
            ControlButton(
                label = if (isSwapped) "⇄ Back" else "⇄ Swap",
                enabled = true,
                onClick = onSwap
            )
        } else {
            ControlButton(
                label = if (useFrontCamera) "⇄ Rear" else "⇄ Front",
                enabled = true,
                onClick = onFlip
            )
        }
    }
}

@Composable
private fun ControlButton(
    label: String,
    enabled: Boolean,
    onClick: () -> Unit
) {
    Column(
        horizontalAlignment = Alignment.CenterHorizontally,
        modifier = Modifier.clickable(enabled = enabled) { onClick() }
    ) {
        Box(
            modifier = Modifier
                .size(52.dp)
                .clip(CircleShape)
                .background(if (enabled) Color.White.copy(alpha = 0.18f) else Color.Gray.copy(alpha = 0.25f)),
            contentAlignment = Alignment.Center
        ) {
            Text(
                text = label,
                color = if (enabled) Color.White else Color.Gray,
                fontSize = 12.sp,
                textAlign = TextAlign.Center,
                lineHeight = 13.sp
            )
        }
    }
}

// ---------------------------------------------------------------------------
// Capture helpers
// ---------------------------------------------------------------------------

private suspend fun captureCollage(
    mode: LayoutMode,
    swapped: Boolean,
    overlayOffset: Offset,
    cornerRadiusPx: Float,
    containerSize: IntSize,
    backView: PreviewView,
    frontView: PreviewView,
    isConcurrent: Boolean
): CaptureState {
    // PreviewView.bitmap and view dimensions must be read on the main thread.
    val backBitmap = backView.bitmap
    val frontBitmap = frontView.bitmap

    if (!isConcurrent || frontBitmap == null) {
        // Single-camera fallback: save whatever stream we have, full screen.
        val bitmap = backBitmap ?: frontBitmap ?: return CaptureState.Error
        val uri = withContext(Dispatchers.Default) {
            CollageComposer.saveToGallery(backView.context, bitmap)
        }
        return if (uri != null) CaptureState.Saved else CaptureState.Error
    }
    if (backBitmap == null) return CaptureState.Error

    val (backRect, frontRect) = computeRects(
        mode = mode,
        swapped = swapped,
        overlayOffset = overlayOffset,
        containerW = containerSize.width,
        containerH = containerSize.height,
        backView = backView,
        frontView = frontView
    )

    // Bitmap merge + JPEG encode are heavy — run them off the main thread.
    val uri = withContext(Dispatchers.Default) {
        val collage = CollageComposer.compose(
            containerWidth = containerSize.width,
            containerHeight = containerSize.height,
            backBitmap = backBitmap,
            frontBitmap = frontBitmap,
            backRect = backRect,
            frontRect = frontRect,
            backRounded = mode == LayoutMode.OVERLAY && swapped,
            frontRounded = mode == LayoutMode.OVERLAY && !swapped,
            cornerRadiusPx = cornerRadiusPx
        )
        CollageComposer.saveToGallery(backView.context, collage)
    }

    return if (uri != null) CaptureState.Saved else CaptureState.Error
}

private fun computeRects(
    mode: LayoutMode,
    swapped: Boolean,
    overlayOffset: Offset,
    containerW: Int,
    containerH: Int,
    backView: PreviewView,
    frontView: PreviewView
): Pair<RectF, RectF> {
    val backW = backView.width.toFloat()
    val backH = backView.height.toFloat()
    val frontW = frontView.width.toFloat()
    val frontH = frontView.height.toFloat()

    return when (mode) {
        LayoutMode.SPLIT_70_30, LayoutMode.SPLIT_30_70 -> {
            if (!swapped) {
                // back on the left, front on the right
                RectF(0f, 0f, backW, backH) to RectF(backW, 0f, backW + frontW, frontH)
            } else {
                // front on the left, back on the right
                RectF(frontW, 0f, frontW + backW, backH) to RectF(0f, 0f, frontW, frontH)
            }
        }
        LayoutMode.OVERLAY -> {
            if (!swapped) {
                // back is the full background, front is the draggable card
                RectF(0f, 0f, containerW.toFloat(), containerH.toFloat()) to
                    RectF(overlayOffset.x, overlayOffset.y, overlayOffset.x + frontW, overlayOffset.y + frontH)
            } else {
                // front is the full background, back is the draggable card
                RectF(overlayOffset.x, overlayOffset.y, overlayOffset.x + backW, overlayOffset.y + backH) to
                    RectF(0f, 0f, containerW.toFloat(), containerH.toFloat())
            }
        }
    }
}
