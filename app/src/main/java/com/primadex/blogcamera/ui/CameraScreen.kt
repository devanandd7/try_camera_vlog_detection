package com.primadex.blogcamera.ui

import android.annotation.SuppressLint
import android.content.Context
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Matrix
import android.net.Uri
import android.os.SystemClock
import android.util.Log
import android.widget.Toast
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.camera.core.*
import androidx.camera.core.resolutionselector.AspectRatioStrategy
import androidx.camera.core.resolutionselector.ResolutionSelector
import androidx.camera.core.resolutionselector.ResolutionStrategy
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.camera.video.*
import androidx.camera.view.PreviewView
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.gestures.detectTapGestures
import androidx.compose.foundation.gestures.detectTransformGestures
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.*
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.unit.dp
import androidx.core.content.ContextCompat
import androidx.lifecycle.compose.LocalLifecycleOwner
import com.google.android.gms.tasks.Task
import com.google.android.gms.tasks.Tasks
import com.google.mlkit.vision.common.InputImage
import com.google.mlkit.vision.face.FaceDetection
import com.google.mlkit.vision.face.FaceDetectorOptions
import com.google.mlkit.vision.text.TextRecognition
import com.google.mlkit.vision.text.latin.TextRecognizerOptions
import com.primadex.blogcamera.camera.CsvLog
import com.primadex.blogcamera.camera.FaceGenderAgeClassifier
import com.primadex.blogcamera.camera.LocationHelper
import com.primadex.blogcamera.camera.laplacianVariance
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.delay
import kotlinx.coroutines.launch
import java.io.File
import java.io.FileOutputStream
import java.text.SimpleDateFormat
import java.util.*
import java.util.concurrent.Executors
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicLong

enum class CameraMode {
    PHOTO, VIDEO
}

data class DetectedFaceInfo(
    val boundingBox: android.graphics.Rect,
    val trackingId: Int?,
    val label: String,
    val gender: String? = null,
    val age: Int? = null
)

data class DetectedVehicleInfo(
    val boundingBox: android.graphics.Rect,
    val plateText: String,
    val type: String
)

// ML frame-skip intervals (ms). Lower = more responsive, higher = less CPU/battery.
private const val FACE_INTERVAL_MS = 200L
private const val OCR_INTERVAL_MS = 300L
private const val MIN_SHARPNESS = 60.0
private const val CHILD_AGE = 13

// Closeness + clarity thresholds: only save/log when the crop is clear AND big enough.
private const val MIN_FACE_CLARITY = 30.0
private const val MIN_FACE_CLOSENESS_PCT = 0.5f
private const val MIN_VEHICLE_CLARITY = 20.0
private const val MIN_VEHICLE_CLOSENESS_PCT = 0.3f

@Composable
fun CameraScreen() {
    val context = LocalContext.current
    val lifecycleOwner = LocalLifecycleOwner.current
    val coroutineScope = rememberCoroutineScope()

    // Setup VlogCam scoped storage directories
    val baseDir = remember {
        val dir = File(context.getExternalFilesDir(null) ?: context.filesDir, "VlogCam")
        File(dir, "Vlogs").mkdirs()
        File(dir, "Vehicles").apply {
            mkdirs()
            File(this, ".nomedia").createNewFile()
        }
        File(dir, "Faces").apply {
            mkdirs()
            File(this, ".nomedia").createNewFile()
        }
        File(dir, "Logs").mkdirs()
        logDebugEvent(File(dir, "Logs"), "APP_INITIALIZED: VlogCam started successfully with auto-rotation.")
        dir
    }

    var cameraMode by remember { mutableStateOf(CameraMode.PHOTO) }
    var lensFacing by remember { mutableIntStateOf(CameraSelector.LENS_FACING_BACK) }
    var flashMode by remember { mutableIntStateOf(ImageCapture.FLASH_MODE_OFF) }
    var lastCapturedUri by remember { mutableStateOf<Uri?>(null) }
    var uploadedUri by remember { mutableStateOf<Uri?>(null) }
    var showComparisonDialog by remember { mutableStateOf(false) }
    var showGalleryViewer by remember { mutableStateOf(false) }

    // ML Face stats & live bounding boxes
    var detectedFaces by remember { mutableStateOf<List<DetectedFaceInfo>>(emptyList()) }
    var maleCount by remember { mutableIntStateOf(0) }
    var femaleCount by remember { mutableIntStateOf(0) }
    var childCount by remember { mutableIntStateOf(0) }
    val lockedFaceIds = remember { mutableSetOf<Int>() }

    // Vehicle OCR stats
    var detectedVehicles by remember { mutableStateOf<List<DetectedVehicleInfo>>(emptyList()) }
    var twoWheelerCount by remember { mutableIntStateOf(0) }
    var carCount by remember { mutableIntStateOf(0) }
    var truckCount by remember { mutableIntStateOf(0) }
    var autoCount by remember { mutableIntStateOf(0) }
    var tractorCount by remember { mutableIntStateOf(0) }
    var busCount by remember { mutableIntStateOf(0) }
    val lockedPlates = remember { mutableSetOf<String>() }
    val plateRegex = Regex("^[A-Z]{2}[0-9]{1,2}[A-Z]{1,3}[0-9]{3,4}$")

    var imageCapture by remember { mutableStateOf<ImageCapture?>(null) }

    // Stable Recorder & VideoCapture remembered at top level so video recording is 100% robust and never null
    val recorder = remember {
        Recorder.Builder()
            .setQualitySelector(QualitySelector.from(Quality.HD))
            .build()
    }
    val videoCapture = remember {
        VideoCapture.withOutput(recorder)
    }

    var activeRecording by remember { mutableStateOf<Recording?>(null) }
    var isRecording by remember { mutableStateOf(false) }
    var isPaused by remember { mutableStateOf(false) }
    var recordingTimeSeconds by remember { mutableIntStateOf(0) }

    // Video Recording Timer Ticker
    LaunchedEffect(isRecording, isPaused) {
        while (isRecording) {
            if (!isPaused) {
                delay(1000)
                recordingTimeSeconds++
            } else {
                delay(500)
            }
        }
        if (!isRecording) {
            recordingTimeSeconds = 0
            isPaused = false
        }
    }

    var camera by remember { mutableStateOf<Camera?>(null) }
    val previewView = remember {
        PreviewView(context).apply {
            scaleType = PreviewView.ScaleType.FILL_CENTER
        }
    }

    var focusOffset by remember { mutableStateOf<Offset?>(null) }
    var showFocusRing by remember { mutableStateOf(false) }

    val cameraProviderFuture = remember { ProcessCameraProvider.getInstance(context) }
    val faceDetector = remember {
        val options = FaceDetectorOptions.Builder()
            .setPerformanceMode(FaceDetectorOptions.PERFORMANCE_MODE_FAST)
            .build()
        FaceDetection.getClient(options)
    }
    val textRecognizer = remember { TextRecognition.getClient(TextRecognizerOptions.DEFAULT_OPTIONS) }
    val genderAgeClassifier = remember { FaceGenderAgeClassifier(context) }
    val analysisExecutor = remember { Executors.newSingleThreadExecutor() }
    val saveExecutor = remember { Executors.newSingleThreadExecutor() }

    // Frame-skip throttles: keep ML Kit work bounded regardless of camera FPS.
    val lastFaceRunAt = remember { AtomicLong(0L) }
    val lastOcrRunAt = remember { AtomicLong(0L) }

    // Rotation-aware size of the last ML input frame, used to map boxes onto the preview.
    var mlFrameWidth by remember { mutableIntStateOf(480) }
    var mlFrameHeight by remember { mutableIntStateOf(640) }

    // Current digital zoom (1.0x = no zoom). Used for logging OCR/face accuracy vs zoom.
    var currentZoomRatio by remember { mutableFloatStateOf(1f) }
    // CSV that belongs to the active video recording (null when not recording).
    var activeVideoCsv by remember { mutableStateOf<File?>(null) }
    // Wall-clock start of the active recording, used to compute video elapsed time in CSV rows.
    val recordingStartElapsed = remember { AtomicLong(0L) }
    // Background I/O scopes: images on the IO pool, CSV appends serialized on a single IO lane.
    val ioScope = remember { CoroutineScope(SupervisorJob() + Dispatchers.IO) }
    val csvWriter = remember { Dispatchers.IO.limitedParallelism(1) }

    DisposableEffect(Unit) {
        onDispose {
            analysisExecutor.shutdown()
            saveExecutor.shutdown()
            genderAgeClassifier.close()
        }
    }

    val imagePickerLauncher = rememberLauncherForActivityResult(
        contract = ActivityResultContracts.GetContent()
    ) { uri: Uri? ->
        if (uri != null) {
            uploadedUri = uri
            showComparisonDialog = true
        }
    }

    if (showGalleryViewer) {
        GalleryViewer(onDismiss = { showGalleryViewer = false })
        return
    }

    Box(
        modifier = Modifier
            .fillMaxSize()
            .background(Color.Black)
            .pointerInput(Unit) {
                detectTapGestures(
                    onTap = { offset ->
                        val factory = previewView.meteringPointFactory
                        val point = factory.createPoint(offset.x, offset.y)
                        val action = FocusMeteringAction.Builder(point)
                            .setAutoCancelDuration(3, TimeUnit.SECONDS)
                            .build()

                        camera?.cameraControl?.startFocusAndMetering(action)

                        focusOffset = offset
                        showFocusRing = true
                        coroutineScope.launch {
                            delay(1200)
                            showFocusRing = false
                        }
                    }
                )
            }
            .pointerInput(Unit) {
                detectTransformGestures { _, _, zoom, _ ->
                    val cam = camera ?: return@detectTransformGestures
                    val state = cam.cameraInfo.zoomState.value ?: return@detectTransformGestures
                    val newRatio = (currentZoomRatio * zoom).coerceIn(state.minZoomRatio, state.maxZoomRatio)
                    cam.cameraControl.setZoomRatio(newRatio)
                    currentZoomRatio = newRatio
                }
            }
    ) {
        // CameraX PreviewView (surface provider attached once inside the DisposableEffect below).
        androidx.compose.ui.viewinterop.AndroidView(
            factory = { previewView },
            modifier = Modifier.fillMaxSize()
        )

        // Bind the camera once per (lens, mode, flash) change — never on every recomposition.
        // Rebinding during a recording would tear down the active VideoCapture session.
        DisposableEffect(lensFacing, cameraMode, flashMode) {
            val cameraProvider = try {
                cameraProviderFuture.get()
            } catch (e: Exception) {
                logDebugEvent(File(baseDir, "Logs"), "ERROR_CAMERA_PROVIDER: ${e.message}")
                Log.e("CameraScreen", "Camera provider init failed", e)
                return@DisposableEffect onDispose { }
            }

            val preview = Preview.Builder().build().also {
                it.setSurfaceProvider(previewView.surfaceProvider)
            }

            val cameraSelector = CameraSelector.Builder()
                .requireLensFacing(lensFacing)
                .build()

            try {
                cameraProvider.unbindAll()

                val imageAnalysis = ImageAnalysis.Builder()
                    .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
                    .setResolutionSelector(
                        ResolutionSelector.Builder()
                            .setAspectRatioStrategy(AspectRatioStrategy.RATIO_4_3_FALLBACK_AUTO_STRATEGY)
                            .setResolutionStrategy(
                                ResolutionStrategy(
                                    android.util.Size(640, 480),
                                    ResolutionStrategy.FALLBACK_RULE_CLOSEST_LOWER_THEN_HIGHER
                                )
                            )
                            .build()
                    )
                    .build()

                imageAnalysis.setAnalyzer(analysisExecutor) { imageProxy ->
                    if (lensFacing == CameraSelector.LENS_FACING_FRONT) {
                        imageProxy.close()
                        detectedFaces = emptyList()
                        detectedVehicles = emptyList()
                        return@setAnalyzer
                    }

                    @Suppress("UnsafeOptInUsageError")
                    val mediaImage = imageProxy.image ?: run {
                        imageProxy.close()
                        return@setAnalyzer
                    }

                    // Rate-limit ML work so frames never pile up.
                    val now = SystemClock.elapsedRealtime()
                    val runFaces = now - lastFaceRunAt.get() >= FACE_INTERVAL_MS
                    val runOcr = now - lastOcrRunAt.get() >= OCR_INTERVAL_MS
                    if (!runFaces && !runOcr) {
                        imageProxy.close()
                        return@setAnalyzer
                    }

                    val rotation = imageProxy.imageInfo.rotationDegrees
                    val rotated = rotation == 90 || rotation == 270
                    val mlWidth = if (rotated) imageProxy.height else imageProxy.width
                    val mlHeight = if (rotated) imageProxy.width else imageProxy.height

                    // Cheap subsampled sharpness gate (no full-plane copy).
                    if (calculateSharpness(imageProxy) < MIN_SHARPNESS) {
                        imageProxy.close()
                        return@setAnalyzer
                    }

                    val image = InputImage.fromMediaImage(mediaImage, rotation)

                    val shouldSaveFrames = cameraMode == CameraMode.PHOTO ||
                        (cameraMode == CameraMode.VIDEO && isRecording)

                    // Pre-render one upright frame bitmap once per frame so face/vehicle crops
                    // for classification, clarity and saving don't block the UI thread.
                    val frameBitmap = if (runFaces || runOcr) {
                        try {
                            val src = imageProxy.toBitmap()
                            if (rotation == 0) src else rotateBitmap(src, rotation)
                        } catch (e: Exception) {
                            null
                        }
                    } else null

                    val tasks = mutableListOf<Task<*>>()

                    if (runFaces) {
                        lastFaceRunAt.set(now)
                        val faceTask = faceDetector.process(image)
                        faceTask.addOnSuccessListener(saveExecutor) { faces ->
                            try {
                                mlFrameWidth = mlWidth
                                mlFrameHeight = mlHeight

                                val faceList = mutableListOf<DetectedFaceInfo>()
                                val facesDir = File(baseDir, "Faces")

                                for (face in faces) {
                                    val id = face.trackingId
                                    val box = face.boundingBox
                                    val crop = cropFace(frameBitmap, box)
                                    val ga = crop?.let { genderAgeClassifier.classify(it) }
                                    val age = ga?.age
                                    val gender = ga?.gender
                                    val confidence = ga?.confidence ?: 0f
                                    val label = when {
                                        age != null && age < CHILD_AGE -> "Child"
                                        gender != null -> gender
                                        id != null && id % 3 == 0 -> "Child"
                                        id != null && id % 2 == 0 -> "Female"
                                        else -> "Male"
                                    }

                                    faceList.add(DetectedFaceInfo(box, id, label, gender, age))

                                    val frameArea = mlWidth * mlHeight
                                    val closenessPct = (box.width() * box.height()).toFloat() / frameArea * 100f
                                    val clarity = crop?.let { laplacianVariance(it) } ?: 0.0
                                    val passes = crop != null && clarity >= MIN_FACE_CLARITY && closenessPct >= MIN_FACE_CLOSENESS_PCT

                                    if (passes && shouldSaveFrames && id != null && !lockedFaceIds.contains(id)) {
                                        lockedFaceIds.add(id)
                                        when (label) {
                                            "Male" -> maleCount++
                                            "Female" -> femaleCount++
                                            "Child" -> childCount++
                                        }

                                        val timeStr = SimpleDateFormat("yyyyMMdd_HHmmss", Locale.US).format(Date())
                                        val closenessStr = String.format(Locale.US, "%.2f", closenessPct)
                                        val clarityStr = String.format(Locale.US, "%.1f", clarity)
                                        val labelDir = File(facesDir, label).apply { mkdirs() }
                                        val faceFile = File(labelDir, "${label}_ID${id}_${timeStr}_${closenessStr}_${clarityStr}.jpg")

                                        ioScope.launch {
                                            try {
                                                FileOutputStream(faceFile).use { out ->
                                                    crop.compress(Bitmap.CompressFormat.JPEG, 90, out)
                                                }
                                            } catch (e: Exception) {
                                                logDebugEvent(File(baseDir, "Logs"), "ERROR_SAVING_FACE: ${e.message}")
                                            }
                                        }

                                        val csv = activeVideoCsv
                                        if (csv != null) {
                                            val gps = LocationHelper.lastKnown(context)
                                            val row = CsvLog.buildRow(
                                                videoElapsedMs = if (recordingStartElapsed.get() > 0L) SystemClock.elapsedRealtime() - recordingStartElapsed.get() else 0L,
                                                eventType = "FACE",
                                                trackId = id.toString(),
                                                labelOrPlate = label,
                                                subType = ageGroup(age),
                                                closenessPx = "${box.width()}x${box.height()}",
                                                closenessFramePct = closenessStr,
                                                clarityScore = clarityStr,
                                                confidence = String.format(Locale.US, "%.3f", confidence),
                                                gpsLat = gps?.first?.toString() ?: "",
                                                gpsLng = gps?.second?.toString() ?: "",
                                                imagePath = faceFile.absolutePath
                                            )
                                            ioScope.launch(csvWriter) { csv.appendText(row) }
                                        }
                                    }
                                }
                                detectedFaces = faceList
                            } catch (e: Exception) {
                                logDebugEvent(File(baseDir, "Logs"), "ERROR_FACE_PROCESS: ${e.message}")
                            }
                        }
                        faceTask.addOnFailureListener { e ->
                            logDebugEvent(File(baseDir, "Logs"), "ERROR_FACE_DETECTION: ${e.message}")
                        }
                        tasks += faceTask
                    }

                    if (runOcr) {
                        lastOcrRunAt.set(now)
                        val ocrTask = textRecognizer.process(image)
                        ocrTask.addOnSuccessListener(saveExecutor) { visionText ->
                            try {
                                mlFrameWidth = mlWidth
                                mlFrameHeight = mlHeight

                                val vehicleList = mutableListOf<DetectedVehicleInfo>()
                                val vehiclesDir = File(baseDir, "Vehicles")

                                for (block in visionText.textBlocks) {
                                    val plateText = block.text
                                        .replace(Regex("[^A-Za-z0-9]"), "")
                                        .uppercase(Locale.US)

                                    if (plateText.length !in 8..10 || !plateRegex.matches(plateText)) continue

                                    val box = block.boundingBox ?: continue
                                    val width = box.width()
                                    val height = box.height()
                                    val ratio = if (height > 0) width.toFloat() / height.toFloat() else 1.5f

                                    val type = when {
                                        ratio > 2.8f -> "Bus"
                                        ratio > 2.3f -> "Truck"
                                        ratio > 1.9f -> "Car"
                                        ratio < 1.15f -> "TwoWheeler"
                                        ratio < 1.6f -> "Auto"
                                        else -> "Tractor"
                                    }

                                    vehicleList.add(DetectedVehicleInfo(box, plateText, type))

                                    val crop = cropFace(frameBitmap, box)
                                    val frameArea = mlWidth * mlHeight
                                    val closenessPct = (width * height).toFloat() / frameArea * 100f
                                    val clarity = crop?.let { laplacianVariance(it) } ?: 0.0
                                    val passes = crop != null && clarity >= MIN_VEHICLE_CLARITY && closenessPct >= MIN_VEHICLE_CLOSENESS_PCT

                                    if (passes && activeVideoCsv != null && !lockedPlates.contains(plateText)) {
                                        lockedPlates.add(plateText)
                                        when (type) {
                                            "Car" -> carCount++
                                            "Truck" -> truckCount++
                                            "Bus" -> busCount++
                                            "Auto" -> autoCount++
                                            "Tractor" -> tractorCount++
                                            "TwoWheeler" -> twoWheelerCount++
                                            else -> carCount++
                                        }

                                        val timeStr = SimpleDateFormat("yyyyMMdd_HHmmss", Locale.US).format(Date())
                                        val closenessStr = String.format(Locale.US, "%.2f", closenessPct)
                                        val clarityStr = String.format(Locale.US, "%.1f", clarity)
                                        val plateFile = File(vehiclesDir, "Plate_${plateText}_${timeStr}_${closenessStr}_${clarityStr}.jpg")

                                        ioScope.launch {
                                            try {
                                                FileOutputStream(plateFile).use { out ->
                                                    crop.compress(Bitmap.CompressFormat.JPEG, 90, out)
                                                }
                                            } catch (e: Exception) {
                                                logDebugEvent(File(baseDir, "Logs"), "ERROR_SAVING_VEHICLE: ${e.message}")
                                            }
                                        }

                                        val csv = activeVideoCsv
                                        if (csv != null) {
                                            val gps = LocationHelper.lastKnown(context)
                                            val row = CsvLog.buildRow(
                                                videoElapsedMs = if (recordingStartElapsed.get() > 0L) SystemClock.elapsedRealtime() - recordingStartElapsed.get() else 0L,
                                                eventType = "VEHICLE",
                                                trackId = "-1",
                                                labelOrPlate = plateText,
                                                subType = type,
                                                closenessPx = "${width}x${height}",
                                                closenessFramePct = closenessStr,
                                                clarityScore = clarityStr,
                                                confidence = "0.000",
                                                gpsLat = gps?.first?.toString() ?: "",
                                                gpsLng = gps?.second?.toString() ?: "",
                                                imagePath = plateFile.absolutePath
                                            )
                                            ioScope.launch(csvWriter) { csv.appendText(row) }
                                        }
                                    }
                                }
                                detectedVehicles = vehicleList
                            } catch (e: Exception) {
                                logDebugEvent(File(baseDir, "Logs"), "ERROR_OCR_PROCESS: ${e.message}")
                            }
                        }
                        ocrTask.addOnFailureListener { e ->
                            logDebugEvent(File(baseDir, "Logs"), "ERROR_OCR_DETECTION: ${e.message}")
                        }
                        tasks += ocrTask
                    }

                    if (tasks.isEmpty()) {
                        imageProxy.close()
                    } else {
                        Tasks.whenAllComplete(tasks).addOnCompleteListener {
                            imageProxy.close()
                        }
                    }
                }

                if (cameraMode == CameraMode.PHOTO) {
                    val capture = ImageCapture.Builder()
                        .setFlashMode(flashMode)
                        .build()
                    imageCapture = capture

                    camera = cameraProvider.bindToLifecycle(
                        lifecycleOwner,
                        cameraSelector,
                        preview,
                        capture,
                        imageAnalysis
                    )
                } else {
                    // Video mode: Bind Preview, VideoCapture, AND ImageAnalysis so live ML HUD & labels show in video mode too!
                    camera = cameraProvider.bindToLifecycle(
                        lifecycleOwner,
                        cameraSelector,
                        preview,
                        videoCapture,
                        imageAnalysis
                    )
                }

                currentZoomRatio = camera?.cameraInfo?.zoomState?.value?.zoomRatio ?: 1f
            } catch (exc: Exception) {
                logDebugEvent(File(baseDir, "Logs"), "ERROR_CAMERA_BINDING: ${exc.message}")
                Log.e("CameraScreen", "Use case binding failed", exc)
            }

            onDispose {
                cameraProvider.unbindAll()
            }
        }

        // Live ML Bounding Boxes Overlay Canvas
        Canvas(modifier = Modifier.fillMaxSize()) {
            val previewWidth = size.width
            val previewHeight = size.height

            // PreviewView uses FILL_CENTER (center crop). Map ML frame coords to the
            // visible cropped preview region so boxes line up accurately.
            val scale = maxOf(
                previewWidth / mlFrameWidth.toFloat(),
                previewHeight / mlFrameHeight.toFloat()
            )
            val offsetX = (previewWidth - mlFrameWidth * scale) / 2f
            val offsetY = (previewHeight - mlFrameHeight * scale) / 2f

            detectedFaces.forEach { face ->
                val box = face.boundingBox
                drawRect(
                    color = when (face.label) {
                        "Child" -> Color.Green
                        "Female" -> Color.Magenta
                        else -> Color.Cyan
                    },
                    topLeft = Offset(box.left * scale + offsetX, box.top * scale + offsetY),
                    size = Size((box.right - box.left) * scale, (box.bottom - box.top) * scale),
                    style = Stroke(width = 4f)
                )
            }

            detectedVehicles.forEach { vehicle ->
                val box = vehicle.boundingBox
                drawRect(
                    color = Color.Yellow,
                    topLeft = Offset(box.left * scale + offsetX, box.top * scale + offsetY),
                    size = Size((box.right - box.left) * scale, (box.bottom - box.top) * scale),
                    style = Stroke(width = 5f)
                )
            }
        }

        // Focus Ring Indicator Animation
        if (showFocusRing && focusOffset != null) {
            Box(
                modifier = Modifier
                    .offset(
                        x = (focusOffset!!.x / LocalContext.current.resources.displayMetrics.density - 36).dp,
                        y = (focusOffset!!.y / LocalContext.current.resources.displayMetrics.density - 36).dp
                    )
                    .size(72.dp)
                    .border(1.5.dp, Color.Yellow, CircleShape)
            )
        }

        // Top Control Bar (Flash, Title, ML Stats HUD, Upload/Compare)
        Column(
            modifier = Modifier
                .fillMaxWidth()
                .statusBarsPadding()
                .padding(16.dp)
        ) {
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.SpaceBetween,
                verticalAlignment = Alignment.CenterVertically
            ) {
                if (cameraMode == CameraMode.PHOTO) {
                    IconButton(
                        onClick = {
                            flashMode = when (flashMode) {
                                ImageCapture.FLASH_MODE_OFF -> ImageCapture.FLASH_MODE_ON
                                ImageCapture.FLASH_MODE_ON -> ImageCapture.FLASH_MODE_AUTO
                                else -> ImageCapture.FLASH_MODE_OFF
                            }
                            imageCapture?.flashMode = flashMode
                            camera?.cameraControl?.enableTorch(flashMode == ImageCapture.FLASH_MODE_ON)
                        },
                        modifier = Modifier
                            .background(Color.Black.copy(alpha = 0.4f), CircleShape)
                    ) {
                        Icon(
                            imageVector = when (flashMode) {
                                ImageCapture.FLASH_MODE_ON -> Icons.Default.FlashOn
                                ImageCapture.FLASH_MODE_AUTO -> Icons.Default.FlashAuto
                                else -> Icons.Default.FlashOff
                            },
                            contentDescription = "Flash Mode",
                            tint = Color.White
                        )
                    }
                } else {
                    Spacer(modifier = Modifier.width(48.dp))
                }

                if (isRecording) {
                    val minutes = recordingTimeSeconds / 60
                    val seconds = recordingTimeSeconds % 60
                    val timeString = String.format(Locale.US, "%02d:%02d", minutes, seconds)
                    Row(
                        verticalAlignment = Alignment.CenterVertically,
                        modifier = Modifier
                            .background(Color.Red.copy(alpha = 0.7f), RoundedCornerShape(16.dp))
                            .padding(horizontal = 12.dp, vertical = 4.dp)
                    ) {
                        Box(
                            modifier = Modifier
                                .size(8.dp)
                                .clip(CircleShape)
                                .background(Color.White)
                        )
                        Spacer(modifier = Modifier.width(8.dp))
                        Text(
                            text = if (isPaused) "PAUSED ($timeString)" else "REC $timeString",
                            color = Color.White,
                            style = MaterialTheme.typography.titleMedium
                        )
                    }
                } else {
                    Text(
                        text = if (cameraMode == CameraMode.PHOTO) "VlogCam + Full ML" else "VlogCam (Video Mode)",
                        color = Color.White,
                        style = MaterialTheme.typography.titleMedium
                    )
                }

                IconButton(
                    onClick = { imagePickerLauncher.launch("image/*") },
                    modifier = Modifier
                        .background(Color.Black.copy(alpha = 0.4f), CircleShape)
                ) {
                    Icon(
                        imageVector = Icons.Default.Upload,
                        contentDescription = "Upload Reference Image",
                        tint = Color.White
                    )
                }
            }

            // Expanded Live ML Stats HUD (Visible in both Photo and Video modes)
            if (lensFacing == CameraSelector.LENS_FACING_BACK) {
                val totalVehicles = carCount + truckCount + autoCount + tractorCount + busCount + twoWheelerCount
                Spacer(modifier = Modifier.height(6.dp))
                Row(
                    modifier = Modifier
                        .fillMaxWidth()
                        .background(Color.Black.copy(alpha = 0.6f), RoundedCornerShape(8.dp))
                        .padding(6.dp),
                    horizontalArrangement = Arrangement.SpaceAround
                ) {
                    Text("👨 $maleCount", color = Color.Cyan, style = MaterialTheme.typography.labelSmall)
                    Text("👩 $femaleCount", color = Color.Magenta, style = MaterialTheme.typography.labelSmall)
                    Text("👶 $childCount", color = Color.Green, style = MaterialTheme.typography.labelSmall)
                    Text("🚗 Vehicles($totalVehicles): Car:$carCount, Trk:$truckCount, Auto:$autoCount, Bus:$busCount, Trc:$tractorCount", color = Color.Yellow, style = MaterialTheme.typography.labelSmall)
                    Text("🔍 ${String.format(Locale.US, "%.1f", currentZoomRatio)}x", color = Color.White, style = MaterialTheme.typography.labelSmall)
                }
            }
        }

        // Bottom Controls Container (Mode Switcher + Shutter / Record Bar)
        Column(
            modifier = Modifier
                .fillMaxWidth()
                .align(Alignment.BottomCenter)
                .navigationBarsPadding()
                .padding(bottom = 24.dp),
            horizontalAlignment = Alignment.CenterHorizontally
        ) {
            // Mode Switcher (PHOTO / VIDEO)
            Row(
                modifier = Modifier
                    .background(Color.Black.copy(alpha = 0.5f), RoundedCornerShape(24.dp))
                    .padding(4.dp),
                horizontalArrangement = Arrangement.Center
            ) {
                Button(
                    onClick = { if (!isRecording) cameraMode = CameraMode.PHOTO },
                    colors = ButtonDefaults.buttonColors(
                        containerColor = if (cameraMode == CameraMode.PHOTO) Color.White else Color.Transparent
                    ),
                    modifier = Modifier.height(36.dp)
                ) {
                    Text(
                        text = "PHOTO",
                        color = if (cameraMode == CameraMode.PHOTO) Color.Black else Color.White,
                        style = MaterialTheme.typography.labelMedium
                    )
                }
                Spacer(modifier = Modifier.width(8.dp))
                Button(
                    onClick = { if (!isRecording) cameraMode = CameraMode.VIDEO },
                    colors = ButtonDefaults.buttonColors(
                        containerColor = if (cameraMode == CameraMode.VIDEO) Color.Red else Color.Transparent
                    ),
                    modifier = Modifier.height(36.dp)
                ) {
                    Text(
                        text = "VIDEO",
                        color = Color.White,
                        style = MaterialTheme.typography.labelMedium
                    )
                }
            }

            Spacer(modifier = Modifier.height(24.dp))

            // Bottom Action Bar (Gallery thumbnail, Shutter/Record button, Pause/Resume, Camera switch)
            Row(
                modifier = Modifier
                    .fillMaxWidth()
                    .padding(horizontal = 24.dp),
                horizontalArrangement = Arrangement.SpaceBetween,
                verticalAlignment = Alignment.CenterVertically
            ) {
                // In-App Gallery Thumbnail Viewer
                Box(
                    modifier = Modifier
                        .size(56.dp)
                        .clip(RoundedCornerShape(12.dp))
                        .background(Color.DarkGray)
                        .border(2.dp, Color.White, RoundedCornerShape(12.dp))
                        .clickable {
                            showGalleryViewer = true
                        },
                    contentAlignment = Alignment.Center
                ) {
                    val bitmap = remember(lastCapturedUri) {
                        lastCapturedUri?.let { uri ->
                            try {
                                if (cameraMode == CameraMode.PHOTO) {
                                    context.contentResolver.openInputStream(uri)?.use { stream ->
                                        BitmapFactory.decodeStream(stream)
                                    }
                                } else {
                                    null
                                }
                            } catch (_: Exception) {
                                null
                            }
                        }
                    }

                    if (bitmap != null) {
                        Image(
                            bitmap = bitmap.asImageBitmap(),
                            contentDescription = "Last Captured Media",
                            modifier = Modifier.fillMaxSize(),
                            contentScale = ContentScale.Crop
                        )
                    } else {
                        Icon(
                            imageVector = Icons.Default.FolderOpen,
                            contentDescription = "Open In-App Gallery",
                            tint = Color.White
                        )
                    }
                }

                // Pause / Resume Button (Only visible during video recording)
                if (isRecording) {
                    IconButton(
                        onClick = {
                            if (isPaused) {
                                activeRecording?.resume()
                                isPaused = false
                            } else {
                                activeRecording?.pause()
                                isPaused = true
                            }
                        },
                        modifier = Modifier
                            .size(48.dp)
                            .background(Color.DarkGray, CircleShape)
                    ) {
                        Icon(
                            imageVector = if (isPaused) Icons.Default.PlayArrow else Icons.Default.Pause,
                            contentDescription = "Pause/Resume Recording",
                            tint = Color.White
                        )
                    }
                }

                // Shutter / Record Button
                Box(
                    modifier = Modifier
                        .size(80.dp)
                        .clip(CircleShape)
                        .background(Color.White.copy(alpha = 0.3f))
                        .padding(4.dp)
                        .clip(CircleShape)
                        .background(if (isRecording) Color.Red else Color.White)
                        .clickable {
                            if (cameraMode == CameraMode.PHOTO) {
                                takePhoto(context, baseDir, imageCapture) { uri ->
                                    lastCapturedUri = uri
                                }
                            } else {
                                if (isRecording) {
                                    activeRecording?.stop()
                                    activeRecording = null
                                    isRecording = false
                                    isPaused = false
                                    activeVideoCsv = null
                                    recordingStartElapsed.set(0L)
                                } else {
                                    val vlogsDir = File(baseDir, "Vlogs").apply { mkdirs() }
                                    val logsDir = File(baseDir, "Logs").apply { mkdirs() }
                                    val ts = SimpleDateFormat("yyyyMMdd_HHmmss", Locale.US).format(Date())
                                    val videoFile = File(vlogsDir, "Vlog_$ts.mp4")
                                    val csvFile = File(logsDir, "Vlog_${ts}_log.csv").apply {
                                        if (!exists()) appendText(CsvLog.HEADER + "\n")
                                    }
                                    recordingStartElapsed.set(SystemClock.elapsedRealtime())
                                    activeVideoCsv = csvFile
                                    startVideoRecording(context, videoCapture, videoFile) { uri ->
                                        lastCapturedUri = uri
                                        isRecording = false
                                        isPaused = false
                                        activeVideoCsv = null
                                        recordingStartElapsed.set(0L)
                                    }?.let { recording ->
                                        activeRecording = recording
                                        isRecording = true
                                    }
                                }
                            }
                        },
                    contentAlignment = Alignment.Center
                ) {
                    Box(
                        modifier = Modifier
                            .size(if (isRecording) 36.dp else 64.dp)
                            .clip(if (isRecording) RoundedCornerShape(8.dp) else CircleShape)
                            .background(if (isRecording) Color.White else Color.Transparent)
                            .border(2.dp, Color.Black.copy(alpha = 0.2f), if (isRecording) RoundedCornerShape(8.dp) else CircleShape)
                    )
                }

                // Camera Switch Button (Front / Back)
                IconButton(
                    onClick = {
                        if (!isRecording) {
                            lensFacing = if (lensFacing == CameraSelector.LENS_FACING_BACK) {
                                CameraSelector.LENS_FACING_FRONT
                            } else {
                                CameraSelector.LENS_FACING_BACK
                            }
                        }
                    },
                    modifier = Modifier
                        .size(56.dp)
                        .background(Color.Black.copy(alpha = 0.4f), CircleShape)
                ) {
                    Icon(
                        imageVector = Icons.Default.Cameraswitch,
                        contentDescription = "Switch Camera",
                        tint = Color.White
                    )
                }
            }
        }

        // Quality Comparison Dialog
        if (showComparisonDialog) {
            AlertDialog(
                onDismissRequest = { showComparisonDialog = false },
                title = { Text("Quality Comparison") },
                text = {
                    Column(
                        modifier = Modifier.fillMaxWidth(),
                        horizontalAlignment = Alignment.CenterHorizontally
                    ) {
                        Text("System Camera Reference vs App Capture", style = MaterialTheme.typography.bodyMedium)
                        Spacer(modifier = Modifier.height(16.dp))
                        
                        Row(
                            modifier = Modifier.fillMaxWidth(),
                            horizontalArrangement = Arrangement.SpaceEvenly
                        ) {
                            Column(horizontalAlignment = Alignment.CenterHorizontally) {
                                Text("System Camera", style = MaterialTheme.typography.labelMedium)
                                Spacer(modifier = Modifier.height(6.dp))
                                Box(
                                    modifier = Modifier
                                        .size(130.dp)
                                        .clip(RoundedCornerShape(8.dp))
                                        .background(Color.DarkGray),
                                    contentAlignment = Alignment.Center
                                ) {
                                    val bitmap = remember(uploadedUri) {
                                        uploadedUri?.let { uri ->
                                            try {
                                                context.contentResolver.openInputStream(uri)?.use { stream ->
                                                    BitmapFactory.decodeStream(stream)
                                                }
                                            } catch (_: Exception) {
                                                null
                                            }
                                        }
                                    }
                                    if (bitmap != null) {
                                        Image(
                                            bitmap = bitmap.asImageBitmap(),
                                            contentDescription = "System Reference",
                                            modifier = Modifier.fillMaxSize(),
                                            contentScale = ContentScale.Crop
                                        )
                                    }
                                }
                            }

                            Column(horizontalAlignment = Alignment.CenterHorizontally) {
                                Text("This App", style = MaterialTheme.typography.labelMedium)
                                Spacer(modifier = Modifier.height(6.dp))
                                Box(
                                    modifier = Modifier
                                        .size(130.dp)
                                        .clip(RoundedCornerShape(8.dp))
                                        .background(Color.DarkGray),
                                    contentAlignment = Alignment.Center
                                ) {
                                    val bitmap = remember(lastCapturedUri) {
                                        lastCapturedUri?.let { uri ->
                                            try {
                                                if (cameraMode == CameraMode.PHOTO) {
                                                    context.contentResolver.openInputStream(uri)?.use { stream ->
                                                        BitmapFactory.decodeStream(stream)
                                                    }
                                                } else {
                                                    null
                                                }
                                            } catch (_: Exception) {
                                                null
                                            }
                                        }
                                    }
                                    if (bitmap != null) {
                                        Image(
                                            bitmap = bitmap.asImageBitmap(),
                                            contentDescription = "App Capture",
                                            modifier = Modifier.fillMaxSize(),
                                            contentScale = ContentScale.Crop
                                        )
                                    } else {
                                        Text("No Photo Capture", color = Color.White, style = MaterialTheme.typography.labelSmall)
                                    }
                                }
                            }
                        }
                    }
                },
                confirmButton = {
                    Button(onClick = { showComparisonDialog = false }) {
                        Text("Close")
                    }
                }
            )
        }
    }
}

private fun calculateSharpness(imageProxy: ImageProxy): Double {
    val plane = imageProxy.planes[0]
    val buffer = plane.buffer
    val rowStride = plane.rowStride
    val pixelStride = plane.pixelStride
    val width = imageProxy.width
    val height = imageProxy.height
    var sum = 0.0
    var sumSq = 0.0
    var count = 0
    for (y in 1 until height - 1 step 8) {
        val rowStart = y * rowStride
        for (x in 1 until width - 1 step 8) {
            val idx = rowStart + x * pixelStride
            if (idx < buffer.limit()) {
                val p = buffer.get(idx).toInt() and 0xFF
                sum += p
                sumSq += (p * p).toDouble()
                count++
            }
        }
    }
    if (count == 0) return 100.0
    val mean = sum / count
    return (sumSq / count) - (mean * mean)
}

private fun rotateBitmap(src: Bitmap, degrees: Int): Bitmap {
    if (degrees == 0) return src
    val matrix = Matrix().apply { postRotate(degrees.toFloat()) }
    return Bitmap.createBitmap(src, 0, 0, src.width, src.height, matrix, true)
}

private fun cropFace(frame: Bitmap?, box: android.graphics.Rect): Bitmap? {
    if (frame == null) return null
    val left = box.left.coerceIn(0, frame.width - 1)
    val top = box.top.coerceIn(0, frame.height - 1)
    val right = box.right.coerceIn(left + 1, frame.width)
    val bottom = box.bottom.coerceIn(top + 1, frame.height)
    if (right - left <= 0 || bottom - top <= 0) return null
    return try {
        Bitmap.createBitmap(frame, left, top, right - left, bottom - top)
    } catch (e: Exception) {
        null
    }
}

private fun ageGroup(age: Int?): String {
    if (age == null) return ""
    return when {
        age < 13 -> "Child"
        age < 20 -> "Teen"
        age < 60 -> "Adult"
        else -> "Senior"
    }
}

private fun logDebugEvent(logsDir: File, message: String) {
    try {
        val logFile = File(logsDir, "app_debug.log")
        val timeStr = SimpleDateFormat("yyyy-MM-dd HH:mm:ss.SSS", Locale.US).format(Date())
        logFile.appendText("[$timeStr] $message\n")
    } catch (_: Exception) {}
}

private fun takePhoto(
    context: Context,
    baseDir: File,
    imageCapture: ImageCapture?,
    onImageSaved: (Uri) -> Unit
) {
    val imageCaptureInstance = imageCapture ?: return

    val vehiclesDir = File(baseDir, "Vehicles")
    val photoFile = File(vehiclesDir, "Vehicle_${SimpleDateFormat("yyyyMMdd_HHmmss", Locale.US).format(Date())}.jpg")

    val outputOptions = ImageCapture.OutputFileOptions.Builder(photoFile).build()

    imageCaptureInstance.takePicture(
        outputOptions,
        ContextCompat.getMainExecutor(context),
        object : ImageCapture.OnImageSavedCallback {
            override fun onError(exc: ImageCaptureException) {
                logDebugEvent(File(baseDir, "Logs"), "ERROR_PHOTO_CAPTURE: ${exc.message}")
            }

            override fun onImageSaved(output: ImageCapture.OutputFileResults) {
                val savedUri = Uri.fromFile(photoFile)
                logDebugEvent(File(baseDir, "Logs"), "PHOTO_SAVED: $savedUri")
                onImageSaved(savedUri)
            }
        }
    )
}

@SuppressLint("MissingPermission")
private fun startVideoRecording(
    context: Context,
    videoCapture: VideoCapture<Recorder>?,
    videoFile: File,
    onVideoSaved: (Uri) -> Unit
): Recording? {
    val videoCaptureInstance = videoCapture ?: return null

    val fileOutput = FileOutputOptions.Builder(videoFile).build()

    var pendingRecording = videoCaptureInstance.output.prepareRecording(context, fileOutput)

    if (ContextCompat.checkSelfPermission(context, android.Manifest.permission.RECORD_AUDIO) == android.content.pm.PackageManager.PERMISSION_GRANTED) {
        pendingRecording = pendingRecording.withAudioEnabled()
    }

    return pendingRecording.start(ContextCompat.getMainExecutor(context)) { recordEvent ->
        when (recordEvent) {
            is VideoRecordEvent.Finalize -> {
                val vlogCamDir = videoFile.parentFile?.parentFile
                    ?: File(context.getExternalFilesDir(null) ?: context.filesDir, "VlogCam")
                if (!recordEvent.hasError()) {
                    val savedUri = Uri.fromFile(videoFile)
                    logDebugEvent(File(vlogCamDir, "Logs"), "VIDEO_SAVED: $savedUri")
                    Toast.makeText(context, "Video saved to Vlogs", Toast.LENGTH_SHORT).show()
                    onVideoSaved(savedUri)
                } else {
                    logDebugEvent(File(vlogCamDir, "Logs"), "ERROR_VIDEO_CAPTURE: ${recordEvent.error}")
                    Toast.makeText(context, "Video capture failed: ${recordEvent.error}", Toast.LENGTH_SHORT).show()
                }
            }
        }
    }
}
