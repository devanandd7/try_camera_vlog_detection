package com.primadex.blogcamera.ui

import android.annotation.SuppressLint
import android.content.Context
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Matrix
import android.net.Uri
import android.os.SystemClock
import android.util.Log
import android.view.OrientationEventListener
import android.widget.Toast
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.animation.animateColorAsState
import androidx.compose.animation.core.animateDpAsState
import androidx.compose.animation.core.animateFloatAsState
import androidx.compose.animation.core.tween
import androidx.camera.core.*
import androidx.camera.core.resolutionselector.AspectRatioStrategy
import androidx.camera.core.resolutionselector.ResolutionSelector
import androidx.camera.core.resolutionselector.ResolutionStrategy
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.camera.video.*
import androidx.camera.view.PreviewView
import androidx.compose.foundation.BorderStroke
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
import androidx.compose.ui.draw.alpha
import androidx.compose.ui.draw.clip
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.graphics.graphicsLayer
import androidx.compose.ui.graphics.nativeCanvas
import androidx.compose.ui.graphics.vector.ImageVector
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.platform.LocalDensity
import androidx.compose.ui.unit.IntOffset
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.core.content.ContextCompat
import kotlin.math.roundToInt
import androidx.lifecycle.compose.LocalLifecycleOwner
import com.google.android.gms.tasks.Task
import com.google.android.gms.tasks.Tasks
import com.google.mlkit.vision.common.InputImage
import com.google.mlkit.vision.face.FaceDetection
import com.google.mlkit.vision.face.FaceDetectorOptions
import com.google.mlkit.vision.face.FaceLandmark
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
private const val MIN_SHARPNESS = 10.0
private const val CHILD_AGE = 13

// Closeness + clarity thresholds: only save/log when the crop is clear AND big enough.
private const val MIN_FACE_CLARITY = 5.0
private const val MIN_FACE_CLOSENESS_PCT = 0.8f
private const val MIN_VEHICLE_CLARITY = 5.0
private const val MIN_VEHICLE_CLOSENESS_PCT = 0.2f

// Accent color for active controls (transparent overlay UI).
private val Accent = Color(0xFFFFC107)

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

    val prefs = remember { context.getSharedPreferences("vlogcam_prefs", Context.MODE_PRIVATE) }

    var cameraMode by remember { mutableStateOf(CameraMode.PHOTO) }
    var lensFacing by remember { mutableIntStateOf(CameraSelector.LENS_FACING_BACK) }
    var flashMode by remember { mutableIntStateOf(prefs.getInt("flash_mode", ImageCapture.FLASH_MODE_OFF)) }
    var faceCountEnabled by remember { mutableStateOf(prefs.getBoolean("face_count_enabled", true)) }
    var vehicleCountEnabled by remember { mutableStateOf(prefs.getBoolean("vehicle_count_enabled", true)) }
    var youtubeLive by remember { mutableStateOf(prefs.getBoolean("youtube_live", false)) }
    var lastCapturedUri by remember { mutableStateOf<Uri?>(null) }
    var uploadedUri by remember { mutableStateOf<Uri?>(null) }
    var showComparisonDialog by remember { mutableStateOf(false) }
    var showGalleryViewer by remember { mutableStateOf(false) }

    // Optional: dim controls after 3s of inactivity while recording.
    var controlsDimmed by remember { mutableStateOf(false) }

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

    var imageCapture by remember { mutableStateOf<ImageCapture?>(null) }

    // Smooth UI rotation handling for physical device rotation without activity destruction
    var uiRotation by remember { mutableFloatStateOf(0f) }
    var targetRotationDegrees by remember { mutableIntStateOf(android.view.Surface.ROTATION_0) }

    val animatedUiRotation by animateFloatAsState(
        targetValue = uiRotation,
        animationSpec = tween(300),
        label = "uiRotation"
    )

    DisposableEffect(context) {
        val orientationEventListener = object : OrientationEventListener(context) {
            override fun onOrientationChanged(orientation: Int) {
                if (orientation == ORIENTATION_UNKNOWN) return

                val (newUiRotation, newTargetRotation) = when (orientation) {
                    in 45..134 -> -90f to android.view.Surface.ROTATION_270
                    in 135..224 -> 180f to android.view.Surface.ROTATION_180
                    in 225..314 -> 90f to android.view.Surface.ROTATION_90
                    else -> 0f to android.view.Surface.ROTATION_0
                }

                if (uiRotation != newUiRotation) {
                    uiRotation = newUiRotation
                }
                if (targetRotationDegrees != newTargetRotation) {
                    targetRotationDegrees = newTargetRotation
                    try {
                        imageCapture?.targetRotation = newTargetRotation
                    } catch (_: Exception) {}
                }
            }
        }
        if (orientationEventListener.canDetectOrientation()) {
            orientationEventListener.enable()
        }
        onDispose {
            orientationEventListener.disable()
        }
    }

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

    // Auto-dim controls after 3s of inactivity while recording.
    LaunchedEffect(isRecording) {
        while (isRecording) {
            delay(3000)
            controlsDimmed = true
            while (controlsDimmed && isRecording) {
                delay(200)
            }
        }
        controlsDimmed = false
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
            .setPerformanceMode(FaceDetectorOptions.PERFORMANCE_MODE_ACCURATE)
            .setLandmarkMode(FaceDetectorOptions.LANDMARK_MODE_ALL)
            .setClassificationMode(FaceDetectorOptions.CLASSIFICATION_MODE_ALL)
            .setMinFaceSize(0.15f)
            .enableTracking()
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
                    onPress = { controlsDimmed = false },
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
                                    val rawId = face.trackingId
                                    val box = face.boundingBox
                                    val boxWidth = box.width()
                                    val boxHeight = box.height()
                                    val aspectRatio = if (boxHeight > 0) boxWidth.toFloat() / boxHeight.toFloat() else 0f

                                    // Strict geometry filter: face width & height must be >= 65px close shot with 0.50..1.30 aspect ratio.
                                    val isValidFaceShape = boxWidth >= 65 && boxHeight >= 65 && aspectRatio in 0.50f..1.30f
                                    if (!isValidFaceShape) continue

                                    // Strict landmark & classification filter:
                                    // A genuine human face must have facial landmarks (eyes, nose, mouth) or classification probabilities.
                                    val leftEye = face.getLandmark(FaceLandmark.LEFT_EYE)
                                    val rightEye = face.getLandmark(FaceLandmark.RIGHT_EYE)
                                    val nose = face.getLandmark(FaceLandmark.NOSE_BASE)
                                    val mouthLeft = face.getLandmark(FaceLandmark.MOUTH_LEFT)
                                    val mouthRight = face.getLandmark(FaceLandmark.MOUTH_RIGHT)

                                    val hasEyeLandmarks = leftEye != null && rightEye != null
                                    val hasNoseAndMouth = nose != null && (mouthLeft != null || mouthRight != null)
                                    val landmarkCount = face.allLandmarks.size

                                    val leftEyeProb = face.leftEyeOpenProbability ?: -1f
                                    val rightEyeProb = face.rightEyeOpenProbability ?: -1f
                                    val smileProb = face.smilingProbability ?: -1f
                                    val hasProbabilities = leftEyeProb >= 0f || rightEyeProb >= 0f || smileProb >= 0f

                                    val isRealHumanFace = hasEyeLandmarks || hasNoseAndMouth || landmarkCount >= 3 || hasProbabilities
                                    if (!isRealHumanFace) continue

                                    val id = rawId ?: (box.centerX() * 31 + box.centerY()).let { if (it < 0) -it else it }
                                    val crop = cropFace(frameBitmap, box)
                                    val ga = crop?.let { genderAgeClassifier.classify(it) }
                                    val age = ga?.age
                                    val gender = ga?.gender
                                    val confidence = ga?.confidence ?: 0f
                                    val label = when {
                                        age != null && age < CHILD_AGE -> "Child"
                                        gender != null -> gender
                                        else -> "Human Face"
                                    }

                                    faceList.add(DetectedFaceInfo(box, id, label, gender, age))

                                    val frameArea = mlWidth * mlHeight
                                    val closenessPct = (boxWidth * boxHeight).toFloat() / frameArea * 100f
                                    val clarity = crop?.let { laplacianVariance(it) } ?: 0.0
                                    val passes = crop != null && clarity >= MIN_FACE_CLARITY && closenessPct >= MIN_FACE_CLOSENESS_PCT

                                    if (passes && shouldSaveFrames && !lockedFaceIds.contains(id)) {
                                        lockedFaceIds.add(id)
                                        when (label) {
                                            "Male" -> maleCount++
                                            "Female" -> femaleCount++
                                            "Child" -> childCount++
                                            else -> maleCount++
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

                                        val csv = activeVideoCsv ?: File(File(baseDir, "Logs"), "Photo_${SimpleDateFormat("yyyyMMdd", Locale.US).format(Date())}_log.csv").apply {
                                            if (!exists()) appendText(CsvLog.HEADER + "\n")
                                        }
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

                                val candidates = mutableListOf<Pair<String, android.graphics.Rect>>()
                                for (block in visionText.textBlocks) {
                                    val blockBox = block.boundingBox ?: continue
                                    candidates.add(block.text to blockBox)
                                    for (line in block.lines) {
                                        val lineBox = line.boundingBox ?: blockBox
                                        candidates.add(line.text to lineBox)
                                    }
                                }

                                for ((rawText, box) in candidates) {
                                    val plateText = rawText.replace(Regex("[^A-Za-z0-9]"), "").uppercase(Locale.US)
                                    if (plateText.length !in 6..12) continue
                                    if (!plateText.any { it.isDigit() } || !plateText.any { it.isLetter() }) continue

                                    val width = box.width()
                                    val height = box.height()
                                    if (width <= 0 || height <= 0) continue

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

                                    if (passes && shouldSaveFrames && !lockedPlates.contains(plateText)) {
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

                                        val csv = activeVideoCsv ?: File(File(baseDir, "Logs"), "Photo_${SimpleDateFormat("yyyyMMdd", Locale.US).format(Date())}_log.csv").apply {
                                            if (!exists()) appendText(CsvLog.HEADER + "\n")
                                        }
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

        // Top Dark Scrim Gradient for legibility over bright camera backgrounds
        Box(
            modifier = Modifier
                .fillMaxWidth()
                .height(140.dp)
                .align(Alignment.TopCenter)
                .background(
                    Brush.verticalGradient(
                        colors = listOf(Color.Black.copy(alpha = 0.65f), Color.Transparent)
                    )
                )
        )

        // Bottom Dark Scrim Gradient
        Box(
            modifier = Modifier
                .fillMaxWidth()
                .height(240.dp)
                .align(Alignment.BottomCenter)
                .background(
                    Brush.verticalGradient(
                        colors = listOf(Color.Transparent, Color.Black.copy(alpha = 0.75f))
                    )
                )
        )

        // Live ML Bounding Boxes Overlay Canvas
        val textPaint = remember {
            android.graphics.Paint().apply {
                color = android.graphics.Color.WHITE
                textSize = 30f
                isAntiAlias = true
                typeface = android.graphics.Typeface.DEFAULT_BOLD
            }
        }
        val bgPaint = remember {
            android.graphics.Paint().apply {
                color = android.graphics.Color.BLACK
                style = android.graphics.Paint.Style.FILL
                alpha = 160
            }
        }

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

            val isFrontLens = lensFacing == CameraSelector.LENS_FACING_FRONT

            detectedFaces.forEach { face ->
                val box = face.boundingBox
                val color = when (face.label) {
                    "Child" -> Color.Green
                    "Female" -> Color.Magenta
                    else -> Color.Cyan
                }
                val rectWidth = (box.right - box.left) * scale
                val rectHeight = (box.bottom - box.top) * scale
                val rectLeft = if (isFrontLens) previewWidth - (box.left * scale + offsetX + rectWidth) else box.left * scale + offsetX
                val rectTop = box.top * scale + offsetY

                drawRect(
                    color = color,
                    topLeft = Offset(rectLeft, rectTop),
                    size = Size(rectWidth, rectHeight),
                    style = Stroke(width = 4f)
                )

                val labelText = "${face.label}${if (face.age != null) " (${face.age})" else ""}"
                val textWidth = textPaint.measureText(labelText)
                val textTop = rectTop.coerceAtLeast(40f)
                drawContext.canvas.nativeCanvas.drawRect(
                    rectLeft, textTop - 36f, rectLeft + textWidth + 16f, textTop, bgPaint
                )
                drawContext.canvas.nativeCanvas.drawText(
                    labelText, rectLeft + 8f, textTop - 10f, textPaint
                )
            }

            detectedVehicles.forEach { vehicle ->
                val box = vehicle.boundingBox
                val rectWidth = (box.right - box.left) * scale
                val rectHeight = (box.bottom - box.top) * scale
                val rectLeft = if (isFrontLens) previewWidth - (box.left * scale + offsetX + rectWidth) else box.left * scale + offsetX
                val rectTop = box.top * scale + offsetY

                drawRect(
                    color = Color.Yellow,
                    topLeft = Offset(rectLeft, rectTop),
                    size = Size(rectWidth, rectHeight),
                    style = Stroke(width = 5f)
                )

                val labelText = "${vehicle.type}: ${vehicle.plateText}"
                val textWidth = textPaint.measureText(labelText)
                val textTop = rectTop.coerceAtLeast(40f)
                drawContext.canvas.nativeCanvas.drawRect(
                    rectLeft, textTop - 36f, rectLeft + textWidth + 16f, textTop, bgPaint
                )
                drawContext.canvas.nativeCanvas.drawText(
                    labelText, rectLeft + 8f, textTop - 10f, textPaint
                )
            }
        }

        // Focus Ring Indicator Animation
        if (showFocusRing && focusOffset != null) {
            val density = LocalDensity.current
            val ringSize = 72.dp
            val halfRingPx = with(density) { (ringSize / 2).toPx() }
            Box(
                modifier = Modifier
                    .offset {
                        IntOffset(
                            (focusOffset!!.x - halfRingPx).roundToInt(),
                            (focusOffset!!.y - halfRingPx).roundToInt()
                        )
                    }
                    .size(ringSize)
                    .border(2.dp, Accent, CircleShape)
            )
        }

        // SYSTEM TOP = FEATURE CONTROLS & RECORDING TIMER
        Column(
            modifier = Modifier
                .fillMaxWidth()
                .align(Alignment.TopCenter)
                .windowInsetsPadding(WindowInsets.statusBars.union(WindowInsets.displayCutout))
                .alpha(if (controlsDimmed) 0.4f else 1f)
                .padding(horizontal = 16.dp, vertical = 8.dp),
            horizontalAlignment = Alignment.CenterHorizontally
        ) {
            Box(
                modifier = Modifier.fillMaxWidth()
            ) {
                // Left: Flash toggle
                GlassIconButton(
                    icon = when (flashMode) {
                        ImageCapture.FLASH_MODE_ON -> Icons.Default.FlashOn
                        ImageCapture.FLASH_MODE_AUTO -> Icons.Default.FlashAuto
                        else -> Icons.Default.FlashOff
                    },
                    contentDescription = "Flash",
                    tint = if (flashMode != ImageCapture.FLASH_MODE_OFF) Accent else Color.White,
                    rotation = animatedUiRotation,
                    onClick = {
                        controlsDimmed = false
                        flashMode = when (flashMode) {
                            ImageCapture.FLASH_MODE_OFF -> ImageCapture.FLASH_MODE_ON
                            ImageCapture.FLASH_MODE_ON -> ImageCapture.FLASH_MODE_AUTO
                            else -> ImageCapture.FLASH_MODE_OFF
                        }
                        prefs.edit().putInt("flash_mode", flashMode).apply()
                        imageCapture?.flashMode = flashMode
                        camera?.cameraControl?.enableTorch(flashMode == ImageCapture.FLASH_MODE_ON)
                    },
                    modifier = Modifier.align(Alignment.CenterStart)
                )

                // Right: Stat Chips (Face count / Vehicle count / YouTube live toggles)
                Row(
                    modifier = Modifier.align(Alignment.CenterEnd),
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.spacedBy(8.dp)
                ) {
                    val totalFaces = maleCount + femaleCount + childCount
                    val totalVehicles = carCount + truckCount + autoCount + tractorCount + busCount + twoWheelerCount

                    GlassChip(
                        text = if (faceCountEnabled) "👤 $totalFaces" else "👤",
                        textColor = if (faceCountEnabled) Accent else Color.White.copy(alpha = 0.7f),
                        borderColor = if (faceCountEnabled) Accent.copy(alpha = 0.6f) else null,
                        rotation = animatedUiRotation,
                        onClick = {
                            controlsDimmed = false
                            faceCountEnabled = !faceCountEnabled
                            prefs.edit().putBoolean("face_count_enabled", faceCountEnabled).apply()
                        }
                    )

                    GlassChip(
                        text = if (vehicleCountEnabled) "🚗 $totalVehicles" else "🚗",
                        textColor = if (vehicleCountEnabled) Accent else Color.White.copy(alpha = 0.7f),
                        borderColor = if (vehicleCountEnabled) Accent.copy(alpha = 0.6f) else null,
                        rotation = animatedUiRotation,
                        onClick = {
                            controlsDimmed = false
                            vehicleCountEnabled = !vehicleCountEnabled
                            prefs.edit().putBoolean("vehicle_count_enabled", vehicleCountEnabled).apply()
                        }
                    )

                    GlassChip(
                        text = if (youtubeLive) "🔴 LIVE" else "LIVE",
                        textColor = if (youtubeLive) Color(0xFFFF1744) else Color.White.copy(alpha = 0.7f),
                        borderColor = if (youtubeLive) Color(0xFFFF1744).copy(alpha = 0.6f) else null,
                        rotation = animatedUiRotation,
                        onClick = {
                            controlsDimmed = false
                            youtubeLive = !youtubeLive
                            prefs.edit().putBoolean("youtube_live", youtubeLive).apply()
                        }
                    )
                }
            }

            // Top Center Recording Timer Pill (directly below Feature Controls bar)
            if (isRecording) {
                Spacer(modifier = Modifier.height(10.dp))
                val minutes = recordingTimeSeconds / 60
                val seconds = recordingTimeSeconds % 60
                val timeString = String.format(Locale.US, "%02d:%02d", minutes, seconds)
                GlassChip(
                    text = if (isPaused) "⏸ $timeString" else "● $timeString",
                    textColor = if (isPaused) Accent else Color(0xFFFF1744),
                    backgroundColor = Color.Black.copy(alpha = 0.75f),
                    borderColor = if (isPaused) Accent.copy(alpha = 0.7f) else Color(0xFFFF1744).copy(alpha = 0.7f),
                    rotation = animatedUiRotation
                )
            }
        }

        // SYSTEM BOTTOM = CAMERA CONTROLS (Semi-Annular Arc Ring + Shutter + Actions)
        Box(
            modifier = Modifier
                .fillMaxWidth()
                .align(Alignment.BottomCenter)
                .windowInsetsPadding(
                    WindowInsets.navigationBars.union(WindowInsets.displayCutout).union(WindowInsets.systemGestures)
                )
                .alpha(if (controlsDimmed) 0.4f else 1f)
                .padding(start = 24.dp, end = 24.dp, bottom = 16.dp)
        ) {
            // Left Action Slot: Gallery Icon (when not recording) or Pause/Resume Button (when recording)
            if (isRecording) {
                GlassIconButton(
                    icon = if (isPaused) Icons.Default.PlayArrow else Icons.Default.Pause,
                    contentDescription = "Pause/Resume",
                    tint = if (isPaused) Accent else Color.White,
                    rotation = animatedUiRotation,
                    onClick = {
                        controlsDimmed = false
                        if (isPaused) {
                            activeRecording?.resume()
                            isPaused = false
                        } else {
                            activeRecording?.pause()
                            isPaused = true
                        }
                    },
                    modifier = Modifier.align(Alignment.CenterStart)
                )
            } else {
                GlassIconButton(
                    icon = Icons.Default.FolderOpen,
                    contentDescription = "Gallery",
                    tint = Color.White,
                    rotation = animatedUiRotation,
                    onClick = {
                        controlsDimmed = false
                        showGalleryViewer = true
                    },
                    modifier = Modifier.align(Alignment.CenterStart)
                )
            }

            // Center Slot: Combined Arc Mode Ring + Main Shutter Control
            ArcShutterControl(
                cameraMode = cameraMode,
                isRecording = isRecording,
                animatedUiRotation = animatedUiRotation,
                onModeSelected = { mode ->
                    controlsDimmed = false
                    cameraMode = mode
                },
                onShutterClick = {
                    controlsDimmed = false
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
                            lockedFaceIds.clear()
                            lockedPlates.clear()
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
                modifier = Modifier.align(Alignment.Center)
            )

            // Right Action Slot: Switch Camera Button
            GlassIconButton(
                icon = Icons.Default.Cameraswitch,
                contentDescription = "Switch Camera",
                tint = Color.White,
                rotation = animatedUiRotation,
                onClick = {
                    controlsDimmed = false
                    if (!isRecording) {
                        lockedFaceIds.clear()
                        lockedPlates.clear()
                        detectedFaces = emptyList()
                        detectedVehicles = emptyList()
                        lensFacing = if (lensFacing == CameraSelector.LENS_FACING_BACK) {
                            CameraSelector.LENS_FACING_FRONT
                        } else {
                            CameraSelector.LENS_FACING_BACK
                        }
                    }
                },
                modifier = Modifier.align(Alignment.CenterEnd)
            )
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

@Composable
private fun GlassIconButton(
    icon: ImageVector,
    contentDescription: String?,
    tint: Color = Color.White,
    backgroundColor: Color = Color.Black.copy(alpha = 0.45f),
    rotation: Float = 0f,
    onClick: () -> Unit,
    modifier: Modifier = Modifier
) {
    Surface(
        onClick = onClick,
        modifier = modifier
            .size(48.dp)
            .graphicsLayer { rotationZ = rotation },
        shape = CircleShape,
        color = backgroundColor,
        shadowElevation = 2.dp
    ) {
        Box(contentAlignment = Alignment.Center, modifier = Modifier.fillMaxSize()) {
            Icon(
                imageVector = icon,
                contentDescription = contentDescription,
                tint = tint,
                modifier = Modifier.size(24.dp)
            )
        }
    }
}

@Composable
private fun GlassChip(
    text: String,
    textColor: Color = Color.White,
    backgroundColor: Color = Color.Black.copy(alpha = 0.45f),
    borderColor: Color? = null,
    rotation: Float = 0f,
    onClick: (() -> Unit)? = null,
    modifier: Modifier = Modifier
) {
    Surface(
        onClick = onClick ?: {},
        enabled = onClick != null,
        modifier = modifier
            .height(38.dp)
            .graphicsLayer { rotationZ = rotation },
        shape = CircleShape,
        color = backgroundColor,
        border = borderColor?.let { BorderStroke(1.dp, it) }
    ) {
        Box(
            contentAlignment = Alignment.Center,
            modifier = Modifier.padding(horizontal = 14.dp, vertical = 6.dp)
        ) {
            Text(
                text = text,
                color = textColor,
                fontSize = 13.sp,
                fontWeight = FontWeight.SemiBold
            )
        }
    }
}

@Composable
private fun ArcShutterControl(
    cameraMode: CameraMode,
    isRecording: Boolean,
    animatedUiRotation: Float,
    onModeSelected: (CameraMode) -> Unit,
    onShutterClick: () -> Unit,
    modifier: Modifier = Modifier
) {
    val density = LocalDensity.current
    val accentColor = Accent
    val liveRed = Color(0xFFFF1744)

    val photoSelected = cameraMode == CameraMode.PHOTO
    val videoSelected = cameraMode == CameraMode.VIDEO

    val photoBg by animateColorAsState(
        if (photoSelected) accentColor else Color.Black.copy(alpha = 0.65f),
        tween(200),
        label = "photoBg"
    )
    val videoBg by animateColorAsState(
        if (videoSelected) accentColor else Color.Black.copy(alpha = 0.65f),
        tween(200),
        label = "videoBg"
    )

    val photoTextColor = if (photoSelected) android.graphics.Color.BLACK else android.graphics.Color.WHITE
    val videoTextColor = if (videoSelected) android.graphics.Color.BLACK else android.graphics.Color.WHITE

    val photoTextPaint = remember {
        android.graphics.Paint().apply {
            textSize = density.run { 13.sp.toPx() }
            isAntiAlias = true
            typeface = android.graphics.Typeface.DEFAULT_BOLD
            textAlign = android.graphics.Paint.Align.CENTER
        }
    }
    val videoTextPaint = remember {
        android.graphics.Paint().apply {
            textSize = density.run { 13.sp.toPx() }
            isAntiAlias = true
            typeface = android.graphics.Typeface.DEFAULT_BOLD
            textAlign = android.graphics.Paint.Align.CENTER
        }
    }

    Box(
        modifier = modifier.size(150.dp),
        contentAlignment = Alignment.Center
    ) {
        // Semi-annular mode ring (when not recording)
        if (!isRecording) {
            Canvas(
                modifier = Modifier
                    .fillMaxSize()
                    .graphicsLayer { rotationZ = animatedUiRotation }
                    .pointerInput(Unit) {
                        detectTapGestures { offset ->
                            val cX = size.width / 2f
                            val cY = size.height / 2f
                            val dx = offset.x - cX
                            val dy = offset.y - cY
                            val dist = kotlin.math.sqrt(dx * dx + dy * dy)

                            val rInnerPx = density.run { 41.dp.toPx() }
                            val rOuterPx = density.run { 71.dp.toPx() }

                            // Check if tap is inside the top mode arc band
                            if (dist in rInnerPx..rOuterPx && dy <= 10f) {
                                if (dx < 0) {
                                    onModeSelected(CameraMode.PHOTO)
                                } else {
                                    onModeSelected(CameraMode.VIDEO)
                                }
                            }
                        }
                    }
            ) {
                val cX = size.width / 2f
                val cY = size.height / 2f

                val rInnerPx = density.run { 42.dp.toPx() }
                val rOuterPx = density.run { 70.dp.toPx() }
                val strokeWidthPx = rOuterPx - rInnerPx
                val rCenterPx = (rInnerPx + rOuterPx) / 2f

                // 1. Draw PHOTO Arc (Left half: 180° to 270°)
                drawArc(
                    color = photoBg,
                    startAngle = 180f,
                    sweepAngle = 90f,
                    useCenter = false,
                    topLeft = Offset(cX - rCenterPx, cY - rCenterPx),
                    size = Size(rCenterPx * 2, rCenterPx * 2),
                    style = Stroke(width = strokeWidthPx)
                )

                // 2. Draw VIDEO Arc (Right half: 270° to 360°)
                drawArc(
                    color = videoBg,
                    startAngle = 270f,
                    sweepAngle = 90f,
                    useCenter = false,
                    topLeft = Offset(cX - rCenterPx, cY - rCenterPx),
                    size = Size(rCenterPx * 2, rCenterPx * 2),
                    style = Stroke(width = strokeWidthPx)
                )

                // 3. Outer & Inner border rings
                drawArc(
                    color = Color.Black.copy(alpha = 0.85f),
                    startAngle = 180f,
                    sweepAngle = 180f,
                    useCenter = false,
                    topLeft = Offset(cX - rOuterPx, cY - rOuterPx),
                    size = Size(rOuterPx * 2, rOuterPx * 2),
                    style = Stroke(width = 3.5f)
                )
                drawArc(
                    color = Color.Black.copy(alpha = 0.85f),
                    startAngle = 180f,
                    sweepAngle = 180f,
                    useCenter = false,
                    topLeft = Offset(cX - rInnerPx, cY - rInnerPx),
                    size = Size(rInnerPx * 2, rInnerPx * 2),
                    style = Stroke(width = 3.5f)
                )

                // Top divider line at 12 o'clock
                drawLine(
                    color = Color.Black,
                    start = Offset(cX, cY - rInnerPx),
                    end = Offset(cX, cY - rOuterPx),
                    strokeWidth = 3.5f
                )

                // Left & Right end cap lines
                drawLine(
                    color = Color.Black,
                    start = Offset(cX - rInnerPx, cY),
                    end = Offset(cX - rOuterPx, cY),
                    strokeWidth = 3.5f
                )
                drawLine(
                    color = Color.Black,
                    start = Offset(cX + rInnerPx, cY),
                    end = Offset(cX + rOuterPx, cY),
                    strokeWidth = 3.5f
                )

                // 4. Curved Text "PHOTO" and "VIDEO"
                val photoAngleRad = Math.toRadians(225.0)
                val photoTX = (cX + rCenterPx * kotlin.math.cos(photoAngleRad)).toFloat()
                val photoTY = (cY + rCenterPx * kotlin.math.sin(photoAngleRad)).toFloat()

                photoTextPaint.color = photoTextColor
                drawContext.canvas.nativeCanvas.save()
                drawContext.canvas.nativeCanvas.translate(photoTX, photoTY)
                drawContext.canvas.nativeCanvas.rotate(-45f)
                drawContext.canvas.nativeCanvas.drawText("PHOTO", 0f, 10f, photoTextPaint)
                drawContext.canvas.nativeCanvas.restore()

                val videoAngleRad = Math.toRadians(315.0)
                val videoTX = (cX + rCenterPx * kotlin.math.cos(videoAngleRad)).toFloat()
                val videoTY = (cY + rCenterPx * kotlin.math.sin(videoAngleRad)).toFloat()

                videoTextPaint.color = videoTextColor
                drawContext.canvas.nativeCanvas.save()
                drawContext.canvas.nativeCanvas.translate(videoTX, videoTY)
                drawContext.canvas.nativeCanvas.rotate(45f)
                drawContext.canvas.nativeCanvas.drawText("VIDEO", 0f, 10f, videoTextPaint)
                drawContext.canvas.nativeCanvas.restore()
            }
        }

        // Center Shutter Button (80.dp circle)
        val ringColor = if (cameraMode == CameraMode.VIDEO) liveRed else Color.White
        val innerSize by animateDpAsState(if (isRecording) 34.dp else 62.dp, tween(200), label = "innerSize")
        val innerCorner by animateDpAsState(if (isRecording) 8.dp else 31.dp, tween(200), label = "innerCorner")

        Box(
            modifier = Modifier
                .size(80.dp)
                .align(Alignment.Center)
                .border(3.5.dp, ringColor, CircleShape)
                .clickable(onClick = onShutterClick),
            contentAlignment = Alignment.Center
        ) {
            Box(
                modifier = Modifier
                    .size(innerSize)
                    .clip(RoundedCornerShape(innerCorner))
                    .background(ringColor)
            )
        }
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
