package com.primadex.blogcamera.camera

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.content.Context
import android.graphics.*
import android.os.SystemClock
import android.util.Log
import com.google.android.gms.tasks.Tasks
import com.google.mlkit.vision.common.InputImage
import com.google.mlkit.vision.face.*
import com.google.mlkit.vision.text.TextRecognition
import com.google.mlkit.vision.text.latin.TextRecognizerOptions
import com.primadex.blogcamera.ui.DetectedFaceInfo
import com.primadex.blogcamera.ui.DetectedVehicleInfo
import java.io.File
import java.io.FileOutputStream
import java.nio.FloatBuffer
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale

// Tune these after testing on real rides.
private const val MIN_FACE_PX = 80           // face width in full frame
private const val MIN_FACE_SHARP = 20.0
private const val FACE_HITS = 2              // frames before saving
private const val PLATE_CONF = 0.40f
private const val MIN_PLATE_PX = 40
private const val MIN_PLATE_SHARP = 15.0
private const val PLATE_VOTES = 1            // 1 valid read to confirm plate
private const val TRACK_TTL_MS = 1000L
private const val MODEL_SIZE = 384

data class SavedHit(
    val isFace: Boolean, val label: String, val file: File, val width: Int, val height: Int,
    val framePct: Float, val sharpness: Double, val confidence: Float,
    val trackId: Int, val age: Int?
)

data class PipelineResult(
    val faces: List<DetectedFaceInfo>,
    val vehicles: List<DetectedVehicleInfo>,
    val saved: List<SavedHit>
)

class DetectionPipeline(
    context: Context,
    private val baseDir: File,
    private val genderAge: FaceGenderAgeClassifier
) {
    private val env: OrtEnvironment = OrtEnvironment.getEnvironment()
    private val plateModel: OrtSession? = try {
        val bytes = context.assets.open("plate_detector.onnx").use { it.readBytes() }
        env.createSession(bytes, OrtSession.SessionOptions().apply { setIntraOpNumThreads(4) })
    } catch (e: Exception) {
        Log.w("DetectionPipeline", "plate_detector.onnx asset not found, using direct OCR scanner: ${e.message}")
        null
    }

    private val faceDetector = FaceDetection.getClient(
        FaceDetectorOptions.Builder()
            .setPerformanceMode(FaceDetectorOptions.PERFORMANCE_MODE_ACCURATE)
            .setLandmarkMode(FaceDetectorOptions.LANDMARK_MODE_ALL)
            .setClassificationMode(FaceDetectorOptions.CLASSIFICATION_MODE_ALL)
            .setMinFaceSize(0.08f)
            .enableTracking()
            .build()
    )
    private val ocr = TextRecognition.getClient(TextRecognizerOptions.DEFAULT_OPTIONS)

    private class FaceTrack(var hits: Int = 0, var seen: Long = 0)
    private class Read(var count: Int = 0, var sharp: Double = 0.0, var crop: Bitmap? = null)
    private class PlateTrack(var box: Rect, var seen: Long) {
        val reads = HashMap<String, Read>()
    }

    private val faceTracks = HashMap<Int, FaceTrack>()
    private val plateTracks = mutableListOf<PlateTrack>()

    /** [screen] is oriented like the preview. [extraRotation] makes it upright in the real world. */
    fun process(
        screen: Bitmap, extraRotation: Int, save: Boolean,
        lockedFaces: MutableSet<Int>, lockedPlates: MutableSet<String>
    ): PipelineResult {
        val turn = Matrix().apply { postRotate(extraRotation.toFloat()) }
        val bounds = RectF(0f, 0f, screen.width.toFloat(), screen.height.toFloat())
        turn.mapRect(bounds)
        turn.postTranslate(-bounds.left, -bounds.top)
        val world = if (extraRotation == 0) screen else Bitmap.createBitmap(
            screen, 0, 0, screen.width, screen.height,
            Matrix().apply { postRotate(extraRotation.toFloat()) }, true
        )
        val back = Matrix().also { turn.invert(it) }
        fun toScreen(r: Rect) = Rect().also { out ->
            RectF(r).apply { back.mapRect(this) }.round(out)
        }

        val now = SystemClock.elapsedRealtime()
        faceTracks.values.removeAll { now - it.seen > TRACK_TTL_MS }
        plateTracks.removeAll { now - it.seen > TRACK_TTL_MS }

        val saved = mutableListOf<SavedHit>()
        val faces = try {
            faces(world, save, lockedFaces, saved, ::toScreen, now)
        } catch (e: Exception) {
            Log.e("Pipeline", "face", e); emptyList()
        }
        val plates = try {
            plates(world, save, lockedPlates, saved, ::toScreen, now)
        } catch (e: Exception) {
            Log.e("Pipeline", "plate", e); emptyList()
        }
        return PipelineResult(faces, plates, saved)
    }

    private fun faces(
        world: Bitmap, save: Boolean, locked: MutableSet<Int>, saved: MutableList<SavedHit>,
        toScreen: (Rect) -> Rect, now: Long
    ): List<DetectedFaceInfo> {
        val scale = minOf(1f, 1280f / maxOf(world.width, world.height))
        val small = Bitmap.createScaledBitmap(
            world, (world.width * scale).toInt(), (world.height * scale).toInt(), true
        )
        val found = Tasks.await(faceDetector.process(InputImage.fromBitmap(small, 0)))

        return found.mapNotNull { f ->
            val b = f.boundingBox
            val box = Rect(
                (b.left / scale).toInt(), (b.top / scale).toInt(),
                (b.right / scale).toInt(), (b.bottom / scale).toInt()
            )
            // A real face needs all key landmarks, in the right order.
            val le = f.getLandmark(FaceLandmark.LEFT_EYE)?.position
            val re = f.getLandmark(FaceLandmark.RIGHT_EYE)?.position
            val nose = f.getLandmark(FaceLandmark.NOSE_BASE)?.position
            val mouth = f.getLandmark(FaceLandmark.MOUTH_BOTTOM)?.position
            if (le == null || re == null || nose == null || mouth == null) return@mapNotNull null
            val eyeY = (le.y + re.y) / 2
            val eyeGap = kotlin.math.abs(le.x - re.x) / b.width()
            val ratio = b.width().toFloat() / b.height()
            if (!(eyeY < nose.y && nose.y < mouth.y) || eyeGap !in 0.2f..0.7f || ratio !in 0.5f..1.4f)
                return@mapNotNull null
            if (kotlin.math.abs(f.headEulerAngleY) > 35 || kotlin.math.abs(f.headEulerAngleX) > 25)
                return@mapNotNull null

            val id = f.trackingId
            val crop = crop(world, box)
            val result = crop?.let { genderAge.classify(it) }
            val age = result?.age
            val label = if (age != null && age < 13) "Child" else result?.gender ?: "Human Face"

            if (save && id != null && crop != null) {
                val t = faceTracks.getOrPut(id) { FaceTrack() }
                t.hits++
                t.seen = now
                val sharp = sharpness(crop)
                if (t.hits >= FACE_HITS && box.width() >= MIN_FACE_PX &&
                    sharp >= MIN_FACE_SHARP && id !in locked
                ) {
                    val pct = pct(box, world)
                    val dir = File(baseDir, "Faces/$label")
                    val file = File(dir, "${label}_ID${id}_${stamp()}_${fmt(pct)}_${fmt(sharp)}.jpg")
                    if (write(crop, file)) {
                        locked.add(id)
                        saved += SavedHit(true, label, file, box.width(), box.height(),
                            pct, sharp, result?.confidence ?: 0f, id, age)
                    }
                }
            }
            DetectedFaceInfo(toScreen(box), id, label, result?.gender, age)
        }
    }

    private fun plates(
        world: Bitmap, save: Boolean, locked: MutableSet<String>, saved: MutableList<SavedHit>,
        toScreen: (Rect) -> Rect, now: Long
    ): List<DetectedVehicleInfo> = detectPlates(world).map { (box, conf) ->
        val track = plateTracks.firstOrNull { near(it.box, box) }
            ?: PlateTrack(box, now).also { plateTracks.add(it) }
        track.box = box
        track.seen = now

        val crop = crop(world, box)
        if (crop != null && box.width() >= MIN_PLATE_PX) {
            val sharp = sharpness(crop)
            if (sharp >= MIN_PLATE_SHARP) readPlate(crop)?.let { text ->
                val read = track.reads.getOrPut(text) { Read() }
                read.count++
                if (sharp > read.sharp) { read.sharp = sharp; read.crop = crop }
            }
        }

        val total = track.reads.values.sumOf { it.count }
        val best = track.reads.maxByOrNull { it.value.count }
        val confirmed = best?.takeIf { it.value.count >= PLATE_VOTES && it.value.count * 2 >= total }

        if (confirmed != null && save && confirmed.key !in locked) {
            val image = confirmed.value.crop ?: crop
            if (image != null) {
                val pct = pct(box, world)
                val file = File(baseDir,
                    "Vehicles/Plate_${confirmed.key}_${stamp()}_${fmt(pct)}_${fmt(confirmed.value.sharp)}.jpg")
                if (write(image, file)) {
                    locked.add(confirmed.key)
                    saved += SavedHit(false, confirmed.key, file, box.width(), box.height(),
                        pct, confirmed.value.sharp, conf, -1, null)
                }
            }
        }
        DetectedVehicleInfo(toScreen(box), confirmed?.key ?: "reading…", "Vehicle")
    }

    private fun detectPlates(src: Bitmap): List<Pair<Rect, Float>> {
        val model = plateModel
        if (model != null) {
            try {
                val list = detectPlatesOnnx(src, model)
                if (list.isNotEmpty()) return list
            } catch (e: Exception) {
                Log.w("DetectionPipeline", "ONNX plate detection failed, using OCR fallback: ${e.message}")
            }
        }
        return detectPlatesFromOcr(src)
    }

    private fun detectPlatesOnnx(src: Bitmap, model: OrtSession): List<Pair<Rect, Float>> {
        val s = minOf(MODEL_SIZE.toFloat() / src.width, MODEL_SIZE.toFloat() / src.height)
        val dx = (MODEL_SIZE - src.width * s) / 2
        val dy = (MODEL_SIZE - src.height * s) / 2
        val input = Bitmap.createBitmap(MODEL_SIZE, MODEL_SIZE, Bitmap.Config.ARGB_8888)
        Canvas(input).apply {
            drawColor(Color.rgb(114, 114, 114))
            drawBitmap(src, null, RectF(dx, dy, dx + src.width * s, dy + src.height * s),
                Paint(Paint.FILTER_BITMAP_FLAG))
        }
        val area = MODEL_SIZE * MODEL_SIZE
        val px = IntArray(area)
        input.getPixels(px, 0, MODEL_SIZE, 0, 0, MODEL_SIZE, MODEL_SIZE)
        val chw = FloatArray(3 * area)
        for (i in 0 until area) {
            chw[i] = ((px[i] shr 16) and 255) / 255f
            chw[area + i] = ((px[i] shr 8) and 255) / 255f
            chw[2 * area + i] = (px[i] and 255) / 255f
        }
        val shape = longArrayOf(1, 3, MODEL_SIZE.toLong(), MODEL_SIZE.toLong())
        return OnnxTensor.createTensor(env, FloatBuffer.wrap(chw), shape).use { tensor ->
            model.run(mapOf("images" to tensor)).use { output ->
                val data = (output.get(0) as OnnxTensor).floatBuffer
                val list = mutableListOf<Pair<Rect, Float>>()
                val row = FloatArray(7)
                while (data.remaining() >= 7) {
                    data.get(row)
                    if (row[6] < PLATE_CONF) continue
                    val r = Rect(
                        ((row[1] - dx) / s).toInt().coerceIn(0, src.width),
                        ((row[2] - dy) / s).toInt().coerceIn(0, src.height),
                        ((row[3] - dx) / s).toInt().coerceIn(0, src.width),
                        ((row[4] - dy) / s).toInt().coerceIn(0, src.height)
                    )
                    if (!r.isEmpty) list += r to row[6]
                }
                list
            }
        }
    }

    private fun detectPlatesFromOcr(src: Bitmap): List<Pair<Rect, Float>> {
        val visionText = try {
            Tasks.await(ocr.process(InputImage.fromBitmap(src, 0)))
        } catch (e: Exception) {
            return emptyList()
        }

        val candidates = mutableListOf<Pair<Rect, Float>>()

        for (block in visionText.textBlocks) {
            val blockBox = block.boundingBox ?: continue
            val blockText = block.lines.joinToString("") { it.text }
            val normalizedBlock = IndianPlate.normalize(blockText)
            if (normalizedBlock != null) {
                candidates.add(blockBox to 0.85f)
                continue
            }

            for (line in block.lines) {
                val lineBox = line.boundingBox ?: blockBox
                val normalizedLine = IndianPlate.normalize(line.text)
                if (normalizedLine != null) {
                    candidates.add(lineBox to 0.80f)
                }
            }
        }

        return candidates
    }

    /** OCR runs only inside a detected plate. */
    private fun readPlate(crop: Bitmap): String? {
        val w = maxOf(480, crop.width)
        val big = Bitmap.createScaledBitmap(crop, w, maxOf(1, crop.height * w / crop.width), true)
        val text = try {
            Tasks.await(ocr.process(InputImage.fromBitmap(big, 0)))
        } catch (e: Exception) {
            return null
        }
        val joined = text.textBlocks.flatMap { it.lines }
            .sortedBy { it.boundingBox?.top ?: 0 }          // two-line plates
            .joinToString("") { it.text }
        return IndianPlate.normalize(joined)
    }

    private fun near(a: Rect, b: Rect): Boolean {
        val dx = (a.exactCenterX() - b.exactCenterX()).toDouble()
        val dy = (a.exactCenterY() - b.exactCenterY()).toDouble()
        return kotlin.math.hypot(dx, dy) < maxOf(a.width(), b.width()) * 1.2
    }

    private fun crop(src: Bitmap, r: Rect): Bitmap? {
        val c = Rect(r)
        c.inset(-r.width() / 12, -r.height() / 12)
        if (!c.intersect(0, 0, src.width, src.height)) return null
        return Bitmap.createBitmap(src, c.left, c.top, c.width(), c.height())
    }

    /** Laplacian variance at a fixed width, so scores are comparable. */
    private fun sharpness(src: Bitmap): Double {
        val w = 128
        val h = maxOf(3, src.height * w / src.width)
        val px = IntArray(w * h)
        Bitmap.createScaledBitmap(src, w, h, true).getPixels(px, 0, w, 0, 0, w, h)
        val g = IntArray(px.size) {
            (Color.red(px[it]) * 299 + Color.green(px[it]) * 587 + Color.blue(px[it]) * 114) / 1000
        }
        var sum = 0.0
        var sq = 0.0
        var n = 0
        for (y in 1 until h - 1) for (x in 1 until w - 1) {
            val i = y * w + x
            val v = (4 * g[i] - g[i - 1] - g[i + 1] - g[i - w] - g[i + w]).toDouble()
            sum += v; sq += v * v; n++
        }
        return sq / n - (sum / n) * (sum / n)
    }

    private fun write(bitmap: Bitmap, file: File): Boolean = try {
        file.parentFile?.mkdirs()
        FileOutputStream(file).use { bitmap.compress(Bitmap.CompressFormat.JPEG, 92, it) }
    } catch (e: Exception) {
        Log.e("Pipeline", "save", e); false
    }

    private fun pct(r: Rect, frame: Bitmap) =
        r.width() * r.height() * 100f / (frame.width * frame.height)
    private fun fmt(v: Number) = String.format(Locale.US, "%.2f", v.toDouble())
    private fun stamp() = SimpleDateFormat("yyyyMMdd_HHmmss", Locale.US).format(Date())

    fun close() {
        try {
            plateModel?.close()
        } catch (_: Exception) {}
        try {
            faceDetector.close()
        } catch (_: Exception) {}
        try {
            ocr.close()
        } catch (_: Exception) {}
    }
}

object IndianPlate {
    private val states = ("AN AP AR AS BR CH CG DD DL DN GA GJ HR HP JK JH KA KL LA LD MP MH " +
        "MN ML MZ NL OD OR PB PY RJ SK TN TS TG TR UP UK UA WB").split(" ").toSet()
    private val toDigit = mapOf('O' to '0', 'D' to '0', 'Q' to '0', 'I' to '1', 'L' to '1',
        'Z' to '2', 'A' to '4', 'S' to '5', 'G' to '6', 'T' to '7', 'B' to '8')
    private val toLetter = mapOf('0' to 'O', '1' to 'I', '2' to 'Z', '4' to 'A',
        '5' to 'S', '6' to 'G', '8' to 'B')
    private val standard = Regex("[A-Z]{2}[0-9]{1,2}[A-Z]{0,3}[0-9]{4}")
    private val bharat = Regex("[0-9]{2}BH[0-9]{4}[A-Z]{1,2}")

    fun normalize(raw: String): String? {
        val s = raw.uppercase(Locale.US).filter { it in 'A'..'Z' || it in '0'..'9' }
            .removePrefix("IND")
        if (bharat.matches(s)) return s
        if (s.length in 8..11 && standard.matches(s) && s.take(2) in states) return s
        if (s.length in 8..11) {
            for (district in intArrayOf(2, 1)) {
                var fixes = 0
                val out = StringBuilder()
                s.forEachIndexed { i, c ->
                    val wantDigit = (i >= 2 && i < 2 + district) || i >= s.length - 4
                    val fixed = if (wantDigit) {
                        if (c.isDigit()) c else toDigit[c] ?: c
                    } else {
                        if (c.isLetter()) c else toLetter[c] ?: c
                    }
                    if (fixed != c) fixes++
                    out.append(fixed)
                }
                val p = out.toString()
                if (district == 1 && !p.startsWith("DL")) continue
                if (fixes <= 2 && standard.matches(p) && p.take(2) in states) return p
            }
        }
        // General vehicle plate fallback (e.g. 6 to 12 alphanumeric characters containing letters and digits)
        if (s.length in 6..12 && s.any { it.isDigit() } && s.any { it.isLetter() }) {
            val genRegex = Regex("^[A-Z]{1,3}[0-9]{1,4}[A-Z]{0,3}[0-9]{1,4}$")
            if (genRegex.matches(s)) return s
        }
        return null
    }
}
