package com.primadex.blogcamera.camera

import ai.onnxruntime.OnnxJavaType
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
import com.primadex.blogcamera.ui.DetectedFaceInfo
import com.primadex.blogcamera.ui.DetectedVehicleInfo
import java.io.File
import java.io.FileOutputStream
import java.nio.ByteBuffer
import java.nio.FloatBuffer
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import java.util.concurrent.Executors
import java.util.concurrent.TimeUnit

// Tune these after testing on real rides.
private const val MIN_FACE_PX = 100          // face width in full frame
private const val MIN_FACE_SHARP = 40.0
private const val FACE_HITS = 3              // frames before saving
private const val PLATE_CONF = 0.35f         // OCR + pattern check removes junk
private const val MIN_PLATE_PX = 60
private const val SURE_CONF = 0.95f          // one read this sure is enough
private const val AGREE_CONF = 0.60f         // two matching reads
private const val LEFT_CONF = 0.80f          // vehicle left after a single read
private const val TRACK_TTL_MS = 800L
private const val SHOW_MS = 300L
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
        Log.w("DetectionPipeline", "plate_detector.onnx asset not found: ${e.message}")
        null
    }
    private val faceDetector = FaceDetection.getClient(
        FaceDetectorOptions.Builder()
            .setPerformanceMode(FaceDetectorOptions.PERFORMANCE_MODE_FAST)
            .setLandmarkMode(FaceDetectorOptions.LANDMARK_MODE_ALL)
            .setClassificationMode(FaceDetectorOptions.CLASSIFICATION_MODE_ALL)
            .setMinFaceSize(0.08f)
            .enableTracking()
            .build()
    )
    private val ocrModel: OrtSession? = try {
        val bytes = context.assets.open("indian_ocr.onnx").use { it.readBytes() }
        env.createSession(bytes, OrtSession.SessionOptions().apply { setIntraOpNumThreads(2) })
    } catch (e: Exception) {
        Log.w("DetectionPipeline", "indian_ocr.onnx asset not found: ${e.message}")
        null
    }

    private class FaceTrack(var hits: Int = 0, var seen: Long = 0)
    private class Read(
        var count: Int = 0, var score: Float = 0f, var conf: Float = 0f,
        var crop: Bitmap? = null, var width: Int = 0, var height: Int = 0, var pct: Float = 0f
    )
    private class PlateTrack(var box: Rect, var seen: Long) {
        var vx = 0f
        var vy = 0f
        val reads = HashMap<String, Read>()
        fun best() = reads.entries.maxByOrNull { it.value.score }
    }

    private val faceTracks = HashMap<Int, FaceTrack>()
    private val plateTracks = mutableListOf<PlateTrack>()
    private var zoomPass = false

    // Faces and plates never wait for each other.
    private val faceThread = Executors.newSingleThreadExecutor()
    private val plateThread = Executors.newSingleThreadExecutor()
    @Volatile private var faceBusy = false
    @Volatile private var plateBusy = false
    @Volatile private var lastFaces = emptyList<DetectedFaceInfo>()
    @Volatile private var lastPlates = emptyList<DetectedVehicleInfo>()

    fun canAccept() = !faceBusy || !plateBusy

    /** [screen] is oriented like the preview. [extraRotation] makes it upright in the real world. */
    fun submit(
        screen: Bitmap, extraRotation: Int, save: Boolean,
        lockedFaces: MutableSet<Int>, lockedPlates: MutableSet<String>,
        gpsLat: String = "", gpsLng: String = "",
        onResult: (PipelineResult) -> Unit
    ) {
        val turn = Matrix().apply { postRotate(extraRotation.toFloat()) }
        val bounds = RectF(0f, 0f, screen.width.toFloat(), screen.height.toFloat())
        turn.mapRect(bounds)
        turn.postTranslate(-bounds.left, -bounds.top)
        val world = if (extraRotation == 0) screen else Bitmap.createBitmap(
            screen, 0, 0, screen.width, screen.height,
            Matrix().apply { postRotate(extraRotation.toFloat()) }, true
        )
        val back = Matrix().also { turn.invert(it) }
        val toScreen = { r: Rect ->
            Rect().also { out -> RectF(r).apply { back.mapRect(this) }.round(out) }
        }
        val now = SystemClock.elapsedRealtime()

        if (!plateBusy) {
            plateBusy = true
            plateThread.execute {
                val saved = mutableListOf<SavedHit>()
                try {
                    lastPlates = plates(world, save, lockedPlates, saved, toScreen, now, gpsLat, gpsLng)
                    onResult(PipelineResult(lastFaces, lastPlates, saved))
                    Log.d("PipelineSpeed", "plate=${SystemClock.elapsedRealtime() - now}ms")
                } catch (e: Exception) {
                    Log.e("Pipeline", "plate", e)
                } finally {
                    plateBusy = false
                }
            }
        }
        if (!faceBusy) {
            faceBusy = true
            faceThread.execute {
                val saved = mutableListOf<SavedHit>()
                try {
                    faceTracks.values.removeAll { now - it.seen > TRACK_TTL_MS }
                    lastFaces = faces(world, save, lockedFaces, saved, toScreen, now, gpsLat, gpsLng)
                    onResult(PipelineResult(lastFaces, lastPlates, saved))
                    Log.d("PipelineSpeed", "face=${SystemClock.elapsedRealtime() - now}ms")
                } catch (e: Exception) {
                    Log.e("Pipeline", "face", e)
                } finally {
                    faceBusy = false
                }
            }
        }
    }

    private fun faces(
        world: Bitmap, save: Boolean, locked: MutableSet<Int>, saved: MutableList<SavedHit>,
        toScreen: (Rect) -> Rect, now: Long, gpsLat: String = "", gpsLng: String = ""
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
            if (!(eyeY < nose.y && nose.y < mouth.y) || eyeGap !in 0.2f..0.7f || ratio !in 0.6f..1.4f)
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
                    val gpsSuffix = if (gpsLat.isNotBlank() && gpsLng.isNotBlank()) "_GPS_${gpsLat}_${gpsLng}" else ""
                    val file = File(dir, "${label}_ID${id}_${stamp()}_${fmt(pct)}_${fmt(sharp)}${gpsSuffix}.jpg")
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
        toScreen: (Rect) -> Rect, now: Long, gpsLat: String = "", gpsLng: String = ""
    ): List<DetectedVehicleInfo> {
        // Every second pass looks at the centre only, so far plates look bigger.
        zoomPass = !zoomPass
        val found = if (zoomPass) {
            val x = world.width / 5
            val y = world.height / 5
            val centre = Bitmap.createBitmap(world, x, y, world.width - 2 * x, world.height - 2 * y)
            detectPlates(centre).map { (r, c) -> Rect(r).apply { offset(x, y) } to c }
        } else detectPlates(world)

        for ((box, _) in found) {
            val track = plateTracks.filter { it.seen != now }
                .minByOrNull { distance(it, box, now) }
                ?.takeIf { distance(it, box, now) < box.width() * 2.0 }
                ?: PlateTrack(box, now).also { plateTracks.add(it) }
            val dt = (now - track.seen).toFloat()
            if (dt > 0) {
                track.vx = (box.exactCenterX() - track.box.exactCenterX()) / dt
                track.vy = (box.exactCenterY() - track.box.exactCenterY()) / dt
            }
            track.box = box
            track.seen = now

            if (box.width() < MIN_PLATE_PX) continue
            if (track.best()?.key?.let { it in locked } == true) continue   // already saved
            val crop = crop(world, box) ?: continue
            val (text, conf) = readPlate(crop) ?: continue
            val read = track.reads.getOrPut(text) { Read() }
            read.count++
            read.score += conf
            if (conf > read.conf) {
                read.conf = conf; read.crop = crop; read.pct = pct(box, world)
                read.width = box.width(); read.height = box.height()
            }
            val best = track.best()!!
            val sure = best.value.conf >= SURE_CONF ||
                (best.value.count >= 2 && best.value.conf >= AGREE_CONF)
            if (sure && save) savePlate(best.key, best.value, locked, saved, gpsLat, gpsLng)
        }

        // Vehicle has left the frame: keep its best read if it was good enough.
        plateTracks.removeAll { t ->
            val gone = now - t.seen > TRACK_TTL_MS
            if (gone && save) t.best()?.let {
                if (it.value.conf >= LEFT_CONF) savePlate(it.key, it.value, locked, saved, gpsLat, gpsLng)
            }
            gone
        }

        return plateTracks.filter { now - it.seen <= SHOW_MS }.map {
            // Move the box to where the plate is now, not where it was when the frame was taken.
            val ahead = (SystemClock.elapsedRealtime() - it.seen).coerceAtMost(300L)
            val predicted = Rect(it.box).apply {
                offset((it.vx * ahead).toInt(), (it.vy * ahead).toInt())
            }
            DetectedVehicleInfo(toScreen(predicted), it.best()?.key ?: "reading…", "Vehicle")
        }
    }

    private fun savePlate(
        text: String, read: Read, locked: MutableSet<String>, saved: MutableList<SavedHit>,
        gpsLat: String = "", gpsLng: String = ""
    ) {
        // Skip repeats that differ by only one character.
        if (locked.any { old -> old.length == text.length && old.indices.count { old[it] != text[it] } <= 1 }) return
        val image = read.crop ?: return
        val gpsSuffix = if (gpsLat.isNotBlank() && gpsLng.isNotBlank()) "_GPS_${gpsLat}_${gpsLng}" else ""
        val file = File(baseDir,
            "Vehicles/Plate_${text}_${stamp()}_${fmt(read.pct)}_${fmt(read.conf)}${gpsSuffix}.jpg")
        if (write(image, file)) {
            locked.add(text)
            saved += SavedHit(false, text, file, read.width, read.height,
                read.pct, sharpness(image), read.conf, -1, null)
        }
    }

    /** Distance from where the track should be by now. */
    private fun distance(t: PlateTrack, box: Rect, now: Long): Double {
        val dt = now - t.seen
        return kotlin.math.hypot(
            (box.exactCenterX() - (t.box.exactCenterX() + t.vx * dt)).toDouble(),
            (box.exactCenterY() - (t.box.exactCenterY() + t.vy * dt)).toDouble()
        )
    }

    private fun detectPlates(src: Bitmap): List<Pair<Rect, Float>> {
        val model = plateModel
        if (model != null) {
            try {
                val list = detectPlatesOnnx(src, model)
                if (list.isNotEmpty()) return list
            } catch (e: Exception) {
                Log.w("DetectionPipeline", "ONNX plate_detector error: ${e.message}")
            }
        }
        // Fallback candidate region when plate_detector.onnx asset is missing
        val w = src.width
        val h = src.height
        return listOf(
            Rect(w / 6, h / 3, w * 5 / 6, h * 5 / 6) to 0.70f,
            Rect(w / 4, h / 2, w * 3 / 4, h * 4 / 5) to 0.70f
        )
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
                // Rows: batch, x1, y1, x2, y2, class, score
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

    /** Indian plate model: input uint8 [1,64,128,3] RGB, output [1,10,37]. */
    private fun readPlate(crop: Bitmap): Pair<String, Float>? {
        val model = ocrModel ?: return null
        val px = IntArray(128 * 64)
        Bitmap.createScaledBitmap(crop, 128, 64, true).getPixels(px, 0, 128, 0, 0, 128, 64)
        val input = ByteBuffer.allocateDirect(px.size * 3)
        for (p in px) {
            input.put((p shr 16).toByte()); input.put((p shr 8).toByte()); input.put(p.toByte())
        }
        input.rewind()
        val alphabet = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ_"
        return OnnxTensor.createTensor(env, input, longArrayOf(1, 64, 128, 3), OnnxJavaType.UINT8).use { tensor ->
            model.run(mapOf("input" to tensor)).use { output ->
                val probs = (output.get(0) as OnnxTensor).floatBuffer
                val text = StringBuilder()
                var lowest = 1f
                repeat(10) {
                    var best = 0
                    var value = -1f
                    for (i in alphabet.indices) {
                        val v = probs.get()
                        if (v > value) { value = v; best = i }
                    }
                    lowest = minOf(lowest, value)
                    if (alphabet[best] != '_') text.append(alphabet[best])
                }
                val plate = IndianPlate.normalize(text.toString())
                Log.d("PlateOCR", "width=${crop.width} raw=$text conf=$lowest ok=$plate")
                plate?.let { it to lowest }
            }
        }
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
            faceThread.shutdown()
            plateThread.shutdown()
            faceThread.awaitTermination(2, TimeUnit.SECONDS)
            plateThread.awaitTermination(2, TimeUnit.SECONDS)
        } catch (_: Exception) {}
        try {
            plateModel?.close()
        } catch (_: Exception) {}
        try {
            ocrModel?.close()
        } catch (_: Exception) {}
        try {
            faceDetector.close()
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
        if (s.length !in 8..11) return null
        if (standard.matches(s) && s.take(2) in states) return s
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
        return null
    }
}
