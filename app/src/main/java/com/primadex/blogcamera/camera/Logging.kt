package com.primadex.blogcamera.camera

import android.content.Context
import android.graphics.Bitmap
import android.location.LocationManager
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale

object CsvLog {
    const val HEADER =
        "timestamp,video_elapsed,event_type,track_id,label_or_plate,sub_type," +
            "closeness_px,closeness_frame_pct,clarity_score,confidence,gps_lat,gps_lng,image_path"

    fun buildRow(
        videoElapsedMs: Long,
        eventType: String,
        trackId: String,
        labelOrPlate: String,
        subType: String,
        closenessPx: String,
        closenessFramePct: String,
        clarityScore: String,
        confidence: String,
        gpsLat: String,
        gpsLng: String,
        imagePath: String
    ): String {
        val timestamp = SimpleDateFormat("HH:mm:ss.SSS", Locale.US).format(Date())
        val elapsed = formatElapsed(videoElapsedMs)
        return listOf(
            timestamp,
            elapsed,
            eventType,
            trackId,
            labelOrPlate,
            subType,
            closenessPx,
            closenessFramePct,
            clarityScore,
            confidence,
            gpsLat,
            gpsLng,
            imagePath
        ).joinToString(",") + "\n"
    }

    fun formatElapsed(ms: Long): String {
        val minutes = ms / 60_000
        val seconds = (ms % 60_000) / 1000
        val millis = ms % 1000
        return String.format(Locale.US, "%02d:%02d.%03d", minutes, seconds, millis)
    }
}

object LocationHelper {
    fun lastKnown(context: Context): Pair<Double, Double>? {
        return try {
            val lm = context.getSystemService(Context.LOCATION_SERVICE) as LocationManager
            val loc = lm.getLastKnownLocation(LocationManager.GPS_PROVIDER)
                ?: lm.getLastKnownLocation(LocationManager.NETWORK_PROVIDER)
            loc?.let { it.latitude to it.longitude }
        } catch (e: Exception) {
            null
        }
    }
}

/**
 * Laplacian variance of a downscaled crop — a fast clarity/sharpness metric.
 * Higher = sharper. Runs off the main thread by callers.
 */
fun laplacianVariance(src: Bitmap): Double {
    return try {
        val w = 64
        val h = 64
        val scaled = Bitmap.createScaledBitmap(src, w, h, true)
        val pixels = IntArray(w * h)
        scaled.getPixels(pixels, 0, w, 0, 0, w, h)

        val gray = IntArray(w * h)
        for (i in pixels.indices) {
            val p = pixels[i]
            val r = (p shr 16) and 0xFF
            val g = (p shr 8) and 0xFF
            val b = p and 0xFF
            gray[i] = (r * 299 + g * 587 + b * 114) / 1000
        }

        var sum = 0.0
        var sumSq = 0.0
        var count = 0
        for (y in 1 until h - 1) {
            for (x in 1 until w - 1) {
                val idx = y * w + x
                val lap = 4 * gray[idx] - gray[idx - 1] - gray[idx + 1] - gray[idx - w] - gray[idx + w]
                sum += lap
                sumSq += (lap * lap).toDouble()
                count++
            }
        }
        if (count == 0) 0.0 else {
            val mean = sum / count
            sumSq / count - mean * mean
        }
    } catch (e: Exception) {
        0.0
    }
}
