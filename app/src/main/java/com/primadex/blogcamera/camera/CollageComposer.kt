package com.primadex.blogcamera.camera

import android.content.ContentValues
import android.content.Context
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.Path
import android.graphics.RectF
import android.net.Uri
import android.os.Environment
import android.provider.MediaStore
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale

/**
 * Phase 4 — merges the two camera frames into a single collage bitmap and saves it
 * to the device gallery via MediaStore.
 */
object CollageComposer {

    fun compose(
        containerWidth: Int,
        containerHeight: Int,
        backBitmap: Bitmap?,
        frontBitmap: Bitmap?,
        backRect: RectF?,
        frontRect: RectF?,
        backRounded: Boolean,
        frontRounded: Boolean,
        cornerRadiusPx: Float
    ): Bitmap {
        val output = Bitmap.createBitmap(containerWidth, containerHeight, Bitmap.Config.ARGB_8888)
        val canvas = Canvas(output)
        canvas.drawColor(Color.BLACK)

        backBitmap?.let { bitmap ->
            val rect = backRect ?: RectF(0f, 0f, containerWidth.toFloat(), containerHeight.toFloat())
            drawInto(canvas, bitmap, rect, rounded = backRounded, cornerRadiusPx = cornerRadiusPx)
        }
        frontBitmap?.let { bitmap ->
            frontRect?.let { rect ->
                drawInto(canvas, bitmap, rect, rounded = frontRounded, cornerRadiusPx = cornerRadiusPx)
            }
        }
        return output
    }

    private fun drawInto(
        canvas: Canvas,
        bitmap: Bitmap,
        rect: RectF,
        rounded: Boolean,
        cornerRadiusPx: Float
    ) {
        if (bitmap.width == 0 || bitmap.height == 0 || rect.width() <= 0f || rect.height() <= 0f) return

        val paint = Paint(Paint.ANTI_ALIAS_FLAG or Paint.FILTER_BITMAP_FLAG)
        if (rounded && cornerRadiusPx > 0f) {
            val path = Path().apply {
                addRoundRect(rect, cornerRadiusPx, cornerRadiusPx, Path.Direction.CW)
            }
            val save = canvas.save()
            canvas.clipPath(path)
            canvas.drawBitmap(bitmap, null, rect, paint)
            canvas.restoreToCount(save)
        } else {
            canvas.drawBitmap(bitmap, null, rect, paint)
        }
    }

    /** Saves the bitmap to Pictures/BlogCamera as a JPEG and returns the content Uri. */
    fun saveToGallery(context: Context, bitmap: Bitmap): Uri? {
        val resolver = context.contentResolver
        val timestamp = SimpleDateFormat("yyyyMMdd_HHmmss", Locale.US).format(Date())
        val displayName = "BlogCamera_$timestamp.jpg"

        val values = ContentValues().apply {
            put(MediaStore.Images.Media.DISPLAY_NAME, displayName)
            put(MediaStore.Images.Media.MIME_TYPE, "image/jpeg")
            put(MediaStore.Images.Media.RELATIVE_PATH, Environment.DIRECTORY_PICTURES + "/BlogCamera")
            put(MediaStore.Images.Media.IS_PENDING, 1)
        }

        val uri = resolver.insert(MediaStore.Images.Media.EXTERNAL_CONTENT_URI, values) ?: return null

        try {
            resolver.openOutputStream(uri)?.use { stream ->
                bitmap.compress(Bitmap.CompressFormat.JPEG, 95, stream)
            } ?: run {
                resolver.delete(uri, null, null)
                return null
            }
            values.clear()
            values.put(MediaStore.Images.Media.IS_PENDING, 0)
            resolver.update(uri, values, null, null)
            return uri
        } catch (e: Exception) {
            resolver.delete(uri, null, null)
            throw e
        }
    }
}
