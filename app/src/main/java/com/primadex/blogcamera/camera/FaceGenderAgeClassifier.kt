package com.primadex.blogcamera.camera

import android.content.Context
import android.graphics.Bitmap
import org.tensorflow.lite.Interpreter
import java.nio.ByteBuffer
import java.nio.ByteOrder

/**
 * Lightweight real-time gender/age classifier.
 *
 * Expected model (drop into `app/src/main/assets/age_gender.tflite`):
 *   - Input : float32 [1, 64, 64, 3], RGB, pixel values in [0..1]
 *   - Output 0 : float32 [1, 2] gender logits/softmax -> [Male, Female]
 *   - Output 1 (optional) : float32 [1, 1] age in years, or [1, N] age buckets
 *
 * If the model asset is missing or inference fails, [classify] returns null and the
 * caller falls back to a tracking-id heuristic — the app never crashes.
 */
data class GenderAge(val gender: String, val age: Int?, val confidence: Float)

class FaceGenderAgeClassifier(context: Context) {

    private val interpreter: Interpreter? = try {
        Interpreter(loadModelFile(context.applicationContext, MODEL_ASSET))
    } catch (e: Exception) {
        null
    }

    fun isAvailable(): Boolean = interpreter != null

    fun classify(face: Bitmap): GenderAge? {
        val interp = interpreter ?: return null
        return try {
            val resized = Bitmap.createScaledBitmap(face, INPUT_SIZE, INPUT_SIZE, true)
            val input = bitmapToFloatBuffer(resized)

            val genderOut = Array(1) { FloatArray(GENDER_CLASSES) }
            val outputs = HashMap<Int, Any>().apply { put(0, genderOut) }

            val ageOut = if (interp.outputTensorCount >= 2) {
                val shape = interp.getOutputTensor(1).shape()
                val size = if (shape.size >= 2 && shape[1] > 1) shape[1] else 1
                Array(1) { FloatArray(size) }.also { outputs[1] = it }
            } else null

            interp.runForMultipleInputsOutputs(arrayOf(input), outputs)

            val male = genderOut[0][0]
            val female = genderOut[0][1]
            val gender = if (female > male) "Female" else "Male"
            val confidence = maxOf(male, female)

            val age = ageOut?.let { arr ->
                if (arr[0].size > 1) {
                    // Softmax over age buckets -> expected value.
                    var weighted = 0f
                    var total = 0f
                    for (i in arr[0].indices) {
                        weighted += arr[0][i] * i
                        total += arr[0][i]
                    }
                    if (total > 0f) (weighted / total).toInt() else null
                } else {
                    arr[0][0].toInt().takeIf { it > 0 }
                }
            }

            GenderAge(gender, age, confidence)
        } catch (e: Exception) {
            null
        }
    }

    fun close() {
        try {
            interpreter?.close()
        } catch (_: Exception) {
        }
    }

    private fun bitmapToFloatBuffer(bitmap: Bitmap): ByteBuffer {
        val buffer = ByteBuffer.allocateDirect(INPUT_SIZE * INPUT_SIZE * CHANNELS * Float.SIZE_BYTES)
        buffer.order(ByteOrder.nativeOrder())
        val pixels = IntArray(INPUT_SIZE * INPUT_SIZE)
        bitmap.getPixels(pixels, 0, INPUT_SIZE, 0, 0, INPUT_SIZE, INPUT_SIZE)
        for (pixel in pixels) {
            buffer.putFloat(((pixel shr 16) and 0xFF) / 255.0f)
            buffer.putFloat(((pixel shr 8) and 0xFF) / 255.0f)
            buffer.putFloat((pixel and 0xFF) / 255.0f)
        }
        buffer.rewind()
        return buffer
    }

    private fun loadModelFile(context: Context, assetName: String): ByteBuffer {
        val bytes = context.assets.open(assetName).use { it.readBytes() }
        val buffer = ByteBuffer.allocateDirect(bytes.size)
        buffer.order(ByteOrder.nativeOrder())
        buffer.put(bytes)
        buffer.rewind()
        return buffer
    }

    private companion object {
        const val MODEL_ASSET = "age_gender.tflite"
        const val INPUT_SIZE = 64
        const val CHANNELS = 3
        const val GENDER_CLASSES = 2
    }
}
