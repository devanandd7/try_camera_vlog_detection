package com.primadex.blogcamera.camera

import android.content.Context
import android.content.pm.PackageManager
import android.os.Build
import androidx.camera.core.CameraSelector
import androidx.camera.lifecycle.ProcessCameraProvider

/**
 * Phase 1 — hardware-level concurrent camera support detection.
 *
 * A device can stream from two cameras at the same time only if:
 *   1. It advertises [PackageManager.FEATURE_CAMERA_CONCURRENT] (Android 11 / API 30+), and
 *   2. [ProcessCameraProvider.getAvailableConcurrentCameraInfos] contains a combination that
 *      includes both a back-facing and a front-facing camera.
 */
object CameraCapabilities {

    /** Quick, dependency-free hardware flag check (API 30+). */
    fun hasConcurrentCameraFeature(context: Context): Boolean {
        return Build.VERSION.SDK_INT >= Build.VERSION_CODES.R &&
            context.packageManager.hasSystemFeature(PackageManager.FEATURE_CAMERA_CONCURRENT)
    }

    /**
     * Returns the exact back + front [CameraSelector]s that the device can run
     * concurrently, or null when no such combination exists.
     *
     * CameraX exposes concurrent combinations as a list of camera-info groups
     * ([List]<[List]<[androidx.camera.core.CameraInfo]>>). We look for a group
     * that contains both lens facings.
     */
    fun findFrontBackConcurrentPair(provider: ProcessCameraProvider): ConcurrentCameraPair? {
        for (combo in provider.availableConcurrentCameraInfos) {
            val back = combo.firstOrNull { it.lensFacing == CameraSelector.LENS_FACING_BACK }
            val front = combo.firstOrNull { it.lensFacing == CameraSelector.LENS_FACING_FRONT }
            if (back != null && front != null) {
                return ConcurrentCameraPair(
                    backSelector = back.cameraSelector,
                    frontSelector = front.cameraSelector
                )
            }
        }
        return null
    }
}

data class ConcurrentCameraPair(
    val backSelector: CameraSelector,
    val frontSelector: CameraSelector
)
