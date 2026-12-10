package com.primadex.blogcamera.ui

import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.media.MediaMetadataRetriever
import android.net.Uri
import android.widget.VideoView
import androidx.activity.compose.BackHandler
import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.ExperimentalFoundationApi
import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.combinedClickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.WindowInsets
import androidx.compose.foundation.layout.displayCutout
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.navigationBars
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.statusBarsPadding
import androidx.compose.foundation.layout.systemBars
import androidx.compose.foundation.layout.systemGestures
import androidx.compose.foundation.layout.union
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.layout.windowInsetsPadding
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.grid.GridCells
import androidx.compose.foundation.lazy.grid.LazyVerticalGrid
import androidx.compose.foundation.lazy.grid.items
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.pager.HorizontalPager
import androidx.compose.foundation.pager.rememberPagerState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.ArrowBack
import androidx.compose.material.icons.filled.Check
import androidx.compose.material.icons.filled.Delete
import androidx.compose.material.icons.filled.Description
import androidx.compose.material.icons.filled.LocationOn
import androidx.compose.material.icons.filled.Pause
import androidx.compose.material.icons.filled.PlayArrow
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.Card
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.FilterChip
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Slider
import androidx.compose.material3.Surface
import androidx.compose.material3.Tab
import androidx.compose.material3.TabRow
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.material3.TopAppBar
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableLongStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.compose.ui.viewinterop.AndroidView
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.delay
import kotlinx.coroutines.withContext
import java.io.File
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale

private data class CsvRow(
    val timestamp: String,
    val videoElapsed: String,
    val eventType: String,
    val trackId: String,
    val labelOrPlate: String,
    val subType: String,
    val closenessPx: String,
    val closenessFramePct: String,
    val clarityScore: String,
    val confidence: String,
    val gpsLat: String,
    val gpsLng: String,
    val imagePath: String
)

private data class FaceMeta(
    val label: String,
    val timestamp: String,
    val closenessPct: String,
    val clarity: String
)

@OptIn(ExperimentalMaterial3Api::class, ExperimentalFoundationApi::class)
@Composable
fun GalleryViewer(onDismiss: () -> Unit) {
    var selectedTab by remember { mutableIntStateOf(0) } // 0 Vlogs, 1 Faces, 2 CSV Logs

    val baseDir = LocalContext.current.getExternalFilesDir(null) ?: LocalContext.current.filesDir
    val vlogCamDir = File(baseDir, "VlogCam")
    val vlogsDir = File(vlogCamDir, "Vlogs")
    val facesDir = File(vlogCamDir, "Faces")
    val logsDir = File(vlogCamDir, "Logs")

    var vlogFiles by remember { mutableStateOf(listVideos(vlogsDir)) }
    var faceFiles by remember { mutableStateOf(listFaceImages(facesDir)) }
    var csvFiles by remember { mutableStateOf(listCsvFiles(logsDir)) }

    // Multi-select + delete
    var isMultiSelect by remember { mutableStateOf(false) }
    var selectedFiles by remember { mutableStateOf(emptySet<File>()) }
    var showDeleteConfirm by remember { mutableStateOf(false) }

    var playingVideo by remember { mutableStateOf<File?>(null) }
    var facePagerStart by remember { mutableStateOf<Int?>(null) }
    var viewingCsv by remember { mutableStateOf<File?>(null) }
    var viewingImage by remember { mutableStateOf<File?>(null) }

    fun toggleSelect(file: File) {
        selectedFiles = if (file in selectedFiles) selectedFiles - file else selectedFiles + file
    }

    fun enterSelect(file: File) {
        isMultiSelect = true
        selectedFiles = selectedFiles + file
    }

    fun refreshLists() {
        vlogFiles = listVideos(vlogsDir)
        faceFiles = listFaceImages(facesDir)
        csvFiles = listCsvFiles(logsDir)
    }

    fun performDelete() {
        selectedFiles.forEach { file ->
            try {
                file.delete()
            } catch (_: Exception) {
            }
            // Deleting a video also deletes its linked per-video CSV.
            if (file.extension == "mp4") {
                val linkedCsv = File(logsDir, file.name.removeSuffix(".mp4") + "_log.csv")
                if (linkedCsv.exists()) linkedCsv.delete()
            }
        }
        selectedFiles = emptySet()
        isMultiSelect = false
        refreshLists()
    }

    if (showDeleteConfirm) {
        AlertDialog(
            onDismissRequest = { showDeleteConfirm = false },
            title = { Text("Delete ${selectedFiles.size} item(s)?") },
            text = { Text("This will permanently delete the selected media/logs.") },
            confirmButton = {
                TextButton(onClick = { performDelete(); showDeleteConfirm = false }) {
                    Text("Delete", color = MaterialTheme.colorScheme.error)
                }
            },
            dismissButton = {
                TextButton(onClick = { showDeleteConfirm = false }) { Text("Cancel") }
            }
        )
    }

    if (viewingImage != null) {
        BackHandler { viewingImage = null }
        FullImageScreen(file = viewingImage!!, onClose = { viewingImage = null })
        return
    }
    if (playingVideo != null) {
        BackHandler { playingVideo = null }
        VideoPlayerScreen(file = playingVideo!!, onClose = { playingVideo = null })
        return
    }
    if (facePagerStart != null) {
        BackHandler { facePagerStart = null }
        FacePagerScreen(files = faceFiles, start = facePagerStart!!, onClose = { facePagerStart = null })
        return
    }
    if (viewingCsv != null) {
        BackHandler { viewingCsv = null }
        CsvDetailScreen(csvFile = viewingCsv!!, onClose = { viewingCsv = null }, onImageTap = { viewingImage = it })
        return
    }

    if (isMultiSelect) {
        BackHandler { isMultiSelect = false; selectedFiles = emptySet() }
    } else {
        BackHandler { onDismiss() }
    }

    Surface(
        modifier = Modifier
            .fillMaxSize()
            .windowInsetsPadding(WindowInsets.systemBars.union(WindowInsets.displayCutout)),
        color = MaterialTheme.colorScheme.background
    ) {
        Column(modifier = Modifier.fillMaxSize()) {
            TopAppBar(
                title = { Text(if (isMultiSelect) "${selectedFiles.size} Selected" else "VlogCam Gallery") },
                actions = {
                    if (isMultiSelect) {
                        IconButton(onClick = { if (selectedFiles.isNotEmpty()) showDeleteConfirm = true }) {
                            Icon(Icons.Default.Delete, "Delete", tint = MaterialTheme.colorScheme.error)
                        }
                        TextButton(onClick = { isMultiSelect = false; selectedFiles = emptySet() }) { Text("Cancel") }
                    } else {
                        TextButton(onClick = onDismiss) { Text("Close") }
                    }
                }
            )
            TabRow(selectedTabIndex = selectedTab) {
                Tab(selected = selectedTab == 0, onClick = { selectedTab = 0 }, text = { Text("Vlogs (${vlogFiles.size})") })
                Tab(selected = selectedTab == 1, onClick = { selectedTab = 1 }, text = { Text("Faces (${faceFiles.size})") })
                Tab(selected = selectedTab == 2, onClick = { selectedTab = 2 }, text = { Text("CSV Logs (${csvFiles.size})") })
            }

            when (selectedTab) {
                0 -> VlogsPage(
                    files = vlogFiles,
                    isMultiSelect = isMultiSelect,
                    isSelected = { it in selectedFiles },
                    onTap = { playingVideo = it },
                    onToggle = ::toggleSelect,
                    onLongPress = ::enterSelect
                )
                1 -> FacesPage(
                    files = faceFiles,
                    isMultiSelect = isMultiSelect,
                    isSelected = { it in selectedFiles },
                    onTap = { facePagerStart = it },
                    onToggle = ::toggleSelect,
                    onLongPress = ::enterSelect
                )
                else -> CsvLogsPage(
                    files = csvFiles,
                    isMultiSelect = isMultiSelect,
                    isSelected = { it in selectedFiles },
                    onTap = { viewingCsv = it },
                    onToggle = ::toggleSelect,
                    onLongPress = ::enterSelect
                )
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Vlogs page — videos only
// ---------------------------------------------------------------------------

@OptIn(ExperimentalFoundationApi::class)
@Composable
private fun VlogsPage(
    files: List<File>,
    isMultiSelect: Boolean,
    isSelected: (File) -> Boolean,
    onTap: (File) -> Unit,
    onToggle: (File) -> Unit,
    onLongPress: (File) -> Unit
) {
    if (files.isEmpty()) {
        Box(Modifier.fillMaxSize(), contentAlignment = Alignment.Center) {
            Text("No videos recorded yet", color = Color.Gray)
        }
        return
    }
    LazyColumn(Modifier.fillMaxSize().padding(8.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
        items(files) { file ->
            VideoRow(
                file = file,
                selected = isSelected(file),
                onClick = { if (isMultiSelect) onToggle(file) else onTap(file) },
                onLongClick = { onLongPress(file) }
            )
        }
    }
}

@OptIn(ExperimentalFoundationApi::class)
@Composable
private fun VideoRow(file: File, selected: Boolean, onClick: () -> Unit, onLongClick: () -> Unit) {
    val thumb = rememberVideoThumb(file)
    val duration = rememberVideoDuration(file)
    val date = SimpleDateFormat("dd MMM yyyy HH:mm", Locale.US).format(Date(file.lastModified()))
    Row(
        modifier = Modifier
            .fillMaxWidth()
            .clip(RoundedCornerShape(10.dp))
            .background(if (selected) MaterialTheme.colorScheme.primary.copy(alpha = 0.4f) else Color.DarkGray)
            .border(if (selected) 2.dp else 0.dp, MaterialTheme.colorScheme.primary, RoundedCornerShape(10.dp))
            .combinedClickable(onClick = onClick, onLongClick = onLongClick)
            .padding(10.dp),
        verticalAlignment = Alignment.CenterVertically
    ) {
        Box(
            modifier = Modifier.size(72.dp).clip(RoundedCornerShape(8.dp)).background(Color.Black),
            contentAlignment = Alignment.Center
        ) {
            if (thumb != null) {
                Image(thumb.asImageBitmap(), null, Modifier.fillMaxSize(), contentScale = ContentScale.Crop)
            } else {
                Icon(Icons.Default.PlayArrow, "Play", tint = Color.White)
            }
        }
        Spacer(Modifier.width(10.dp))
        Column(Modifier.weight(1f)) {
            Text(file.name, color = Color.White, style = MaterialTheme.typography.titleSmall)
            Text("Duration: ${formatDuration(duration)}", color = Color.White.copy(0.8f), style = MaterialTheme.typography.bodySmall)
            Text(date, color = Color.White.copy(0.6f), style = MaterialTheme.typography.bodySmall)
        }
        if (selected) {
            Icon(Icons.Default.Check, "Selected", tint = MaterialTheme.colorScheme.primary)
        }
    }
}

@Composable
private fun VideoPlayerScreen(file: File, onClose: () -> Unit) {
    var videoView by remember { mutableStateOf<VideoView?>(null) }
    var isPlaying by remember { mutableStateOf(true) }
    var position by remember { mutableLongStateOf(0L) }
    var duration by remember { mutableLongStateOf(0L) }

    LaunchedEffect(isPlaying) {
        while (isPlaying) {
            position = videoView?.currentPosition?.toLong() ?: 0L
            duration = videoView?.duration?.toLong() ?: 0L
            delay(500)
        }
    }

    Box(Modifier.fillMaxSize().background(Color.Black)) {
        AndroidView(
            factory = { ctx ->
                VideoView(ctx).apply {
                    setVideoURI(Uri.fromFile(file))
                    setOnPreparedListener { mp ->
                        duration = mp.duration.toLong()
                        start()
                        isPlaying = true
                    }
                    setOnCompletionListener { isPlaying = false }
                    videoView = this
                }
            },
            modifier = Modifier.fillMaxSize()
        )

        IconButton(
            onClick = onClose,
            modifier = Modifier
                .align(Alignment.TopStart)
                .statusBarsPadding()
                .padding(8.dp)
                .background(Color.Black.copy(alpha = 0.5f), CircleShape)
        ) {
            Icon(Icons.Default.ArrowBack, "Back", tint = Color.White)
        }

        // Play/Pause + seek bar - responsive with bottom navigation bar insets
        Row(
            modifier = Modifier
                .align(Alignment.BottomCenter)
                .fillMaxWidth()
                .background(Color.Black.copy(alpha = 0.75f))
                .windowInsetsPadding(
                    WindowInsets.navigationBars.union(WindowInsets.displayCutout).union(WindowInsets.systemGestures)
                )
                .padding(horizontal = 12.dp, vertical = 8.dp),
            verticalAlignment = Alignment.CenterVertically
        ) {
            IconButton(onClick = {
                val vv = videoView
                if (vv != null) {
                    if (vv.isPlaying) {
                        vv.pause()
                        isPlaying = false
                    } else {
                        vv.start()
                        isPlaying = true
                    }
                }
            }) {
                Icon(
                    imageVector = if (isPlaying) Icons.Default.Pause else Icons.Default.PlayArrow,
                    contentDescription = if (isPlaying) "Pause" else "Play",
                    tint = Color.White
                )
            }
            Slider(
                value = position.toFloat().coerceIn(0f, duration.toFloat().coerceAtLeast(1f)),
                onValueChange = { v ->
                    videoView?.seekTo(v.toInt())
                    position = v.toLong()
                },
                valueRange = 0f..duration.toFloat().coerceAtLeast(1f),
                modifier = Modifier.weight(1f)
            )
            Text(
                "${formatDuration(position)} / ${formatDuration(duration)}",
                color = Color.White,
                style = MaterialTheme.typography.labelSmall
            )
        }
    }
}

// ---------------------------------------------------------------------------
// Faces page — human face images only
// ---------------------------------------------------------------------------

@OptIn(ExperimentalFoundationApi::class)
@Composable
private fun FacesPage(
    files: List<File>,
    isMultiSelect: Boolean,
    isSelected: (File) -> Boolean,
    onTap: (Int) -> Unit,
    onToggle: (File) -> Unit,
    onLongPress: (File) -> Unit
) {
    if (files.isEmpty()) {
        Box(Modifier.fillMaxSize(), contentAlignment = Alignment.Center) {
            Text("No face images yet", color = Color.Gray)
        }
        return
    }
    LazyVerticalGrid(
        columns = GridCells.Fixed(3),
        modifier = Modifier.fillMaxSize().padding(8.dp),
        horizontalArrangement = Arrangement.spacedBy(8.dp),
        verticalArrangement = Arrangement.spacedBy(8.dp)
    ) {
        items(files.indices.toList()) { index ->
            val file = files[index]
            val selected = isSelected(file)
            val label = file.parentFile?.name ?: ""
            val bmp = rememberFileBitmap(file)
            Box(
                modifier = Modifier
                    .size(110.dp)
                    .clip(RoundedCornerShape(8.dp))
                    .background(if (selected) MaterialTheme.colorScheme.primary.copy(alpha = 0.4f) else Color.DarkGray)
                    .border(if (selected) 2.dp else 0.dp, MaterialTheme.colorScheme.primary, RoundedCornerShape(8.dp))
                    .combinedClickable(
                        onClick = { if (isMultiSelect) onToggle(file) else onTap(index) },
                        onLongClick = { onLongPress(file) }
                    ),
                contentAlignment = Alignment.Center
            ) {
                if (bmp != null) {
                    Image(bmp.asImageBitmap(), null, Modifier.fillMaxSize(), contentScale = ContentScale.Crop)
                }
                Text(
                    label,
                    color = Color.White,
                    style = MaterialTheme.typography.labelSmall,
                    modifier = Modifier
                        .align(Alignment.BottomCenter)
                        .background(Color.Black.copy(alpha = 0.55f))
                        .padding(horizontal = 4.dp, vertical = 2.dp)
                )
                if (selected) {
                    Icon(Icons.Default.Check, "Selected", tint = MaterialTheme.colorScheme.primary, modifier = Modifier.align(Alignment.TopEnd).padding(4.dp))
                }
            }
        }
    }
}

@OptIn(ExperimentalFoundationApi::class)
@Composable
private fun FacePagerScreen(files: List<File>, start: Int, onClose: () -> Unit) {
    val pagerState = rememberPagerState(initialPage = start) { files.size }
    Box(Modifier.fillMaxSize().background(Color.Black)) {
        HorizontalPager(state = pagerState, modifier = Modifier.fillMaxSize()) { page ->
            val file = files[page]
            val meta = faceMeta(file)
            val bmp = rememberFileBitmap(file)
            Box(Modifier.fillMaxSize()) {
                if (bmp != null) {
                    Image(bmp.asImageBitmap(), null, Modifier.fillMaxSize(), contentScale = ContentScale.Fit)
                }
                Column(
                    modifier = Modifier
                        .align(Alignment.BottomCenter)
                        .padding(16.dp)
                        .background(Color.Black.copy(alpha = 0.65f), RoundedCornerShape(10.dp))
                        .padding(12.dp)
                ) {
                    Text("Label: ${meta.label}", color = Color.White, style = MaterialTheme.typography.titleSmall)
                    Text("Closeness: ${meta.closenessPct}%   Clarity: ${meta.clarity}", color = Color.White, style = MaterialTheme.typography.bodySmall)
                    Text("Time: ${meta.timestamp}", color = Color.White, style = MaterialTheme.typography.bodySmall)
                }
            }
        }
        IconButton(
            onClick = onClose,
            modifier = Modifier
                .align(Alignment.TopStart)
                .statusBarsPadding()
                .padding(8.dp)
                .background(Color.Black.copy(alpha = 0.5f), CircleShape)
        ) {
            Icon(Icons.Default.ArrowBack, "Back", tint = Color.White)
        }
    }
}

// ---------------------------------------------------------------------------
// CSV Logs page — per-video CSV files only
// ---------------------------------------------------------------------------

@OptIn(ExperimentalFoundationApi::class)
@Composable
private fun CsvLogsPage(
    files: List<File>,
    isMultiSelect: Boolean,
    isSelected: (File) -> Boolean,
    onTap: (File) -> Unit,
    onToggle: (File) -> Unit,
    onLongPress: (File) -> Unit
) {
    if (files.isEmpty()) {
        Box(Modifier.fillMaxSize(), contentAlignment = Alignment.Center) {
            Text("No CSV logs yet", color = Color.Gray)
        }
        return
    }
    LazyColumn(Modifier.fillMaxSize().padding(8.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
        items(files) { file ->
            CsvFileRow(
                file = file,
                selected = isSelected(file),
                onClick = { if (isMultiSelect) onToggle(file) else onTap(file) },
                onLongClick = { onLongPress(file) }
            )
        }
    }
}

@OptIn(ExperimentalFoundationApi::class)
@Composable
private fun CsvFileRow(file: File, selected: Boolean, onClick: () -> Unit, onLongClick: () -> Unit) {
    val counts = remember(file) { countEvents(file) }
    val videoName = file.name.removeSuffix("_log.csv") + ".mp4"
    val date = SimpleDateFormat("dd MMM yyyy HH:mm", Locale.US).format(Date(file.lastModified()))
    Row(
        modifier = Modifier
            .fillMaxWidth()
            .clip(RoundedCornerShape(10.dp))
            .background(if (selected) MaterialTheme.colorScheme.primary.copy(alpha = 0.4f) else Color.DarkGray)
            .border(if (selected) 2.dp else 0.dp, MaterialTheme.colorScheme.primary, RoundedCornerShape(10.dp))
            .combinedClickable(onClick = onClick, onLongClick = onLongClick)
            .padding(12.dp),
        verticalAlignment = Alignment.CenterVertically
    ) {
        Icon(Icons.Default.Description, null, tint = Color.White)
        Spacer(Modifier.width(10.dp))
        Column(Modifier.weight(1f)) {
            Text(videoName, color = Color.White, style = MaterialTheme.typography.titleSmall)
            Text(date, color = Color.White.copy(0.6f), style = MaterialTheme.typography.bodySmall)
        }
        Text("🚗 ${counts.first}   👤 ${counts.second}", color = Color.White.copy(0.8f), style = MaterialTheme.typography.labelSmall)
        if (selected) {
            Icon(Icons.Default.Check, "Selected", tint = MaterialTheme.colorScheme.primary)
        }
    }
}

@OptIn(ExperimentalMaterial3Api::class)
@Composable
private fun CsvDetailScreen(csvFile: File, onClose: () -> Unit, onImageTap: (File) -> Unit) {
    val rows = remember(csvFile) { parseCsv(csvFile) }
    var filter by remember { mutableStateOf("All") }
    val filtered = remember(rows, filter) { rows.filter { filter == "All" || it.eventType == filter } }

    Column(Modifier.fillMaxSize()) {
        TopAppBar(
            title = { Text(csvFile.name, style = MaterialTheme.typography.titleSmall) },
            navigationIcon = {
                IconButton(onClick = onClose) { Icon(Icons.Default.ArrowBack, "Back") }
            }
        )
        Row(
            Modifier.padding(horizontal = 12.dp, vertical = 8.dp),
            horizontalArrangement = Arrangement.spacedBy(8.dp)
        ) {
            listOf("All", "VEHICLE", "FACE").forEach { f ->
                FilterChip(selected = filter == f, onClick = { filter = f }, label = { Text(f) })
            }
        }
        if (filtered.isEmpty()) {
            Box(Modifier.fillMaxSize(), contentAlignment = Alignment.Center) {
                Text("No rows", color = Color.Gray)
            }
        } else {
            LazyColumn(Modifier.fillMaxSize().padding(8.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
                items(filtered) { row -> CsvRowCard(row, onImageTap) }
            }
        }
    }
}

@Composable
private fun CsvRowCard(row: CsvRow, onImageTap: (File) -> Unit) {
    Card(
        modifier = Modifier.fillMaxWidth(),
        shape = RoundedCornerShape(12.dp),
        colors = androidx.compose.material3.CardDefaults.cardColors(
            containerColor = Color(0xFF1E1E1E)
        )
    ) {
        Row(
            modifier = Modifier.padding(12.dp),
            verticalAlignment = Alignment.CenterVertically
        ) {
            Column(modifier = Modifier.weight(1f)) {
                Row(
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.spacedBy(8.dp)
                ) {
                    val isVeh = row.eventType == "VEHICLE"
                    Surface(
                        shape = CircleShape,
                        color = if (isVeh) Color(0xFFFFC107).copy(alpha = 0.2f) else Color(0xFF00E5FF).copy(alpha = 0.2f),
                        border = BorderStroke(1.dp, if (isVeh) Color(0xFFFFC107) else Color(0xFF00E5FF))
                    ) {
                        Text(
                            text = if (isVeh) "🚗 VEHICLE" else "👤 FACE",
                            color = if (isVeh) Color(0xFFFFC107) else Color(0xFF00E5FF),
                            fontSize = 11.sp,
                            fontWeight = FontWeight.Bold,
                            modifier = Modifier.padding(horizontal = 8.dp, vertical = 2.dp)
                        )
                    }

                    if (row.subType.isNotEmpty()) {
                        Text(
                            text = row.subType,
                            color = Color.White.copy(alpha = 0.7f),
                            style = MaterialTheme.typography.labelSmall
                        )
                    }
                }

                Spacer(modifier = Modifier.height(4.dp))

                Text(
                    text = if (row.eventType == "VEHICLE") "Plate: ${row.labelOrPlate}" else "Label: ${row.labelOrPlate}",
                    style = MaterialTheme.typography.titleMedium,
                    fontWeight = FontWeight.Bold,
                    color = Color.White
                )

                Spacer(modifier = Modifier.height(2.dp))

                Text(
                    text = "Time: ${row.timestamp} (${row.videoElapsed})",
                    style = MaterialTheme.typography.bodySmall,
                    color = Color.White.copy(alpha = 0.6f)
                )

                Row(
                    modifier = Modifier.padding(top = 4.dp),
                    horizontalArrangement = Arrangement.spacedBy(10.dp)
                ) {
                    Text(
                        text = "Closeness: ${row.closenessFramePct}%",
                        style = MaterialTheme.typography.labelSmall,
                        color = Color.White.copy(alpha = 0.8f)
                    )
                    Text(
                        text = "Clarity: ${row.clarityScore}",
                        style = MaterialTheme.typography.labelSmall,
                        color = Color.White.copy(alpha = 0.8f)
                    )
                }

                val lat = row.gpsLat.toDoubleOrNull()
                val lng = row.gpsLng.toDoubleOrNull()
                if (lat != null && lng != null) {
                    val context = LocalContext.current
                    Surface(
                        onClick = { openGoogleMaps(context, lat, lng) },
                        shape = CircleShape,
                        color = Color(0xFF4CAF50).copy(alpha = 0.2f),
                        border = BorderStroke(1.dp, Color(0xFF4CAF50)),
                        modifier = Modifier.padding(top = 6.dp)
                    ) {
                        Row(
                            modifier = Modifier.padding(horizontal = 8.dp, vertical = 3.dp),
                            verticalAlignment = Alignment.CenterVertically
                        ) {
                            Icon(
                                imageVector = Icons.Default.LocationOn,
                                contentDescription = "Maps",
                                tint = Color(0xFF4CAF50),
                                modifier = Modifier.size(13.dp)
                            )
                            Spacer(modifier = Modifier.width(4.dp))
                            Text(
                                text = "Maps (${row.gpsLat.take(6)}, ${row.gpsLng.take(6)})",
                                color = Color.White,
                                fontSize = 11.sp,
                                fontWeight = FontWeight.SemiBold
                            )
                        }
                    }
                }
            }

            val imgFile = remember(row.imagePath) { File(row.imagePath) }
            val bmp = rememberFileBitmap(imgFile)
            if (bmp != null || imgFile.exists()) {
                Box(
                    modifier = Modifier
                        .size(72.dp)
                        .clip(RoundedCornerShape(8.dp))
                        .background(Color.Black)
                        .border(1.5.dp, Color.White.copy(alpha = 0.3f), RoundedCornerShape(8.dp))
                        .clickable { onImageTap(imgFile) },
                    contentAlignment = Alignment.Center
                ) {
                    if (bmp != null) {
                        Image(
                            bitmap = bmp.asImageBitmap(),
                            contentDescription = "Crop Image",
                            modifier = Modifier.fillMaxSize(),
                            contentScale = ContentScale.Crop
                        )
                    } else {
                        Icon(Icons.Default.Description, "File", tint = Color.Gray)
                    }
                    Box(
                        modifier = Modifier
                            .align(Alignment.BottomEnd)
                            .padding(2.dp)
                            .background(Color.Black.copy(alpha = 0.65f), CircleShape)
                            .padding(3.dp)
                    ) {
                        Icon(
                            imageVector = Icons.Default.Check,
                            contentDescription = "Tap to View",
                            tint = Color.White,
                            modifier = Modifier.size(10.dp)
                        )
                    }
                }
            }
        }
    }
}

@Composable
private fun FullImageScreen(file: File, onClose: () -> Unit) {
    val bmp = rememberFileBitmap(file)
    Box(Modifier.fillMaxSize().background(Color.Black)) {
        if (bmp != null) {
            Image(bmp.asImageBitmap(), null, Modifier.fillMaxSize(), contentScale = ContentScale.Fit)
        } else {
            Text("Failed to load image", color = Color.White, modifier = Modifier.align(Alignment.Center))
        }
        IconButton(
            onClick = onClose,
            modifier = Modifier
                .align(Alignment.TopStart)
                .statusBarsPadding()
                .padding(8.dp)
                .background(Color.Black.copy(alpha = 0.5f), CircleShape)
        ) {
            Icon(Icons.Default.ArrowBack, "Back", tint = Color.White)
        }
    }
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

private fun listVideos(dir: File): List<File> =
    dir.listFiles()?.filter { it.isFile && it.extension == "mp4" }?.sortedByDescending { it.lastModified() } ?: emptyList()

private fun listCsvFiles(dir: File): List<File> =
    dir.listFiles()?.filter { it.isFile && it.extension == "csv" }?.sortedByDescending { it.lastModified() } ?: emptyList()

private fun listFaceImages(facesDir: File): List<File> {
    return facesDir.listFiles()
        ?.flatMap { child ->
            when {
                child.isDirectory -> child.listFiles()?.filter { it.isFile && it.extension == "jpg" }?.toList() ?: emptyList()
                child.isFile && child.extension == "jpg" -> listOf(child)
                else -> emptyList()
            }
        }
        ?.sortedByDescending { it.lastModified() }
        ?: emptyList()
}

private fun parseCsv(file: File): List<CsvRow> {
    return try {
        file.readLines().drop(1).mapNotNull { line ->
            val p = line.split(",")
            if (p.size >= 13) {
                CsvRow(
                    timestamp = p[0],
                    videoElapsed = p[1],
                    eventType = p[2],
                    trackId = p[3],
                    labelOrPlate = p[4],
                    subType = p[5],
                    closenessPx = p[6],
                    closenessFramePct = p[7],
                    clarityScore = p[8],
                    confidence = p[9],
                    gpsLat = p[10],
                    gpsLng = p[11],
                    imagePath = p.drop(12).joinToString(",")
                )
            } else null
        }
    } catch (e: Exception) {
        emptyList()
    }
}

private fun countEvents(file: File): Pair<Int, Int> {
    val rows = parseCsv(file)
    return rows.count { it.eventType == "VEHICLE" } to rows.count { it.eventType == "FACE" }
}

private fun faceMeta(file: File): FaceMeta {
    val name = file.nameWithoutExtension
    val parts = name.split("_")
    // Filename: <label>_ID<id>_<yyyyMMdd>_<HHmmss>_<closenessPct>_<clarity>
    return FaceMeta(
        label = file.parentFile?.name ?: parts.getOrElse(0) { "" },
        timestamp = if (parts.size >= 4) parts[2] + "_" + parts[3] else "",
        closenessPct = parts.getOrElse(4) { "" },
        clarity = parts.getOrElse(5) { "" }
    )
}

private fun formatDuration(ms: Long): String {
    val totalSec = ms / 1000
    return String.format(Locale.US, "%02d:%02d", totalSec / 60, totalSec % 60)
}

@Composable
private fun rememberFileBitmap(file: File): Bitmap? {
    var bmp by remember(file) { mutableStateOf<Bitmap?>(null) }
    LaunchedEffect(file) {
        bmp = withContext(Dispatchers.IO) {
            try {
                BitmapFactory.decodeFile(file.absolutePath)
            } catch (e: Exception) {
                null
            }
        }
    }
    return bmp
}

@Composable
private fun rememberVideoThumb(file: File): Bitmap? {
    var bmp by remember(file) { mutableStateOf<Bitmap?>(null) }
    LaunchedEffect(file) {
        bmp = withContext(Dispatchers.IO) {
            try {
                val r = MediaMetadataRetriever()
                r.setDataSource(file.absolutePath)
                val b = r.getFrameAtTime(0, MediaMetadataRetriever.OPTION_CLOSEST_SYNC)
                r.release()
                b
            } catch (e: Exception) {
                null
            }
        }
    }
    return bmp
}

@Composable
private fun rememberVideoDuration(file: File): Long {
    var dur by remember(file) { mutableLongStateOf(0L) }
    LaunchedEffect(file) {
        dur = withContext(Dispatchers.IO) {
            try {
                val r = MediaMetadataRetriever()
                r.setDataSource(file.absolutePath)
                val d = r.extractMetadata(MediaMetadataRetriever.METADATA_KEY_DURATION)?.toLongOrNull() ?: 0L
                r.release()
                d
            } catch (e: Exception) {
                0L
            }
        }
    }
    return dur
}
