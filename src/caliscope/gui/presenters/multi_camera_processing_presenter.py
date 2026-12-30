"""Presenter for multi-camera synchronized video processing.

Coordinates batch processing of synchronized video to extract 2D landmarks.
Wraps process_synchronized_recording() with Qt signals for UI integration.

This is a "scratchpad" presenter - processing results are transient until
emitted to the Coordinator for persistence.
"""

import copy
import logging
import time
from enum import Enum, auto

import numpy as np
from numpy.typing import NDArray
from PySide6.QtCore import QObject, Qt, Signal

from caliscope.cameras.camera_array import CameraData
from caliscope.core.coverage_analysis import (
    ExtrinsicCoverageReport,
    analyze_multi_camera_coverage,
)
from caliscope.core.point_data import ImagePoints
from caliscope.core.workflow_status import WorkspaceIssue
from caliscope.core.workspace_paths import VideoSet
from caliscope.core.process_synchronized_recording import (
    FrameData,
    get_initial_thumbnails,
    process_synchronized_recording,
)
from caliscope.recording.synchronized_timestamps import SynchronizedTimestamps
from caliscope.task_manager.cancellation import CancellationToken
from caliscope.task_manager.task_handle import TaskHandle
from caliscope.task_manager.task_manager import TaskManager
from caliscope.task_manager.task_state import TaskState
from caliscope.tracker import Tracker
from caliscope.workspace_guide import WorkspaceGuide

logger = logging.getLogger(__name__)


class MultiCameraProcessingState(Enum):
    """Workflow states for multi-camera processing.

    States are computed from internal reality, not stored separately.
    This prevents state/reality divergence.
    """

    UNCONFIGURED = auto()  # Missing required inputs
    READY = auto()  # Can start processing
    PROCESSING = auto()  # Background task running
    COMPLETE = auto()  # Results available


class MultiCameraProcessingPresenter(QObject):
    """Presenter for multi-camera synchronized video processing.

    Manages the extraction of 2D landmarks from synchronized multi-camera
    video recordings. Provides rotation control per camera and throttled
    thumbnail updates during processing.

    Signals:
        state_changed: Emitted when computed state changes. View updates UI.
        progress_updated: Emitted during processing with (current, total, percent, eta_string).
        thumbnail_updated: Emitted when a camera thumbnail is updated (cam_id, frame, points or None).
        processing_complete: Emitted when processing finishes successfully.
            Contains (ImagePoints, ExtrinsicCoverageReport, Tracker).
        processing_failed: Emitted when processing fails. Contains error message.

    Usage:
        presenter = MultiCameraProcessingPresenter(task_manager, tracker, workspace_guide)
        presenter.set_extrinsic_source()
        presenter.set_cameras(cameras)
        presenter.start_processing()  # Emits progress_updated during work
        # On completion: processing_complete emitted with results
    """

    # State signals
    state_changed = Signal(MultiCameraProcessingState)

    # Progress signals
    progress_updated = Signal(int, int, int, str)  # (current, total, percent, eta_string)
    thumbnail_updated = Signal(int, object, object)  # (cam_id, NDArray frame, PointPacket | None)
    coverage_updated = Signal(object)  # (NDArray[np.int64] matrix, list[int] cam_ids)

    # Completion signals
    processing_complete = Signal(object, object, object)  # (ImagePoints, ExtrinsicCoverageReport, Tracker)
    processing_failed = Signal(str)  # error message

    # Rotation signals
    rotation_changed = Signal(int, int)  # (cam_id, rotation_count)

    # Workspace signals
    cameras_changed = Signal()  # Camera set replaced; view rebuilds its cards
    video_missing = Signal(int)  # (cam_id) whose cam_N.mp4 is absent

    # Thumbnail throttle interval (seconds)
    THUMBNAIL_INTERVAL = 0.1  # ~10 FPS
    COVERAGE_INTERVAL = 0.5  # seconds between coverage heatmap updates

    def __init__(
        self,
        task_manager: TaskManager,
        tracker: Tracker,
        workspace_guide: WorkspaceGuide,
        parent: QObject | None = None,
    ) -> None:
        """Initialize the presenter.

        Args:
            task_manager: TaskManager for background processing
            tracker: Tracker for 2D point extraction
            workspace_guide: Shared filesystem assessment gateway
            parent: Optional Qt parent
        """
        super().__init__(parent)

        self._task_manager = task_manager
        self._tracker = tracker
        self._workspace_guide = workspace_guide

        # Configuration state (set externally)
        self._use_extrinsic_source: bool = False
        self._explicit_video_set: VideoSet | None = None
        self._cameras: dict[int, CameraData] = {}

        # Processing state (managed internally)
        self._task_handle: TaskHandle | None = None
        self._result: ImagePoints | None = None
        self._coverage_report: ExtrinsicCoverageReport | None = None

        # Thumbnail state
        self._thumbnails: dict[int, NDArray[np.uint8]] = {}
        self._last_thumbnail_time: float = 0.0
        # Bumped when the recording dir or camera set changes, so thumbnail
        # loads submitted for the old configuration are ignored on arrival.
        self._thumbnail_generation: int = 0

        # ETA and coverage state
        self._processing_start_time: float = 0.0
        self._last_coverage_time: float = 0.0

        # Incremental coverage matrix — updated per sync index, never rebuilt
        self._coverage_matrix: np.ndarray | None = None
        self._coverage_cam_ids: list[int] = []
        self._coverage_cam_id_to_index: dict[int, int] = {}

    # -------------------------------------------------------------------------
    # Public Properties
    # -------------------------------------------------------------------------

    def _is_task_active(self) -> bool:
        """True if a task is submitted and not yet finished.

        Includes both PENDING (just submitted, worker thread not yet running)
        and RUNNING states. This prevents the race condition where checking
        only RUNNING misses the window between submit() and worker start.
        """
        return self._task_handle is not None and self._task_handle.state in (
            TaskState.PENDING,
            TaskState.RUNNING,
        )

    def _is_source_configured(self) -> bool:
        return self._use_extrinsic_source or self._explicit_video_set is not None

    def _current_video_set(self) -> VideoSet | None:
        if self._use_extrinsic_source:
            return self._workspace_guide.extrinsic_video_set()
        return self._explicit_video_set

    @property
    def state(self) -> MultiCameraProcessingState:
        """Compute current state from internal reality - never stale."""
        if self._result is not None:
            return MultiCameraProcessingState.COMPLETE

        if self._is_task_active():
            return MultiCameraProcessingState.PROCESSING

        if not self._is_source_configured() or not self._cameras or self.missing_video_cam_ids:
            return MultiCameraProcessingState.UNCONFIGURED

        return MultiCameraProcessingState.READY

    @property
    def missing_video_cam_ids(self) -> list[int]:
        """Configured cameras whose video file is absent from the active source."""
        if self._use_extrinsic_source:
            return list(self._workspace_guide.assess_extrinsic_videos(self._cameras).missing_camera_ids)
        if self._explicit_video_set is None:
            return []
        return sorted(
            cam_id
            for cam_id in self._cameras
            if (path := self._explicit_video_set.videos.get(cam_id)) is None or not path.is_file()
        )

    @property
    def workspace_issues(self) -> tuple[WorkspaceIssue, ...]:
        """Everything the video feedback label should say about the active source."""
        if self._use_extrinsic_source:
            return self._workspace_guide.assess_extrinsic_videos(self._cameras).issues
        if self._explicit_video_set is None:
            return ()
        issues: list[WorkspaceIssue] = []
        for cam_id in self.missing_video_cam_ids:
            path = self._explicit_video_set.videos.get(cam_id)
            display = self._workspace_guide.display_path(path) if path is not None else f"cam_{cam_id}.mp4"
            issues.append(
                WorkspaceIssue(
                    code="missing_camera_video",
                    message=f"Missing video for camera {cam_id}: {display}.",
                    relative_path=display,
                )
            )
        return tuple(issues)

    @property
    def video_set(self) -> VideoSet | None:
        """Currently active resolved VideoSet."""
        return self._current_video_set()

    @property
    def cameras(self) -> dict[int, CameraData]:
        """Current camera configuration (copy)."""
        return dict(self._cameras)

    @property
    def result(self) -> ImagePoints | None:
        """Processing result (ImagePoints) if complete."""
        return self._result

    @property
    def coverage_report(self) -> ExtrinsicCoverageReport | None:
        """Coverage analysis report if processing complete."""
        return self._coverage_report

    @property
    def thumbnails(self) -> dict[int, NDArray[np.uint8]]:
        """Current thumbnails by cam_id (copy)."""
        return dict(self._thumbnails)

    # -------------------------------------------------------------------------
    # Configuration Methods
    # -------------------------------------------------------------------------

    def set_extrinsic_source(self) -> None:
        """Configure the presenter to follow the workspace's extrinsic video source."""
        if self.state == MultiCameraProcessingState.PROCESSING:
            logger.warning("Cannot change video source while processing")
            return

        self._use_extrinsic_source = True
        self._explicit_video_set = None
        self._reset_results()
        self._reset_thumbnails()
        self._emit_state_changed()

    def set_video_source(self, video_set: VideoSet) -> None:
        """Configure the presenter with an explicit resolved VideoSet."""
        if self.state == MultiCameraProcessingState.PROCESSING:
            logger.warning("Cannot change video source while processing")
            return

        self._use_extrinsic_source = False
        self._explicit_video_set = video_set
        self._reset_results()
        self._reset_thumbnails()
        self._emit_state_changed()

    def set_cameras(self, cameras: dict[int, CameraData]) -> None:
        """Set the camera configuration.

        Makes a shallow copy of the cameras dict. Resets any existing results
        and loads initial thumbnails.

        Args:
            cameras: Camera data by cam_id
        """
        if self.state == MultiCameraProcessingState.PROCESSING:
            logger.warning("Cannot change cameras while processing")
            return

        # Copy each camera: set_rotation() must not mutate the coordinator's
        # CameraData, or persist_camera_rotation() sees no change and skips the save.
        self._cameras = {cam_id: copy.copy(cam) for cam_id, cam in cameras.items()}
        self._reset_results()
        self._reset_thumbnails()
        self.cameras_changed.emit()
        self._emit_state_changed()

    def refresh_from_workspace(self) -> None:
        """Re-read which camera videos exist after the workspace changed.

        Drops thumbnails for videos that disappeared, loads thumbnails for
        videos that appeared, and re-emits state so the view follows the files.
        """
        if self.state == MultiCameraProcessingState.PROCESSING or not self._is_source_configured():
            return

        missing = set(self.missing_video_cam_ids)
        for cam_id in missing:
            self._thumbnails.pop(cam_id, None)
            self.video_missing.emit(cam_id)

        to_load = {
            cam_id: cam
            for cam_id, cam in self._cameras.items()
            if cam_id not in missing and cam_id not in self._thumbnails
        }
        if to_load:
            self._load_thumbnails(to_load)

        self._emit_state_changed()

    # -------------------------------------------------------------------------
    # Rotation Control
    # -------------------------------------------------------------------------

    def set_rotation(self, cam_id: int, rotation_count: int) -> None:
        """Set the rotation for a camera.

        Updates the local camera copy and emits rotation_changed for coordinator
        to persist. Rotation affects both display orientation and tracker input.

        Args:
            cam_id: Camera ID
            rotation_count: Rotation in 90° increments (0=0°, 1=90°, 2=180°, 3=270°)
        """
        # Belt-and-suspenders guard: buttons are disabled, but prevent API misuse
        if self.state == MultiCameraProcessingState.PROCESSING:
            logger.warning("Cannot change rotation while processing")
            return

        if cam_id not in self._cameras:
            logger.warning(f"Cannot set rotation: cam_id {cam_id} not in cameras")
            return

        # Normalize to 0-3 range
        normalized = rotation_count % 4

        self._cameras[cam_id].rotation_count = normalized

        # Signal for coordinator persistence
        self.rotation_changed.emit(cam_id, normalized)

        # Refresh thumbnail to show new orientation
        self._refresh_thumbnail(cam_id)

        logger.debug(f"Rotation set: cam_id {cam_id} -> {normalized * 90}°")

    # -------------------------------------------------------------------------
    # Processing Control
    # -------------------------------------------------------------------------

    def start_processing(self, subsample: int = 1) -> None:
        """Start background processing.

        Constructs SynchronizedTimestamps synchronously at the boundary before
        submitting the worker task. A ValueError from timestamp construction
        (e.g., incompatible frame counts) is emitted via processing_failed
        immediately -- no state transition to PROCESSING.

        Args:
            subsample: Process every Nth sync index (1 = all)
        """
        if self.state != MultiCameraProcessingState.READY:
            logger.warning(f"Cannot start processing in state {self.state}")
            return

        video_set = self._current_video_set()
        if video_set is None:
            logger.error("video source is not configured, cannot start")
            return

        logger.info("Starting multi-camera processing")

        # Capture values for closure
        cameras = dict(self._cameras)
        tracker = self._tracker
        cam_ids = list(cameras.keys())

        # Construct timestamps synchronously at the boundary (Amendment 6).
        # ValueError / FileNotFoundError means incompatible or missing files -- emit failure and stay READY.
        try:
            synced_timestamps = SynchronizedTimestamps.from_video_set(video_set, cam_ids)
        except (ValueError, FileNotFoundError) as e:
            logger.error(f"Cannot load timestamps: {e}")
            self.processing_failed.emit(str(e))
            return

        # Clear previous results only after successful timestamp construction
        self._reset_results()

        self._processing_start_time = time.time()
        self._last_coverage_time = 0.0

        # Initialize incremental coverage matrix
        cam_ids = sorted(cameras.keys())
        self._coverage_cam_ids = cam_ids
        self._coverage_cam_id_to_index = {cid: idx for idx, cid in enumerate(cam_ids)}
        n = len(cam_ids)
        self._coverage_matrix = np.zeros((n, n), dtype=np.int64)

        def worker(token: CancellationToken, handle: TaskHandle) -> ImagePoints:
            return process_synchronized_recording(
                video_paths=video_set.videos,
                cameras=cameras,
                tracker=tracker,
                synced_timestamps=synced_timestamps,
                subsample=subsample,
                on_progress=self._on_progress,
                on_frame_data=self._on_frame_data,
                token=token,
            )

        self._task_handle = self._task_manager.submit(
            worker,
            name="Multi-camera processing",
            auto_start=False,
        )
        # Use QueuedConnection - TaskHandle signals emitted from worker threads
        self._task_handle.completed.connect(
            self._on_processing_complete,
            Qt.ConnectionType.QueuedConnection,
        )
        self._task_handle.failed.connect(
            self._on_processing_failed,
            Qt.ConnectionType.QueuedConnection,
        )
        self._task_handle.cancelled.connect(
            self._on_processing_cancelled,
            Qt.ConnectionType.QueuedConnection,
        )
        self._task_manager.start_task(self._task_handle.task_id)

        self._emit_state_changed()

    def cancel_processing(self) -> None:
        """Cancel the current processing task."""
        if self._is_task_active() and self._task_handle is not None:
            logger.info("Cancelling multi-camera processing")
            self._task_handle.cancel()

    def reset(self) -> None:
        """Reset to READY state, clearing results.

        Does not clear configuration (recording_dir, cameras).
        """
        if self.state == MultiCameraProcessingState.PROCESSING:
            logger.warning("Cannot reset while processing - cancel first")
            return

        self._reset_results()
        self._emit_state_changed()

    # -------------------------------------------------------------------------
    # Lifecycle
    # -------------------------------------------------------------------------

    def update_tracker(self, tracker: Tracker) -> None:
        """Update tracker for next processing run.

        Hot-swaps the tracker reference when charuco config changes. Clears
        any existing results (old tracker's point IDs are stale).

        Cannot be called during PROCESSING state - must cancel first.

        Args:
            tracker: New tracker to use for subsequent processing.
        """
        if self.state == MultiCameraProcessingState.PROCESSING:
            logger.warning("Cannot update tracker while processing")
            return

        self._tracker = tracker
        self._reset_results()
        logger.info("Tracker updated, cleared previous results")
        self._emit_state_changed()

    def cleanup(self) -> None:
        """Clean up resources. Call before discarding presenter."""
        if self._is_task_active() and self._task_handle is not None:
            self._task_handle.cancel()

    # -------------------------------------------------------------------------
    # Private: Callbacks
    # -------------------------------------------------------------------------

    def _on_progress(self, current: int, total: int) -> None:
        """Progress callback from process_synchronized_recording.

        Called from worker thread. Thread-safe because progress_updated
        is a Qt signal (cross-thread emission handled by Qt event loop).
        """
        percent = int(100 * current / total) if total > 0 else 0

        # ETA computation (wait 3 seconds for rate to stabilize)
        elapsed = time.time() - self._processing_start_time
        eta_str = ""
        if elapsed > 3.0 and current > 0:
            rate = current / elapsed
            remaining = max(0.0, (total - current) / rate)
            minutes, seconds = divmod(int(remaining), 60)
            eta_str = f" — ~{minutes}:{seconds:02d} remaining"

        self.progress_updated.emit(current, total, percent, eta_str)

    def _on_frame_data(self, sync_index: int, frame_data: dict[int, FrameData]) -> None:
        """Frame data callback from process_synchronized_recording.

        Called from worker thread. Accumulator state is not protected by
        locks because this callback is guaranteed single-threaded by the
        processing function's contract (callbacks are invoked from the
        main worker thread, never from pool threads).

        Throttled thumbnail emission at ~10 FPS.
        Incremental coverage matrix update on every call.
        Coverage signal emission throttled to COVERAGE_INTERVAL.
        """
        now = time.time()

        # --- Incremental coverage matrix update (cheap, every call) ---
        if self._coverage_matrix is not None:
            # Collect which cameras saw each keypoint at this sync_index
            point_cameras: dict[tuple[int, int], list[int]] = {}
            for cam_id, data in frame_data.items():
                if data.points is not None and len(data.points.keypoint_id) > 0:
                    for oid, kid in zip(data.points.object_id, data.points.keypoint_id):
                        point_cameras.setdefault((int(oid), int(kid)), []).append(cam_id)

            # Increment pairwise counts
            for pid, cam_list in point_cameras.items():
                cam_list_sorted = sorted(cam_list)
                for i, cam_id_i in enumerate(cam_list_sorted):
                    for cam_id_j in cam_list_sorted[i:]:
                        if cam_id_i in self._coverage_cam_id_to_index and cam_id_j in self._coverage_cam_id_to_index:
                            idx_i = self._coverage_cam_id_to_index[cam_id_i]
                            idx_j = self._coverage_cam_id_to_index[cam_id_j]
                            self._coverage_matrix[idx_i, idx_j] += 1
                            if idx_i != idx_j:
                                self._coverage_matrix[idx_j, idx_i] += 1

        # --- Emit coverage snapshot (throttled) ---
        if now - self._last_coverage_time >= self.COVERAGE_INTERVAL:
            self._last_coverage_time = now
            if self._coverage_matrix is not None:
                self.coverage_updated.emit((self._coverage_matrix.copy(), list(self._coverage_cam_ids)))

        # --- Thumbnails (throttled, ~10 FPS) ---
        if now - self._last_thumbnail_time < self.THUMBNAIL_INTERVAL:
            return
        self._last_thumbnail_time = now
        for cam_id, data in frame_data.items():
            self._thumbnails[cam_id] = data.frame
            self.thumbnail_updated.emit(cam_id, data.frame, data.points)

    def _on_processing_complete(self, image_points: ImagePoints) -> None:
        """Handle successful processing completion."""
        logger.info(f"Multi-camera processing complete: {len(image_points.df)} points")

        # Compute coverage analysis
        coverage_report = analyze_multi_camera_coverage(image_points, cam_ids=sorted(self._cameras))

        self._result = image_points
        self._coverage_report = coverage_report

        # Emit results with tracker so caller knows where to persist
        self.processing_complete.emit(image_points, coverage_report, self._tracker)
        self._emit_state_changed()

    def _on_processing_failed(self, exc_type: str, message: str) -> None:
        """Handle processing failure."""
        logger.error(f"Multi-camera processing failed: {exc_type}: {message}")
        self.processing_failed.emit(f"{exc_type}: {message}")
        self._emit_state_changed()

    def _on_processing_cancelled(self) -> None:
        """Handle processing cancellation."""
        logger.info("Multi-camera processing cancelled")
        self._emit_state_changed()

    # -------------------------------------------------------------------------
    # Private: Helpers
    # -------------------------------------------------------------------------

    def _reset_results(self) -> None:
        """Clear processing results (not configuration)."""
        self._result = None
        self._coverage_report = None
        self._task_handle = None
        self._coverage_matrix = None
        self._coverage_cam_ids = []
        self._coverage_cam_id_to_index = {}

    def _emit_state_changed(self) -> None:
        """Emit state_changed signal with current computed state."""
        current_state = self.state
        logger.debug(f"State changed to {current_state}")
        self.state_changed.emit(current_state)

    def _reset_thumbnails(self) -> None:
        """Drop cached thumbnails and load the first frame of every camera."""
        self._thumbnail_generation += 1
        self._thumbnails = {}
        if self._is_source_configured() and self._cameras:
            self._load_thumbnails(self._cameras)

    def _load_thumbnails(self, cameras: dict[int, CameraData]) -> None:
        """Decode first frames in a background task; results arrive on the GUI thread."""
        video_set = self._current_video_set()
        assert video_set is not None
        video_paths = dict(video_set.videos)
        cameras = dict(cameras)
        generation = self._thumbnail_generation

        def worker(_token: CancellationToken, _handle: TaskHandle) -> dict[int, NDArray[np.uint8]]:
            return get_initial_thumbnails(video_paths, cameras)

        handle = self._task_manager.submit(worker, name="Load thumbnails", auto_start=False)
        handle.completed.connect(
            lambda thumbnails, generation=generation: self._on_thumbnails_loaded(generation, thumbnails),
            Qt.ConnectionType.QueuedConnection,
        )
        self._task_manager.start_task(handle.task_id)

    def _on_thumbnails_loaded(self, generation: int, thumbnails: dict[int, NDArray[np.uint8]]) -> None:
        """Cache and emit loaded thumbnails unless the configuration changed meanwhile."""
        if generation != self._thumbnail_generation:
            return
        missing = set(self.missing_video_cam_ids)
        for cam_id, frame in thumbnails.items():
            if cam_id in self._cameras and cam_id not in missing:
                self._thumbnails[cam_id] = frame
                self.thumbnail_updated.emit(cam_id, frame, None)
        logger.debug(f"Loaded initial thumbnails for {len(thumbnails)} cameras")

    def _refresh_thumbnail(self, cam_id: int) -> None:
        """Refresh thumbnail for a single camera.

        Used after rotation change to re-emit the cached frame.
        The View applies rotation, so we just need to trigger a re-display.
        No disk I/O - uses cached frame for instant response.
        """
        if cam_id not in self._thumbnails:
            return

        # Re-emit cached frame - View will apply current rotation
        self.thumbnail_updated.emit(cam_id, self._thumbnails[cam_id], None)
        logger.debug(f"Refreshed thumbnail for cam_id {cam_id} (from cache)")
