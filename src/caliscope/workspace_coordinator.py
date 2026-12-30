import copy
import errno
import logging
import queue
import stat
import threading
from collections.abc import Collection
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Literal

import cv2
from PySide6.QtCore import QObject, Qt, QTimer, Signal

from caliscope.task_manager import CancellationToken, TaskHandle, TaskManager

from caliscope.core.charuco import Charuco
from caliscope.core.chessboard import Chessboard
from caliscope.core.aruco_marker import ArucoMarker, ArucoMarkerSet
from caliscope.cameras.camera_array import CameraArray, CameraData
from caliscope.core.calibrate_intrinsics import IntrinsicCalibrationOutput, IntrinsicCalibrationReport
from caliscope.repositories import (
    CameraArrayRepository,
    CalibrationTargetsRepository,
    ProjectSettingsRepository,
)
from caliscope.repositories.capture_volume_repository import CaptureVolumeRepository
from caliscope.repositories.calibration_targets_repository import (
    IntrinsicTargetType,
    ExtrinsicTargetType,
    TargetRouting,
)
from caliscope.core.capture_volume import CaptureVolume
from caliscope.core.constraints import ConstraintSet
from caliscope.core.workflow_status import WorkflowStatus, WorkspaceIssue
from caliscope.core.workspace_paths import InputPaths, InputSource, normalize_workspace_dir
from caliscope.persistence import PersistenceError
from caliscope.repositories.intrinsic_report_repository import IntrinsicReportRepository
from caliscope.recording import read_video_properties
from caliscope.core.point_data import ImagePoints
from caliscope.trackers.charuco_tracker import CharucoTracker
from caliscope.trackers.chessboard_tracker import ChessboardTracker
from caliscope.trackers.aruco_tracker import ArucoTracker
from caliscope.workspace_guide import WorkspaceGuide, _CAMERA_VIDEO_PATTERN, probe_path
from caliscope.gui.presenters.extrinsic_calibration_presenter import (
    ExtrinsicCalibrationPresenter,
)
from caliscope.gui.presenters.intrinsic_calibration_presenter import IntrinsicCalibrationPresenter
from caliscope.gui.presenters.multi_camera_processing_presenter import MultiCameraProcessingPresenter
from caliscope.gui.presenters.reconstruction_presenter import ReconstructionPresenter
from caliscope.packets import PointPacket

logger = logging.getLogger(__name__)

POLL_INTERVAL_MS = 2000

_FileFingerprint = tuple[int, int, int, int]  # (st_dev, st_ino, st_mtime_ns, st_size)
_FileState = _FileFingerprint | Literal["missing", "error"]


@dataclass(frozen=True)
class _SourceSnapshot:
    """Immutable filesystem snapshot of one logical video source."""

    names: frozenset[str] | Literal["error"]
    videos: dict[int, _FileState]
    timestamps: _FileState


@dataclass(frozen=True)
class _WorkspaceSnapshot:
    """Immutable snapshot of all workspace input sources for off-thread polling."""

    intrinsic: _SourceSnapshot
    extrinsic: _SourceSnapshot
    recording_root_names: frozenset[str] | Literal["error"]
    recordings: dict[str, _SourceSnapshot]


def _scan_file(path: Path) -> _FileState:
    try:
        st = path.stat()
    except OSError as exc:
        if exc.errno in (errno.ENOENT, errno.ENOTDIR):
            return "missing"
        return "error"
    if stat.S_ISREG(st.st_mode):
        return (st.st_dev, st.st_ino, st.st_mtime_ns, st.st_size)
    return "missing"


def _scan_folder_source(
    directory: Path,
    *,
    check_timestamps: bool,
    explicit_timestamps: Path | None = None,
) -> _SourceSnapshot:
    try:
        entries = list(directory.iterdir())
    except OSError as exc:
        if exc.errno in (errno.ENOENT, errno.ENOTDIR):
            ts_state: _FileState = _scan_file(explicit_timestamps) if explicit_timestamps is not None else "missing"
            return _SourceSnapshot(names=frozenset(), videos={}, timestamps=ts_state)
        return _SourceSnapshot(names="error", videos={}, timestamps="error")

    names = frozenset(entry.name for entry in entries)
    videos: dict[int, _FileState] = {}
    for entry in entries:
        match = _CAMERA_VIDEO_PATTERN.fullmatch(entry.name)
        if match is not None:
            cam_id = int(match.group(1))
            videos[cam_id] = _scan_file(entry)

    if explicit_timestamps is not None:
        timestamps = _scan_file(explicit_timestamps)
    elif check_timestamps:
        timestamps = _scan_file(directory / "timestamps.csv")
    else:
        timestamps = "missing"
    return _SourceSnapshot(names=names, videos=videos, timestamps=timestamps)


def _scan_input_source(
    source: InputSource | None,
    default_dir: Path,
    *,
    check_timestamps: bool,
) -> _SourceSnapshot:
    if source is None:
        return _scan_folder_source(default_dir, check_timestamps=check_timestamps)
    if not source.is_valid:
        return _SourceSnapshot(names=frozenset(), videos={}, timestamps="missing")
    if source.folder is not None:
        return _scan_folder_source(
            source.folder,
            check_timestamps=check_timestamps,
            explicit_timestamps=source.timestamps if check_timestamps else None,
        )
    assert source.files is not None
    videos: dict[int, _FileState] = {cam_id: _scan_file(path) for cam_id, path in source.files.items()}
    timestamps: _FileState = (
        _scan_file(source.timestamps) if (check_timestamps and source.timestamps is not None) else "missing"
    )
    return _SourceSnapshot(names=frozenset(), videos=videos, timestamps=timestamps)


def _scan_workspace_snapshot(workspace_dir: Path, inputs: InputPaths) -> _WorkspaceSnapshot:
    """Pure off-thread scan of all workspace inputs. Touches zero Qt objects."""
    guide = WorkspaceGuide(workspace_dir, inputs)
    intrinsic_dir = guide.intrinsic_dir
    extrinsic_dir = guide.extrinsic_dir
    recording_dir = guide.recording_dir

    intrinsic = _scan_input_source(inputs.intrinsic, intrinsic_dir, check_timestamps=False)
    extrinsic = _scan_input_source(inputs.extrinsic, extrinsic_dir, check_timestamps=True)

    recordings: dict[str, _SourceSnapshot] = {}
    recording_root_names: frozenset[str] | Literal["error"]
    try:
        root_entries = list(recording_dir.iterdir())
        recording_root_names = frozenset(entry.name for entry in root_entries)
        for entry in root_entries:
            if probe_path(entry) == "dir" and entry.name not in inputs.recordings:
                recordings[entry.name] = _scan_folder_source(entry, check_timestamps=True)
    except OSError as exc:
        if exc.errno in (errno.ENOENT, errno.ENOTDIR):
            recording_root_names = frozenset()
        else:
            recording_root_names = "error"

    for name, source in inputs.recordings.items():
        recordings[name] = _scan_input_source(source, recording_dir / name, check_timestamps=True)

    return _WorkspaceSnapshot(
        intrinsic=intrinsic,
        extrinsic=extrinsic,
        recording_root_names=recording_root_names,
        recordings=recordings,
    )


def _poll_worker(
    workspace_dir: Path,
    inputs: InputPaths,
    out_queue: queue.Queue[_WorkspaceSnapshot],
    in_flight: threading.Event,
) -> None:
    """Daemon thread entrypoint: holds zero QObject references."""
    try:
        snapshot = _scan_workspace_snapshot(workspace_dir, inputs)
        out_queue.put(snapshot)
    finally:
        in_flight.clear()


def _ensure_default_dir(path: Path) -> None:
    """Create a default workspace input directory without crashing on dangling symlinks."""
    try:
        if path.is_symlink() or path.exists():
            return
        # Check ancestors inside workspace for dangling symlinks before mkdir(parents=True)
        for parent in path.parents:
            if parent.is_symlink() and not parent.exists():
                logger.warning(f"Skipping directory creation under dangling symlink parent: {parent}")
                return
            if parent.exists():
                break
        path.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        logger.warning(f"Could not ensure default directory {path}: {exc}")


_WORKSPACE_OWNED_FIELDS: tuple[str, ...] = ("rotation_count",)


@dataclass(frozen=True)
class _WorkspaceLoadResult:
    """Off-thread workspace load output applied on the GUI thread."""

    baseline_snapshot: _WorkspaceSnapshot
    camera_array: CameraArray
    capture_volume: CaptureVolume | None
    camera_validation_issues: dict[int, tuple[WorkspaceIssue, ...]]
    intrinsic_reports: dict[int, IntrinsicCalibrationReport]


def _copy_camera_preserving_workspace_fields(
    calibrated_cam: CameraData,
    workspace_cam: CameraData | None,
) -> CameraData:
    """Deep-copy a calibrated CameraData, retaining workspace-owned fields when present."""
    merged = copy.deepcopy(calibrated_cam)
    if workspace_cam is not None:
        for field_name in _WORKSPACE_OWNED_FIELDS:
            setattr(merged, field_name, getattr(workspace_cam, field_name))
    return merged


def _merge_calibrated_camera_array(
    workspace_cameras: dict[int, CameraData],
    calibrated_cameras: dict[int, CameraData],
    *,
    override_source: dict[int, CameraData] | None = None,
) -> CameraArray:
    """Combine calibrated geometry with workspace-owned fields under one membership rule.

    Includes every camera in calibrated_cameras (retaining _WORKSPACE_OWNED_FIELDS
    from override_source, which defaults to workspace_cameras) plus any workspace-only
    camera that is unposed (rotation is None or translation is None).
    """
    overrides = workspace_cameras if override_source is None else override_source
    merged: dict[int, CameraData] = {
        cam_id: _copy_camera_preserving_workspace_fields(calibrated_cam, overrides.get(cam_id))
        for cam_id, calibrated_cam in calibrated_cameras.items()
    }
    for cam_id, ws_cam in workspace_cameras.items():
        if cam_id not in merged and (ws_cam.rotation is None or ws_cam.translation is None):
            merged[cam_id] = copy.deepcopy(ws_cam)
    return CameraArray(merged)


def _has_persisted_calibration_state(cam: CameraData) -> bool:
    """True if a camera carries calibration parameters or user settings worth preserving."""
    return (
        cam.matrix is not None
        or cam.distortions is not None
        or cam.rotation is not None
        or cam.translation is not None
        or cam.rotation_count != 0
        or cam.ignore
    )


class WorkspaceCoordinator(QObject):
    """
    Application-level coordinator for a calibration workspace.

    Orchestrates the calibration workflow by coordinating between repositories
    (persistence), stream managers (video processing), and domain objects
    (CameraArray, CaptureVolume). Maintains no business logic itself beyond
    workflow state management.

    This is session-scoped to a workspace directory. All data access is delegated
    to typed repository classes, eliminating coupling between the GUI and
    persistence implementation details.
    """

    intrinsic_target_changed = Signal()  # Emitted when intrinsic target config is updated
    extrinsic_target_changed = Signal()  # Emitted when extrinsic target config is updated
    status_changed = Signal()  # Deferred: fires after filesystem operations complete
    recording_sessions_changed = Signal()  # Recording root or session list changed
    recording_session_changed = Signal(str)  # Specific recording session changed
    calibration_changed = Signal()  # Camera array changed, use for reconstruction refresh
    camera_rotation_changed = Signal(int, int)  # (cam_id, rotation_count)
    workspace_loaded = Signal()  # Emitted on GUI thread after load_workspace state is applied

    def __init__(self, workspace_dir: Path) -> None:
        super().__init__()
        self.workspace = normalize_workspace_dir(workspace_dir)

        # Initialize workspace guide first so repositories route paths through WorkspaceGuide.
        logger.info("Building workspace guide")
        self.workspace_guide = WorkspaceGuide(self.workspace)
        self.settings_repository = ProjectSettingsRepository(self.workspace_guide.project_settings_path)
        self.camera_repository = CameraArrayRepository(self.workspace_guide.camera_array_path)

        inputs = self.settings_repository.get_input_paths(self.workspace)
        self.workspace_guide.inputs = inputs

        # Safely ensure default input directories exist only for non-overridden sources
        if inputs.intrinsic is None:
            _ensure_default_dir(self.workspace_guide.intrinsic_dir)
        if inputs.extrinsic is None:
            _ensure_default_dir(self.workspace_guide.extrinsic_dir)
        _ensure_default_dir(self.workspace_guide.recording_dir)

        self.targets_repository = CalibrationTargetsRepository(self.workspace_guide.targets_dir)
        self.intrinsic_report_repository = IntrinsicReportRepository(self.workspace_guide.intrinsic_reports_dir)

        # CaptureVolume (extrinsic calibration system)
        # Generated outputs live under <workspace>/outputs/extrinsic/.
        self.capture_volume_repository = CaptureVolumeRepository(self.workspace_guide.capture_volume_dir)
        self._capture_volume: CaptureVolume | None = None
        self._shutting_down: bool = False
        self._capture_volume_save_handle: TaskHandle | None = None
        self._capture_volume_save_pending: bool = False
        self._capture_volume_save_debounce_ms: int = 250
        self._capture_volume_save_timer = QTimer(self)
        self._capture_volume_save_timer.setSingleShot(True)
        self._capture_volume_save_timer.timeout.connect(self._flush_debounced_capture_volume_save)

        # Initialize project files if they don't exist
        self._initialize_project_files()

        # streams will be used to play back recorded video with tracked markers to select frames
        self.camera_array = CameraArray({})  # empty camera array at init

        # Off-GUI-thread polling via daemon thread + queue.Queue (started after load_workspace)
        self._workspace_snapshot: _WorkspaceSnapshot | None = None
        self._poll_queue: queue.Queue[_WorkspaceSnapshot] = queue.Queue()
        self._poll_in_flight = threading.Event()
        self._poll_timer = QTimer(self)
        self._poll_timer.setInterval(POLL_INTERVAL_MS)
        self._poll_timer.timeout.connect(self._on_poll_tick)

        # Load-time / revalidation camera issues (e.g. resolution mismatch, unreadable video)
        self._camera_validation_issues: dict[int, tuple[WorkspaceIssue, ...]] = {}

        # Centralized task management for background operations
        self.task_manager = TaskManager(parent=self)

        # In-memory cache of intrinsic calibration data (by cam_id)
        # These enable overlay restoration when switching between cameras
        self._intrinsic_reports: dict[int, IntrinsicCalibrationReport] = {}
        # Session-only cache of collected points for overlay rendering
        # Not persisted to disk - lost on app restart
        self._intrinsic_points: dict[int, list[tuple[int, PointPacket]]] = {}

        # Global intrinsic calibration settings
        self._intrinsic_frame_skip: int = 5

    def _on_poll_tick(self) -> None:
        """Drain completed background poll snapshots and launch the next scan if idle."""
        latest: _WorkspaceSnapshot | None = None
        while True:
            try:
                latest = self._poll_queue.get_nowait()
            except queue.Empty:
                break

        if latest is not None:
            self._apply_workspace_snapshot(latest)

        if not self._poll_in_flight.is_set():
            self._poll_in_flight.set()
            thread = threading.Thread(
                target=_poll_worker,
                args=(self.workspace, self.workspace_guide.inputs, self._poll_queue, self._poll_in_flight),
                daemon=True,
            )
            thread.start()

    def poll_workspace_now(self) -> None:
        """Synchronously scan and apply one workspace snapshot (useful for deterministic tests)."""
        snapshot = _scan_workspace_snapshot(self.workspace, self.workspace_guide.inputs)
        self._apply_workspace_snapshot(snapshot)

    def _apply_workspace_snapshot(self, current: _WorkspaceSnapshot) -> None:
        """Diff current snapshot against previous and emit logical signals on GUI thread."""
        previous = self._workspace_snapshot
        if previous is None:
            self._workspace_snapshot = current
            return

        # Preserve prior sub-snapshots on transient unreadable root/source errors
        merged_recordings = dict(current.recordings)
        if current.recording_root_names == "error":
            merged_recordings = dict(previous.recordings)
            merged_root_names = previous.recording_root_names
        else:
            merged_root_names = current.recording_root_names
            for name, snap in list(merged_recordings.items()):
                if snap.names == "error" and name in previous.recordings:
                    merged_recordings[name] = previous.recordings[name]

        merged_intrinsic = previous.intrinsic if current.intrinsic.names == "error" else current.intrinsic
        merged_extrinsic = previous.extrinsic if current.extrinsic.names == "error" else current.extrinsic

        merged = _WorkspaceSnapshot(
            intrinsic=merged_intrinsic,
            extrinsic=merged_extrinsic,
            recording_root_names=merged_root_names,
            recordings=merged_recordings,
        )
        self._workspace_snapshot = merged

        changed = False
        calibration_changed = merged.intrinsic != previous.intrinsic or merged.extrinsic != previous.extrinsic
        if calibration_changed:
            self._discover_new_cameras()
            changed = True

        root_changed = (
            merged.recording_root_names != previous.recording_root_names
            or previous.recordings.keys() != merged.recordings.keys()
        )
        if root_changed:
            self.recording_sessions_changed.emit()
            changed = True

        for session_name in previous.recordings.keys() & merged.recordings.keys():
            if previous.recordings[session_name] != merged.recordings[session_name]:
                self.recording_session_changed.emit(session_name)
                changed = True

        if changed:
            self.status_changed.emit()

    @property
    def expected_cam_ids(self) -> set[int]:
        """Cameras the workspace expects calibration videos for.

        Extrinsic videos define the camera set. Loaded cameras keep that set
        stable once a video disappears, so a deleted extrinsic file is reported
        as missing instead of shrinking the set and blaming its intrinsic twin.
        """
        return set(self.camera_array.cameras) | set(self.workspace_guide.get_cam_ids())

    @property
    def extrinsic_image_points_path(self) -> Path:
        """Path to 2D observations from extrinsic calibration extraction."""
        tracker_name = self.targets_repository.get_extrinsic_tracker_name()
        return self.workspace_guide.extrinsic_image_points_path(tracker_name)

    @property
    def cameras_tab_enabled(self) -> bool:
        """Whether Cameras tab should be enabled.

        Requires: intrinsic videos exist for all cameras in the extrinsic set.
        """
        return self.workspace_guide.all_instrinsic_mp4s_available()

    @property
    def multi_camera_tab_enabled(self) -> bool:
        """Whether Multi-Camera tab should be enabled.

        Requires: extrinsic videos exist AND all cameras have resolution.
        """
        return self.workspace_guide.all_extrinsic_mp4s_available() and self.camera_array.all_cameras_have_resolution()

    @property
    def capture_volume_tab_enabled(self) -> bool:
        """Whether Calibrate tab should be enabled.

        Requires: 2D extraction complete AND all cameras have resolution.
        """
        extraction_complete = self.extrinsic_image_points_path.exists()
        return extraction_complete and self.camera_array.all_cameras_have_resolution()

    @property
    def reconstruction_tab_enabled(self) -> bool:
        """Whether Reconstruction tab should be enabled.

        Requires a calibrated capture volume. Recording availability and file
        feedback are rendered inside the tab.
        """
        return self.capture_volume_repository.camera_array_path.exists()

    def _initialize_project_files(self) -> None:
        """Create default project files if they don't exist."""
        logger.info("Checking for existing project files...")

        # Project settings (always create/update to ensure required fields exist)
        if not self.settings_repository.path.exists():
            logger.info("Creating default project settings")
            self.settings_repository.save(
                {
                    "creation_date": datetime.now().isoformat(),
                    "save_tracked_points_video": True,
                    "fps_sync_stream_processing": 100,
                }
            )

        # Calibration targets (creates all default target configs + routing)
        self.targets_repository.initialize_defaults()

        # Camera array (create empty if missing)
        if not self.camera_repository.path.exists():
            logger.info("Creating empty camera array")
            empty_array = CameraArray({})
            self.camera_repository.save(empty_array)

    def load_workspace(self) -> TaskHandle:
        """Asynchronously load workspace state on startup.

        File I/O and video probing run on a background worker, returning a
        ``_WorkspaceLoadResult`` that is applied on the GUI thread before
        emitting ``workspace_loaded``.

        Returns:
            TaskHandle for connecting completion callbacks.
        """

        def worker(token: CancellationToken, _handle: TaskHandle) -> _WorkspaceLoadResult | None:
            if token.is_cancelled:
                return None

            # Capture baseline snapshot BEFORE camera discovery so files added
            # mid-load are never silently missed by the first poll diff.
            baseline_snapshot = _scan_workspace_snapshot(self.workspace, self.workspace_guide.inputs)

            if token.is_cancelled:
                return None

            # Load persisted camera_array.toml and discover any available cameras off-thread.
            logger.info("Loading camera array")
            camera_array, persisted_cameras, issues_by_cam, intrinsic_reports = self._load_camera_array_state()

            if token.is_cancelled:
                return None

            # Overlay bundle-authoritative camera geometry while retaining persisted
            # workspace-owned fields (e.g. rotation_count).
            bundle: CaptureVolume | None = None
            if self.capture_volume_repository.camera_array_path.exists():
                try:
                    bundle = self.capture_volume_repository.load()
                    logger.info("Loaded CaptureVolume from repository")
                except PersistenceError as e:
                    logger.warning(f"Bundle repository exists but load failed: {e}")

            if bundle is not None:
                camera_array = _merge_calibrated_camera_array(
                    camera_array.cameras,
                    bundle.camera_array.cameras,
                    override_source=persisted_cameras,
                )
                logger.info("Overlaid bundle-authoritative camera state")

            if token.is_cancelled:
                return None

            if self.capture_volume_tab_enabled:
                logger.info("Extrinsic calibration available (loaded via capture_volume property)")
            else:
                logger.info("Skipping capture volume load (not calibrated)")

            return _WorkspaceLoadResult(
                baseline_snapshot=baseline_snapshot,
                camera_array=camera_array,
                capture_volume=bundle,
                camera_validation_issues=issues_by_cam,
                intrinsic_reports=intrinsic_reports,
            )

        handle = self.task_manager.submit(worker, name="load_workspace", auto_start=False)
        handle.completed.connect(self._on_workspace_loaded, Qt.ConnectionType.QueuedConnection)
        return handle

    def _on_workspace_loaded(self, result: object) -> None:
        """Apply loaded workspace state on the GUI thread and notify observers."""
        if self._shutting_down or not isinstance(result, _WorkspaceLoadResult):
            return
        if self._workspace_snapshot is None:
            self._workspace_snapshot = result.baseline_snapshot
        self.camera_array = result.camera_array
        self._capture_volume = result.capture_volume
        self._camera_validation_issues = result.camera_validation_issues
        self._intrinsic_reports = result.intrinsic_reports
        if not self._poll_timer.isActive():
            self._poll_timer.start()
        self.calibration_changed.emit()
        self.status_changed.emit()
        self.workspace_loaded.emit()

    def start_load(self, handle: TaskHandle) -> None:
        self.task_manager.start_task(handle.task_id)

    def all_extrinsics_estimated(self) -> bool:
        """Check if full extrinsic calibration is complete.

        Finished calibration does not require the external extrinsic input drive
        to remain mounted.
        """
        cameras_good = self.camera_array.all_extrinsics_calibrated()
        logger.info(f"All extrinsics calculated: {cameras_good}")

        point_estimates_good = self.capture_volume_repository.camera_array_path.exists()
        logger.info(f"Point estimates available: {point_estimates_good}")

        return cameras_good and point_estimates_good

    def _reconstruction_cam_ids(self) -> set[int]:
        """Camera IDs required by the camera array used for reconstruction."""
        return set(self.camera_array.cameras)

    def get_workflow_status(self) -> WorkflowStatus:
        """Compute current workflow status from ground truth.

        This method queries the filesystem and domain objects to build
        a status snapshot. Called by the Project tab whenever it refreshes.
        """
        expected_cam_ids = self.expected_cam_ids
        extrinsic_assessment = self.workspace_guide.assess_extrinsic_videos(expected_cam_ids)
        intrinsic_assessment = self.workspace_guide.assess_intrinsic_videos(expected_cam_ids)
        camera_count = len(expected_cam_ids)
        reconstruction_cam_ids = self._reconstruction_cam_ids()
        recording_assessments = self.workspace_guide.assess_recordings(reconstruction_cam_ids)
        ready_recording_names = [
            name for name, assessment in recording_assessments.items() if reconstruction_cam_ids and assessment.is_ready
        ]
        recording_issues = (
            *self.workspace_guide.recording_layout_issues(),
            *(issue for assessment in recording_assessments.values() for issue in assessment.issues),
        )

        # Cameras needing intrinsic calibration
        cameras_needing = [cam_id for cam_id, cam in self.camera_array.cameras.items() if cam.matrix is None]

        # 2D extraction complete check
        extraction_complete = self.extrinsic_image_points_path.exists()

        validation_issues = tuple(
            issue
            for cam_id in sorted(self._camera_validation_issues)
            for issue in self._camera_validation_issues[cam_id]
        )

        return WorkflowStatus(
            camera_count=camera_count,
            cam_ids=sorted(expected_cam_ids),
            charuco_configured=True,
            intrinsic_videos_available=(bool(expected_cam_ids) and not intrinsic_assessment.missing_camera_ids),
            intrinsic_videos_missing=list(intrinsic_assessment.missing_camera_ids),
            intrinsic_video_issues=intrinsic_assessment.issues,
            intrinsic_calibration_complete=self.camera_array.all_intrinsics_calibrated(),
            cameras_needing_calibration=cameras_needing,
            cameras_have_resolution=self.camera_array.all_cameras_have_resolution(),
            extrinsic_videos_available=(bool(expected_cam_ids) and not extrinsic_assessment.missing_camera_ids),
            extrinsic_videos_missing=list(extrinsic_assessment.missing_camera_ids),
            extrinsic_video_issues=(*extrinsic_assessment.issues, *validation_issues),
            extrinsic_2d_extraction_complete=extraction_complete,
            extrinsic_calibration_complete=self.all_extrinsics_estimated(),
            recording_names=list(recording_assessments),
            ready_recording_names=ready_recording_names,
            recording_issues=recording_issues,
        )

    def _probe_camera_resolutions(
        self,
        cam_ids: Collection[int],
        existing_cameras: dict[int, CameraData],
    ) -> tuple[dict[int, tuple[int, int]], dict[int, tuple[WorkspaceIssue, ...]]]:
        """Read video headers for cam_ids off the GUI thread and return sizes + issues."""
        discovered_sizes: dict[int, tuple[int, int]] = {}
        issues_by_cam: dict[int, tuple[WorkspaceIssue, ...]] = {}

        intrinsic_videos = self.workspace_guide.intrinsic_video_set().videos
        extrinsic_videos = self.workspace_guide.extrinsic_video_set().videos

        for cam_id in sorted(set(cam_ids)):
            cam_issues: list[WorkspaceIssue] = []
            intrinsic_path = intrinsic_videos.get(cam_id)
            extrinsic_path = extrinsic_videos.get(cam_id)

            i_size: tuple[int, int] | None = None
            e_size: tuple[int, int] | None = None

            if intrinsic_path is not None and probe_path(intrinsic_path) == "file":
                try:
                    i_size = read_video_properties(intrinsic_path)["size"]
                except Exception as exc:
                    display = self.workspace_guide.display_path(intrinsic_path)
                    cam_issues.append(
                        WorkspaceIssue(
                            code="unreadable_video",
                            message=f"Could not read intrinsic video for camera {cam_id} ({display}): {exc}",
                            relative_path=display,
                        )
                    )

            if extrinsic_path is not None and probe_path(extrinsic_path) == "file":
                try:
                    e_size = read_video_properties(extrinsic_path)["size"]
                except Exception as exc:
                    display = self.workspace_guide.display_path(extrinsic_path)
                    cam_issues.append(
                        WorkspaceIssue(
                            code="unreadable_video",
                            message=f"Could not read extrinsic video for camera {cam_id} ({display}): {exc}",
                            relative_path=display,
                        )
                    )

            if i_size is not None and e_size is not None and i_size != e_size:
                display = self.workspace_guide.display_path(extrinsic_path) if extrinsic_path else None
                cam_issues.append(
                    WorkspaceIssue(
                        code="resolution_mismatch",
                        message=(
                            f"Resolution mismatch for camera {cam_id}: "
                            f"intrinsic {i_size[0]}x{i_size[1]} vs extrinsic {e_size[0]}x{e_size[1]}."
                        ),
                        relative_path=display,
                    )
                )
            else:
                detected_size = i_size or e_size
                if detected_size is not None:
                    existing = existing_cameras.get(cam_id)
                    if existing is not None and existing.size != detected_size:
                        path_for_display = extrinsic_path or intrinsic_path
                        display = self.workspace_guide.display_path(path_for_display) if path_for_display else None
                        cam_issues.append(
                            WorkspaceIssue(
                                code="resolution_mismatch",
                                message=(
                                    f"Camera {cam_id} video resolution {detected_size[0]}x{detected_size[1]} "
                                    f"does not match calibrated resolution {existing.size[0]}x{existing.size[1]}."
                                ),
                                relative_path=display,
                            )
                        )
                    elif existing is None:
                        discovered_sizes[cam_id] = detected_size

            if cam_issues:
                issues_by_cam[cam_id] = tuple(cam_issues)

        return discovered_sizes, issues_by_cam

    def _discover_new_cameras(self) -> None:
        """Discover newly appeared cameras and revalidate video resolutions off-thread."""
        camera_array_changed = False
        if not self.camera_array.cameras:
            self.camera_array = self.camera_repository.load()
            camera_array_changed = bool(self.camera_array.cameras)
        if camera_array_changed:
            self.calibration_changed.emit()

        extrinsic_ids = set(self.workspace_guide.extrinsic_video_set().videos.keys())
        all_cam_ids = sorted(extrinsic_ids | set(self.camera_array.cameras))
        if not all_cam_ids:
            if self._camera_validation_issues:
                self._camera_validation_issues = {}
                self.status_changed.emit()
            return

        existing_snapshot = dict(self.camera_array.cameras)

        def worker(
            _token: CancellationToken, _handle: TaskHandle
        ) -> tuple[dict[int, tuple[int, int]], dict[int, tuple[WorkspaceIssue, ...]]]:
            return self._probe_camera_resolutions(all_cam_ids, existing_snapshot)

        handle = self.task_manager.submit(worker, name="Discover cameras", auto_start=False)
        handle.completed.connect(self._on_new_camera_sizes_read, Qt.ConnectionType.QueuedConnection)
        self.task_manager.start_task(handle.task_id)

    def _on_new_camera_sizes_read(
        self,
        result: tuple[dict[int, tuple[int, int]], dict[int, tuple[WorkspaceIssue, ...]]],
    ) -> None:
        """Apply discovered camera sizes and updated validation issues on the GUI thread."""
        if self._shutting_down:
            return
        sizes, issues_by_cam = result
        issues_changed = issues_by_cam != self._camera_validation_issues
        self._camera_validation_issues = issues_by_cam

        added = False
        for cam_id, size in sizes.items():
            if cam_id not in self.camera_array.cameras:
                self.camera_array.cameras[cam_id] = CameraData(cam_id=cam_id, size=size)
                added = True
        if added:
            self.calibration_changed.emit()
        if added or issues_changed:
            self.status_changed.emit()

    def update_intrinsic_target_type(self, target_type: IntrinsicTargetType) -> None:
        """Update which target type is used for intrinsic calibration."""
        routing = self.targets_repository.get_routing()
        new_routing = TargetRouting(
            intrinsic_target_type=target_type,
            extrinsic_target_type=routing.extrinsic_target_type,
            extrinsic_charuco_same_as_intrinsic=routing.extrinsic_charuco_same_as_intrinsic,
        )
        self.targets_repository.save_routing(new_routing)
        self.intrinsic_target_changed.emit()

    def update_extrinsic_target_type(self, target_type: ExtrinsicTargetType) -> None:
        """Update which target type is used for extrinsic calibration."""
        routing = self.targets_repository.get_routing()
        new_routing = TargetRouting(
            intrinsic_target_type=routing.intrinsic_target_type,
            extrinsic_target_type=target_type,
            extrinsic_charuco_same_as_intrinsic=routing.extrinsic_charuco_same_as_intrinsic,
        )
        self.targets_repository.save_routing(new_routing)
        self.extrinsic_target_changed.emit()

    def update_intrinsic_charuco(self, charuco: Charuco) -> None:
        """Persist intrinsic charuco config and notify consumers."""
        self.targets_repository.save_intrinsic_charuco(charuco)
        self.intrinsic_target_changed.emit()
        # If extrinsic shares intrinsic charuco, extrinsic consumers need to know too
        routing = self.targets_repository.get_routing()
        if routing.extrinsic_target_type == "charuco" and routing.extrinsic_charuco_same_as_intrinsic:
            self.extrinsic_target_changed.emit()

    def update_intrinsic_chessboard(self, chessboard: Chessboard) -> None:
        """Persist intrinsic chessboard config and notify consumers."""
        self.targets_repository.save_chessboard(chessboard)
        self.intrinsic_target_changed.emit()

    def update_extrinsic_charuco(self, charuco: Charuco) -> None:
        """Persist extrinsic-specific charuco config and notify consumers."""
        self.targets_repository.save_extrinsic_charuco(charuco)
        self.extrinsic_target_changed.emit()

    def update_extrinsic_aruco_marker_set(self, marker_set: ArucoMarkerSet) -> None:
        """Persist extrinsic ArUco marker set config and notify consumers."""
        self.targets_repository.save_aruco_marker_set(marker_set)
        self.extrinsic_target_changed.emit()

    def set_extrinsic_charuco_same_as_intrinsic(self, same: bool) -> None:
        """Toggle whether extrinsic charuco shares intrinsic config."""
        self.targets_repository.set_extrinsic_charuco_same_as_intrinsic(same)
        self.extrinsic_target_changed.emit()

    def create_intrinsic_tracker(self) -> ChessboardTracker | CharucoTracker:
        """Create tracker for intrinsic calibration based on current target type."""
        target_type = self.targets_repository.intrinsic_target_type
        if target_type == "chessboard":
            chessboard = self.targets_repository.load_chessboard()
            return ChessboardTracker(chessboard)
        else:  # "charuco"
            charuco = self.targets_repository.load_intrinsic_charuco()
            return CharucoTracker(charuco)

    def create_extrinsic_tracker(self) -> ArucoTracker | CharucoTracker:
        """Create tracker for extrinsic calibration based on current target type."""
        target_type = self.targets_repository.extrinsic_target_type
        if target_type == "aruco":
            if not self.targets_repository.aruco_marker_set_exists():
                default_set = ArucoMarkerSet(
                    dictionary=cv2.aruco.DICT_4X4_100,
                    markers={0: ArucoMarker(marker_id=0, size_m=0.05)},
                )
                self.targets_repository.save_aruco_marker_set(default_set)
            marker_set = self.targets_repository.load_aruco_marker_set()
            return ArucoTracker(
                dictionary=marker_set.dictionary,
                marker_set=marker_set,
            )
        else:  # "charuco"
            charuco = self.targets_repository.load_extrinsic_charuco()
            return CharucoTracker(charuco)

    def _load_camera_array_state(
        self,
    ) -> tuple[
        CameraArray,
        dict[int, CameraData],
        dict[int, tuple[WorkspaceIssue, ...]],
        dict[int, IntrinsicCalibrationReport],
    ]:
        """Load persisted cameras, probe resolutions, and load intrinsic reports without mutating self.

        Returns:
            (camera_array, persisted_cameras, issues_by_cam, intrinsic_reports)
            where persisted_cameras holds only the retained records loaded from
            camera_array.toml before discovery stubs are inserted.
        """
        loaded = self.camera_repository.load()

        extrinsic_ids = set(self.workspace_guide.extrinsic_video_set().videos.keys())

        # Drop stale uncalibrated stubs left over from earlier discovery that are
        # no longer present in the extrinsic source.
        stale_uncalibrated = [
            cam_id
            for cam_id, cam in loaded.cameras.items()
            if cam_id not in extrinsic_ids and not _has_persisted_calibration_state(cam)
        ]
        for cam_id in stale_uncalibrated:
            del loaded.cameras[cam_id]

        # Snapshot retained persisted records BEFORE inserting discovery stubs so
        # a freshly discovered rotation_count=0 stub never masks a snapshot fallback.
        persisted_cameras = dict(loaded.cameras)

        all_cam_ids = sorted(extrinsic_ids | set(loaded.cameras))
        discovered_sizes, issues_by_cam = self._probe_camera_resolutions(all_cam_ids, loaded.cameras)

        for cam_id, size in discovered_sizes.items():
            loaded.cameras[cam_id] = CameraData(cam_id=cam_id, size=size)

        intrinsic_reports = self.intrinsic_report_repository.load_all()
        if intrinsic_reports:
            logger.info(f"Loaded intrinsic reports for cam_ids: {list(intrinsic_reports.keys())}")

        return loaded, persisted_cameras, issues_by_cam, intrinsic_reports

    def load_camera_array(self) -> None:
        """Load camera array from persistence, discover new extrinsic cameras, and validate resolutions.

        Follows Command-Query Separation: loading never writes uncalibrated camera
        stubs back to camera_array.toml, and extra intrinsic videos never expand
        the project's camera set. Resolution mismatches and unreadable videos are
        recorded as non-fatal WorkspaceIssues rather than aborting workspace load.
        """
        camera_array, _persisted, issues_by_cam, intrinsic_reports = self._load_camera_array_state()
        self.camera_array = camera_array
        self._camera_validation_issues = issues_by_cam
        self._intrinsic_reports = intrinsic_reports

    def _read_camera_size(self, cam_id: int) -> tuple[int, int] | None:
        """Read a camera's resolution from its video header.

        Tries intrinsic directory first, falls back to extrinsic. Returns None
        when neither video exists. Raises CalibrationError if both exist with
        different resolutions. Opens video files, so call it off the GUI thread.
        """
        from caliscope.exceptions import CalibrationError

        intrinsic_path = self.workspace_guide.intrinsic_video_set().videos.get(cam_id)
        extrinsic_path = self.workspace_guide.extrinsic_video_set().videos.get(cam_id)

        has_intrinsic = intrinsic_path is not None and intrinsic_path.exists()
        has_extrinsic = extrinsic_path is not None and extrinsic_path.exists()

        if has_intrinsic and has_extrinsic:
            assert intrinsic_path is not None and extrinsic_path is not None
            i_props = read_video_properties(intrinsic_path)
            e_props = read_video_properties(extrinsic_path)
            if i_props["size"] != e_props["size"]:
                raise CalibrationError(
                    f"Resolution mismatch for cam_{cam_id}: intrinsic {i_props['size']} vs extrinsic {e_props['size']}"
                )
            size = i_props["size"]
        elif has_intrinsic:
            assert intrinsic_path is not None
            size = read_video_properties(intrinsic_path)["size"]
        elif has_extrinsic:
            assert extrinsic_path is not None
            size = read_video_properties(extrinsic_path)["size"]
        else:
            logger.warning(f"No video found for cam_{cam_id}")
            return None
        return size

    def create_intrinsic_presenter(self, cam_id: int) -> IntrinsicCalibrationPresenter:
        """Create presenter for intrinsic calibration of a single camera.

        Factory method that assembles the presenter with all required dependencies.
        The caller is responsible for connecting signals and managing presenter lifecycle.

        If a previous calibration exists (report in cache), it's passed to the presenter
        for overlay restoration. Collected points are only available during the session
        (not after app restart).

        Raises:
            ValueError: If cam_id is not in camera_array or intrinsic video doesn't exist.
        """
        if cam_id not in self.camera_array.cameras:
            raise ValueError(f"No camera data for cam_id {cam_id}")

        camera = self.camera_array.cameras[cam_id]
        video_path = self.workspace_guide.intrinsic_video_set().videos.get(cam_id)

        if video_path is None or not video_path.exists():
            raise ValueError(f"No intrinsic video for cam_id {cam_id}")

        # Get cached data for overlay restoration
        report = self._intrinsic_reports.get(cam_id)
        collected_points = self._intrinsic_points.get(cam_id)

        return IntrinsicCalibrationPresenter(
            camera=camera,
            video_path=video_path,
            tracker=self.create_intrinsic_tracker(),
            task_manager=self.task_manager,
            restored_report=report,
            restored_points=collected_points,
            frame_skip=self._intrinsic_frame_skip,
        )

    @property
    def intrinsic_frame_skip(self) -> int:
        """Current frame skip value for intrinsic calibration."""
        return self._intrinsic_frame_skip

    def set_intrinsic_frame_skip(
        self, value: int, presenters: dict[int, IntrinsicCalibrationPresenter] | None = None
    ) -> None:
        """Set global frame skip and propagate to all active presenters.

        Args:
            value: Process every Nth frame (minimum 1).
            presenters: Active presenter pool to propagate to. Passed by CamerasTabWidget
                since the coordinator doesn't own the presenter pool.
        """
        self._intrinsic_frame_skip = max(1, value)
        if presenters is not None:
            for presenter in presenters.values():
                presenter.set_frame_skip(self._intrinsic_frame_skip)

    def create_reconstruction_presenter(self) -> ReconstructionPresenter:
        """Create presenter for reconstruction (post-processing) workflow.

        Factory method that assembles the presenter with all required dependencies.
        The caller is responsible for connecting signals and managing presenter lifecycle.

        Returns:
            ReconstructionPresenter configured with workspace and camera array.
        """
        return ReconstructionPresenter(
            workspace_dir=self.workspace,
            workspace_guide=self.workspace_guide,
            camera_array=self.camera_array,
            task_manager=self.task_manager,
            project_settings=self.settings_repository,
        )

    def create_multi_camera_presenter(self) -> MultiCameraProcessingPresenter:
        """Create presenter for multi-camera synchronized video processing.

        Factory method that assembles the presenter with all required dependencies.
        The caller is responsible for:
        - Calling set_extrinsic_source() and set_cameras() for the extraction tab
        - Managing presenter lifecycle (cleanup on tab close)

        Returns:
            MultiCameraProcessingPresenter configured with task_manager, tracker,
            and the shared workspace guide.
        """
        presenter = MultiCameraProcessingPresenter(
            task_manager=self.task_manager,
            tracker=self.create_extrinsic_tracker(),
            workspace_guide=self.workspace_guide,
        )

        # Wire signal directly - no passthrough needed
        presenter.processing_complete.connect(lambda ip, _cr, t: self.persist_extrinsic_image_points(ip, t.name))

        return presenter

    def create_extrinsic_calibration_presenter(self) -> ExtrinsicCalibrationPresenter:
        """Create presenter for extrinsic calibration workflow.

        Factory method that assembles the presenter with all required dependencies.
        The presenter handles bootstrap triangulation, bundle adjustment, and
        coordinate frame transformations.

        If a capture volume already exists (from a previous session), it's passed
        to the presenter so the UI starts in the CALIBRATED state with visualization.

        The caller is responsible for:
        - Managing presenter lifecycle (cleanup on tab close)

        Returns:
            ExtrinsicCalibrationPresenter configured with camera_array, image_points, etc.
        """
        # ImagePoints path from multi-camera processing (Phase 3 output)
        image_points_path = self.extrinsic_image_points_path

        # Check for existing calibration (restores state on project reopen)
        existing_capture_volume = self.capture_volume

        # Constraint factory reads the target config fresh from disk at calibration time
        targets_repo = self.targets_repository
        extrinsic_target_type = targets_repo.extrinsic_target_type
        if extrinsic_target_type == "aruco":

            def _build_constraints() -> ConstraintSet:
                return ConstraintSet.from_marker_set(targets_repo.load_aruco_marker_set())
        else:

            def _build_constraints() -> ConstraintSet:
                return ConstraintSet.from_charuco(targets_repo.load_extrinsic_charuco())

        constraint_factory = _build_constraints

        presenter = ExtrinsicCalibrationPresenter(
            task_manager=self.task_manager,
            camera_array=self.camera_array,
            image_points_path=image_points_path,
            existing_capture_volume=existing_capture_volume,
            constraint_factory=constraint_factory,
            project_settings=self.settings_repository,
            extrinsic_target_type=extrinsic_target_type,
            video_paths_provider=lambda: dict(self.workspace_guide.extrinsic_video_set().videos),
            camera_array_provider=lambda: self.camera_array,
        )

        # Wire signal directly - no passthrough needed
        presenter.capture_volume_changed.connect(self.update_capture_volume)

        return presenter

    def persist_extrinsic_image_points(self, image_points: ImagePoints, tracker_name: str) -> None:
        """Persist 2D image points from multi-camera processing.

        Saves ImagePoints to the extrinsic calibration directory for use by
        the Extrinsic Calibration tab. The full CaptureVolume (with WorldPoints)
        is created later after bootstrapping and triangulation.

        Args:
            image_points: 2D observations from synchronized video processing
            tracker_name: Tracker name for subfolder (e.g., "CHARUCO")
        """
        output_path = self.workspace_guide.extrinsic_image_points_path(tracker_name)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        image_points.to_csv(output_path)

        logger.info(f"Persisted extrinsic image points: {len(image_points.df)} observations to {output_path}")
        self.status_changed.emit()

    def persist_camera_rotation(self, cam_id: int, rotation_count: int) -> None:
        """Persist updated rotation for a camera.

        Called when user adjusts camera orientation in the multi-camera processing
        view. Updates both the in-memory camera array and disk persistence.

        Args:
            cam_id: Camera ID to update
            rotation_count: Rotation in 90° increments (0-3)
        """
        if cam_id not in self.camera_array.cameras:
            logger.warning(f"Cannot persist rotation: cam_id {cam_id} not in camera_array")
            return

        camera = self.camera_array.cameras[cam_id]
        if camera.rotation_count == rotation_count:
            return

        previous_rotation = camera.rotation_count
        camera.rotation_count = rotation_count
        try:
            self.camera_repository.save(self.camera_array)
        except Exception:
            camera.rotation_count = previous_rotation
            raise
        logger.debug(f"Persisted camera rotation: cam_id {cam_id} -> {rotation_count * 90}°")
        self.camera_rotation_changed.emit(cam_id, rotation_count)

    def persist_intrinsic_calibration(
        self,
        output: IntrinsicCalibrationOutput,
        collected_points: list[tuple[int, PointPacket]] | None = None,
    ) -> None:
        """Persist intrinsic calibration result to ground truth.

        Updates the in-memory camera array and saves to disk. Also caches
        the calibration report for overlay restoration when switching cameras
        and persists it to disk for reload on app restart.

        Args:
            output: Complete calibration output with camera and report
            collected_points: Optional list of (frame_index, PointPacket) for
                overlay restoration during session. Not persisted to disk.
        """
        cam_id = output.camera.cam_id

        # Update camera in array while preserving workspace-owned fields (e.g. rotation_count)
        existing_cam = self.camera_array.cameras.get(cam_id)
        self.camera_array.cameras[cam_id] = _copy_camera_preserving_workspace_fields(output.camera, existing_cam)
        self.camera_repository.save(self.camera_array)

        # Cache report for overlay restoration and save to disk
        self._intrinsic_reports[cam_id] = output.report
        self.intrinsic_report_repository.save(cam_id, output.report)

        # Cache collected points for session-only overlay restoration
        if collected_points is not None:
            self._intrinsic_points[cam_id] = collected_points

        logger.info(f"Persisted intrinsic calibration for cam_id {cam_id}: rmse={output.report.rmse:.3f}px")
        self.calibration_changed.emit()
        self.status_changed.emit()

    # -------------------------------------------------------------------------
    # CaptureVolume API
    # -------------------------------------------------------------------------

    @property
    def capture_volume(self) -> CaptureVolume | None:
        """Get the current CaptureVolume for extrinsic calibration.

        Loading priority:
        1. Return cached capture volume if available
        2. Try to load from CaptureVolumeRepository
        3. Return None if no data available
        """
        if self._capture_volume is not None:
            return self._capture_volume

        # Try loading from capture volume repository
        if self.capture_volume_repository.camera_array_path.exists():
            try:
                self._capture_volume = self.capture_volume_repository.load()
                logger.info("Loaded CaptureVolume from repository")
                return self._capture_volume
            except PersistenceError as e:
                logger.warning(f"Bundle repository exists but load failed: {e}")

        return None

    def _persist_capture_volume_files(self, capture_volume: CaptureVolume) -> None:
        """Persist CaptureVolume snapshot files and aniposelib export to disk."""
        aniposelib_path = self.workspace_guide.aniposelib_camera_array_path
        try:
            self.capture_volume_repository.save(capture_volume)
            logger.info("CaptureVolume persisted to disk")
        except PersistenceError as e:
            logger.error(f"Failed to persist CaptureVolume: {e}")

        try:
            capture_volume.camera_array.to_aniposelib_toml(aniposelib_path)
            logger.info("Aniposelib-compatible camera array exported")
        except (OSError, ValueError) as e:
            logger.error(f"Failed to export aniposelib camera array: {e}")

    def _start_capture_volume_save(self, capture_volume: CaptureVolume) -> None:
        """Submit a single background save task for the given CaptureVolume."""
        capture_volume_to_save = capture_volume

        def worker(_token: CancellationToken, _handle: TaskHandle) -> None:
            self._persist_capture_volume_files(capture_volume_to_save)

        handle = self.task_manager.submit(worker, name="save_capture_volume", auto_start=False)
        self._capture_volume_save_handle = handle
        handle.completed.connect(self._on_capture_volume_save_finished, Qt.ConnectionType.QueuedConnection)
        handle.failed.connect(self._on_capture_volume_save_finished, Qt.ConnectionType.QueuedConnection)
        handle.cancelled.connect(self._on_capture_volume_save_finished, Qt.ConnectionType.QueuedConnection)
        self.task_manager.start_task(handle.task_id)

    def _flush_debounced_capture_volume_save(self) -> None:
        """Start the background save after the debounce window expires on the GUI thread."""
        if self._shutting_down or self._capture_volume_save_handle is not None:
            return
        if self._capture_volume_save_pending and self._capture_volume is not None:
            self._capture_volume_save_pending = False
            self._start_capture_volume_save(self._capture_volume)

    def _on_capture_volume_save_finished(self, *_args: object) -> None:
        """Drain any pending capture-volume save or notify observers on the GUI thread."""
        self._capture_volume_save_handle = None
        if self._shutting_down:
            return
        if self._capture_volume_save_pending and self._capture_volume is not None:
            self._capture_volume_save_pending = False
            self._start_capture_volume_save(self._capture_volume)
            return
        self.status_changed.emit()

    def update_capture_volume(self, capture_volume: CaptureVolume) -> None:
        """Update the in-memory capture volume, save workspace cameras, and persist bundle.

        Workspace camera_array.toml is saved synchronously on the GUI thread to
        keep a single writer thread and preserve workspace-owned detection
        rotation. Heavy CaptureVolume snapshot persistence and aniposelib export
        run debounced and serialized (single-flight, latest-wins) in the
        background so pandas CSV formatting does not contend for the GIL before
        the GUI paints the updated 3D scene.

        Args:
            capture_volume: The new CaptureVolume to store
        """
        self._capture_volume = capture_volume
        merged_camera_array = _merge_calibrated_camera_array(
            self.camera_array.cameras,
            capture_volume.camera_array.cameras,
        )
        self.camera_array = merged_camera_array

        if not self._shutting_down:
            self._capture_volume_save_pending = True
            if self._capture_volume_save_handle is None:
                if self._capture_volume_save_debounce_ms > 0:
                    self._capture_volume_save_timer.start(self._capture_volume_save_debounce_ms)
                else:
                    self._flush_debounced_capture_volume_save()

        try:
            self.camera_repository.save(merged_camera_array)
            logger.info("Camera array with extrinsics persisted")
        except ValueError as e:
            logger.error(f"Failed to persist workspace camera array: {e}")

        self.calibration_changed.emit()

    def cleanup(self) -> None:
        """Shutdown all background operations.

        Stops the debounce timer, waits for any active capture-volume save
        thread to finish without the generic 5 s cap, then flushes any
        coalesced or debounced pending save synchronously so no accepted
        calibration update is dropped on close.
        """
        logger.info("WorkspaceCoordinator cleanup initiated")
        self._shutting_down = True
        self._poll_timer.stop()
        self._capture_volume_save_timer.stop()

        if self._capture_volume_save_handle is not None:
            self.task_manager.wait_for_task(self._capture_volume_save_handle.task_id)
            self._capture_volume_save_handle = None

        self.task_manager.shutdown(timeout_ms=5000)

        if self._capture_volume_save_pending and self._capture_volume is not None:
            self._capture_volume_save_pending = False
            self._persist_capture_volume_files(self._capture_volume)

        logger.info("WorkspaceCoordinator cleanup complete")
