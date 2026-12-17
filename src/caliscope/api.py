"""Caliscope scripting API -- multicamera calibration without the GUI.

Quick start (pre-calibrated cameras):

    from caliscope.api import (
        CalibrationRun,
        CameraArray,
        CaptureVolume,
        Charuco,
        CharucoTracker,
        ImagePoints,
        extract_image_points,
        extract_image_points_multicam,
    )

    charuco: Charuco = Charuco.from_squares(columns=4, rows=5, square_size_cm=3.0)
    cameras: CameraArray = CameraArray.from_toml("camera_array.toml")

    # Progress bars are shown automatically by default.
    points: ImagePoints = extract_image_points("extrinsic/cam_0.mp4", 0, CharucoTracker(charuco))
    # Or for synchronized multi-camera extraction:
    videos: dict[int, str] = {0: "extrinsic/cam_0.mp4", 1: "extrinsic/cam_1.mp4"}
    points = extract_image_points_multicam(videos, CharucoTracker(charuco))
    volume: CaptureVolume = CaptureVolume.bootstrap(points, cameras).optimize()
    volume.save("capture_volume")

Or use the one-call extrinsic calibration pipeline (synthesizes blind
intrinsics for uncalibrated cameras, runs joint BA with intrinsic recovery):

    run: CalibrationRun = calibrate_extrinsics(points, cameras, constraints)
    run.capture_volume.save("capture_volume")

Pass ``progress=None`` to any extraction function to suppress progress output.

All spatial coordinates are in meters when using Charuco-based calibration.

Export policy: this module exports what the documented scripting workflows
(docs/scripting.md, docs/aruco_calibration_set.md) need to run -- calibration
targets, trackers, constraint sets, camera and point containers, calibration
entry points, their result types, and CalibrationError. Diagnostic helpers
stay in their own modules even when docs mention them; a deep import there is
deliberate, not drift. Caliscope has three public surfaces that do not
overlap: ``caliscope`` (package paths), ``caliscope.api`` (domain and
calibration), and ``caliscope.reporting`` (terminal output).
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Any, Generator

from caliscope.cameras.camera_array import CameraArray, CameraData
from caliscope.core.aruco_marker import ArucoMarkerSet
from caliscope.core.bootstrap_pose.bootstrap_extrinsics import (
    bootstrap_extrinsics,
    bootstrap_extrinsics_from_linked_points,
    bootstrap_extrinsics_from_object_geometry,
)
from caliscope.core.calibrate_extrinsics import (
    CalibrationRun,
    calibrate_extrinsics as _core_calibrate_extrinsics,
)
from caliscope.core.calibrate_intrinsics import (
    IntrinsicCalibrationOutput,
    IntrinsicCalibrationReport,
)
from caliscope.core.capture_volume import CaptureVolume
from caliscope.core.box_tracks import BoxTracks
from caliscope.core.charuco import Charuco
from caliscope.core.chessboard import Chessboard
from caliscope.core.constraints import ConstraintSet
from caliscope.core.frame_timestamps import FrameTimestamps, _validate_cam_id, resolve_frame_timestamps
from caliscope.estimators.vertical import (
    GEOCALIB_FIELDS_SPEC,
    VerticalEstimate,
    estimate_vertical as _core_estimate_vertical,
)
from caliscope.core.point_data import ImagePoints, WorldPoints
from caliscope.core.reidentification_embeddings import ReidentificationEmbeddings
from caliscope.core.scale_cues import CameraDistance, DepthObservation, SegmentLength, Stature
from caliscope.core.track_association import TrackAssociations, associate_tracks
from caliscope.exceptions import CalibrationError
from caliscope.export.blender_scene import write_blender_scene
from caliscope.tracker import Tracker
from caliscope.trackers.aruco_tracker import ArucoTracker
from caliscope.trackers.charuco_tracker import CharucoTracker
from caliscope.trackers.chessboard_tracker import ChessboardTracker

if TYPE_CHECKING:
    from caliscope.progress import ProgressCallback
    from caliscope.task_manager.cancellation import CancellationToken

# Sentinel meaning "create a RichProgressBar automatically for this call".
# Users never reference this value directly -- it is a private implementation detail.
_AUTO: Any = object()


@contextmanager
def _auto_progress(
    progress: Any,
    *,
    label: str | None = None,
    unit: str = "pts",
) -> Generator[ProgressCallback | None, None, None]:
    """Resolve the progress parameter and manage the lifecycle of auto-created bars.

    Yields the resolved callback.  When ``_AUTO`` is passed, a ``RichProgressBar``
    is created, started, and stopped around the body.  When ``None`` or a concrete
    callback is passed, it is yielded as-is with no lifecycle management.
    """
    if progress is _AUTO:
        from caliscope.reporting import RichProgressBar

        bar = RichProgressBar(label=label, unit=unit)
        with bar:
            yield bar
    else:
        yield progress


__all__ = [
    # Calibration targets and trackers
    "Charuco",
    "CharucoTracker",
    "ArucoMarkerSet",
    "ArucoTracker",
    "Chessboard",
    "ChessboardTracker",
    "Tracker",
    "ConstraintSet",
    # Domain classes
    "CameraData",
    "CameraArray",
    "FrameTimestamps",
    "ImagePoints",
    "WorldPoints",
    "BoxTracks",
    "TrackAssociations",
    "ReidentificationEmbeddings",
    "CaptureVolume",
    # Scale cues
    "CameraDistance",
    "SegmentLength",
    "Stature",
    "DepthObservation",
    # Result types
    "IntrinsicCalibrationOutput",
    "IntrinsicCalibrationReport",
    "CalibrationRun",
    "VerticalEstimate",
    # Functions
    "extract_image_points",
    "extract_image_points_multicam",
    "track_objects",
    "track_objects_and_keypoints",
    "estimate_keypoints",
    "sample_keyframe_boxes",
    "extract_reidentification_embeddings",
    "associate_tracks",
    "calibrate_intrinsics",
    "calibrate_extrinsics",
    "bootstrap_extrinsics",
    "bootstrap_extrinsics_from_object_geometry",
    "bootstrap_extrinsics_from_linked_points",
    "estimate_vertical",
    "write_blender_scene",
    # Exceptions
    "CalibrationError",
]


def track_objects(
    videos: Mapping[int, Path | str],
    detector: Any,
    *,
    timestamps: FrameTimestamps | Path | str | None = None,
    frame_step: int = 1,
    rotation_counts: Mapping[int, int] | None = None,
    progress: ProgressCallback | None = _AUTO,
) -> BoxTracks:
    """Detect and track every box the detector returns at sampled synchronized moments.

    ``timestamps`` provides per-camera capture timing as a ``FrameTimestamps``
    instance, a path to a timestamps CSV file, or ``None`` (which infers
    frame-0 constant-interval timestamps from video metadata). ``frame_step``
    counts synchronized moments. Boxes are returned in original video pixels.

    Every returned box is unlinked: its object_id is negative and unique per
    camera and track, numbered -1, -2, ... over the (cam_id, track_id) pairs in
    ascending order.

    The detector may be called concurrently, once per camera. Supply a
    thread-safe detector or serialize access before calling this function.
    """
    from caliscope.core.object_tracking import track_objects as _track_objects

    with _auto_progress(progress, label="Detecting and tracking people", unit="boxes") as resolved_progress:
        return _track_objects(
            videos,
            detector,
            timestamps=timestamps,
            frame_step=frame_step,
            rotation_counts=rotation_counts,
            progress=resolved_progress,
        )


def track_objects_and_keypoints(
    videos: Mapping[int, Path | str],
    detector: Any,
    keypoint_tracker: Any,
    *,
    min_confidence: float,
    timestamps: FrameTimestamps | Path | str | None = None,
    frame_step: int = 1,
    rotation_counts: Mapping[int, int] | None = None,
    progress: ProgressCallback | None = _AUTO,
) -> tuple[BoxTracks, ImagePoints]:
    """Detect, track, and estimate 2D keypoints in one video pass per camera.

    Decoding video is the dominant cost on long recordings. Running detection,
    tracking, and pose estimation in a single pass avoids decoding the videos
    again for calibration, track association, and triangulation; filter and
    relabel the returned points in memory with ``points.filter_to_boxes(subset)``.

    ``timestamps`` provides per-camera capture timing as a ``FrameTimestamps``
    instance, a path to a timestamps CSV file, or ``None`` (which infers
    frame-0 constant-interval timestamps from video metadata).

    Both ``boxes`` and ``points`` carry matching unlinked negative
    ``object_id``s per ``(cam_id, track_id)``.
    """
    from caliscope.core.object_tracking import track_objects_and_keypoints as _track_both

    with _auto_progress(progress, label="Tracking people and keypoints", unit="boxes") as resolved_progress:
        return _track_both(
            videos,
            detector,
            keypoint_tracker,
            timestamps=timestamps,
            min_confidence=min_confidence,
            frame_step=frame_step,
            rotation_counts=rotation_counts,
            progress=resolved_progress,
        )


def estimate_keypoints(
    videos: Mapping[int, Path | str],
    keypoint_tracker: Any,
    box_tracks: BoxTracks,
    *,
    min_confidence: float,
    progress: ProgressCallback | None = _AUTO,
) -> ImagePoints:
    """Estimate keypoints in each tracked box without rebuilding synchronization.

    Each box may hold a different object, so a camera and frame can have
    several boxes. Every keypoint copies object_id and track_id from its box.

    The keypoint tracker may be called concurrently, once per camera. Supply a
    thread-safe tracker or serialize access before calling this function.
    """
    from caliscope.core.object_tracking import estimate_keypoints as _estimate_keypoints

    with _auto_progress(progress, label="Estimating 2D keypoints", unit="pts") as resolved_progress:
        return _estimate_keypoints(
            videos,
            keypoint_tracker,
            box_tracks,
            min_confidence=min_confidence,
            progress=resolved_progress,
        )


def sample_keyframe_boxes(
    videos: Mapping[int, Path | str],
    box_tracks: BoxTracks,
    *,
    min_frames_per_track: int = 4,
    max_frames_per_track: int = 12,
) -> BoxTracks:
    """Select keyframe-snapped boxes per track for fast re-identification extraction.

    Inspects packet headers without decoding video frames and caches each
    active camera's keyframe index so a following
    ``extract_reidentification_embeddings`` call can seek directly to those
    keyframes instead of decoding full videos.
    """
    from caliscope.core.object_tracking import sample_keyframe_boxes as _sample_keyframe_boxes

    return _sample_keyframe_boxes(
        videos,
        box_tracks,
        min_frames_per_track=min_frames_per_track,
        max_frames_per_track=max_frames_per_track,
    )


def extract_reidentification_embeddings(
    videos: Mapping[int, Path | str],
    encoder: Any,
    box_tracks: BoxTracks,
    *,
    progress: ProgressCallback | None = _AUTO,
) -> ReidentificationEmbeddings:
    """Encode the crop inside each tracked box as one re-identification embedding.

    Typically run on ``sample_keyframe_boxes(videos, boxes)`` (for fast
    keyframe-seeking extraction) or ``boxes.sample_for_association()``. Each
    embedding is keyed by its box's ``sync_index``, ``cam_id``, and
    ``track_id``.

    The encoder may be called concurrently, once per camera. Supply a
    thread-safe encoder or serialize access before calling this function.
    """
    from caliscope.core.object_tracking import extract_reidentification_embeddings as _extract

    with _auto_progress(progress, label="Extracting re-ID embeddings", unit="crops") as resolved_progress:
        return _extract(videos, encoder, box_tracks, progress=resolved_progress)


def calibrate_extrinsics(
    image_points: ImagePoints,
    camera_array: CameraArray,
    constraints: ConstraintSet | None,
    *,
    refine_intrinsics: bool = True,
    filter_percentile: float = 2.5,
    cancellation_token: CancellationToken | None = None,
    progress: Callable[[int, str], None] | None = _AUTO,
) -> CalibrationRun:
    """Run the full extrinsic calibration pipeline with automatic terminal spinner.

    Pass ``progress=None`` to suppress terminal progress output.
    """
    if progress is _AUTO:
        from caliscope.reporting import rich_stage_spinner

        with rich_stage_spinner("Calibrating camera extrinsics") as stage_cb:
            return _core_calibrate_extrinsics(
                image_points,
                camera_array,
                constraints,
                refine_intrinsics=refine_intrinsics,
                filter_percentile=filter_percentile,
                cancellation_token=cancellation_token,
                progress=stage_cb,
            )
    return _core_calibrate_extrinsics(
        image_points,
        camera_array,
        constraints,
        refine_intrinsics=refine_intrinsics,
        filter_percentile=filter_percentile,
        cancellation_token=cancellation_token,
        progress=progress,
    )


def estimate_vertical(
    videos: Mapping[int, Path | str],
    cameras: CameraArray,
    *,
    frames_per_camera: int = 12,
    progress: Callable[[int, str], None] | None = _AUTO,
) -> VerticalEstimate:
    """Estimate per-camera vertical (up) vectors via GeoCalib with automatic terminal progress.

    Pass ``progress=None`` to suppress terminal progress output.
    """
    if progress is _AUTO:
        from caliscope.estimators.model_store import ensure_model
        from caliscope.reporting import rich_download_progress, rich_stage_spinner

        if not GEOCALIB_FIELDS_SPEC.model_path.exists():
            with rich_download_progress(f"Downloading {GEOCALIB_FIELDS_SPEC.name}") as dl_cb:
                ensure_model(GEOCALIB_FIELDS_SPEC, progress_callback=dl_cb)
        with rich_stage_spinner("Estimating vertical (GeoCalib)") as stage_cb:
            return _core_estimate_vertical(
                videos,
                cameras,
                frames_per_camera=frames_per_camera,
                progress=stage_cb,
            )
    return _core_estimate_vertical(
        videos,
        cameras,
        frames_per_camera=frames_per_camera,
        progress=progress,
    )


def extract_image_points(
    video_path: Path | str,
    cam_id: int,
    tracker: Tracker,
    *,
    frame_step: int = 1,
    rotation_count: int = 0,
    progress: ProgressCallback | None = _AUTO,
) -> ImagePoints:
    """Extract 2D landmark observations from a single camera video.

    Opens the video with PyAV, runs the tracker frame-by-frame, and assembles
    results into a validated ImagePoints DataFrame. The ``frame_time`` column
    holds PyAV container presentation timestamps (PTS) for the single file,
    whereas multi-camera functions stamp ``frame_time`` from ``FrameTimestamps``.

    Args:
        video_path: Path to the video file.
        cam_id: Camera ID to assign to all observations in the result.
        tracker: Tracker instance to apply to each frame.
        frame_step: Process every Nth frame (default 1 = every frame).
            For intrinsic calibration, frame_step=5 is typical since
            only ~30 diverse frames are needed.
        rotation_count: Quarter turns applied before detection, matching
            ``CameraData.rotation_count`` (1 = 90 degrees clockwise, negative
            for counter-clockwise). Returned image coordinates are always in
            the original frame, so calibration is unaffected by the choice.
            Charuco, ArUco, and chessboard trackers ignore this because their
            detectors are already rotation-invariant; ONNX pose trackers use
            it to put an upright body in front of a model trained on one.
        progress: Callback invoked per-frame for progress reporting.
            Defaults to a Rich progress bar.  Pass ``None`` to suppress output.

    Raises:
        CalibrationError: If no points are detected in the video.
        FileNotFoundError: If the video path does not exist.
        ValueError: If frame_step < 1.
    """
    import pandas as pd

    from caliscope.recording.frame_source import FrameSource
    from caliscope.recording.video_utils import read_video_properties

    if frame_step < 1:
        raise ValueError(f"frame_step must be >= 1, got {frame_step}")

    video_path = Path(video_path)
    if not video_path.exists():
        raise FileNotFoundError(f"Video file not found: {video_path}")

    with _auto_progress(progress) as progress:
        all_rows: list[dict] = []

        props = read_video_properties(video_path)
        frame_count = props["frame_count"]

        wanted = set(range(0, frame_count, frame_step)) if frame_step > 1 else None
        progress_total = (frame_count + frame_step - 1) // frame_step if frame_step > 1 else frame_count

        if frame_step > 1 and progress is not None:
            progress.on_info(f"Extracting every {frame_step}th frame ({progress_total} of {frame_count})")

        if progress is not None:
            progress.on_video_start(cam_id, progress_total)

        frame_source = FrameSource.from_path(
            video_path,
            cam_id=cam_id,
            wanted_indices=wanted,
            pixel_format=tracker.pixel_format,
        )
        try:
            progress_index = 0
            while (raw := frame_source.next_frame()) is not None:
                point_packet = tracker.get_points(raw.frame, cam_id=cam_id, rotation_count=rotation_count)

                n_points = len(point_packet.keypoint_id)
                if n_points > 0:
                    n = n_points
                    row = {
                        "sync_index": [raw.frame_index] * n,
                        "cam_id": [cam_id] * n,
                        "frame_index": [raw.frame_index] * n,
                        "frame_time": [raw.frame_time] * n,
                        "object_id": point_packet.object_id.tolist(),
                        "keypoint_id": point_packet.keypoint_id.tolist(),
                        "img_loc_x": point_packet.img_loc[:, 0].tolist(),
                        "img_loc_y": point_packet.img_loc[:, 1].tolist(),
                        "obj_loc_x": point_packet.obj_loc_list[0],
                        "obj_loc_y": point_packet.obj_loc_list[1],
                        "obj_loc_z": point_packet.obj_loc_list[2],
                    }
                    all_rows.append(row)

                progress_index += 1
                if progress is not None:
                    progress.on_frame(cam_id, progress_index, n_points)
        finally:
            frame_source.close()

        if progress is not None:
            progress.on_video_complete(cam_id)

        if not all_rows:
            raise CalibrationError(
                "No landmarks detected in the video. Check that:\n"
                "  1. The calibration target is visible in the video\n"
                "  2. The correct tracker is being used\n"
                "  3. The video file is not corrupted"
            )

        flat_rows: dict[str, list] = {k: [] for k in all_rows[0].keys()}
        for row in all_rows:
            for k, v in row.items():
                flat_rows[k].extend(v)

        return ImagePoints(pd.DataFrame(flat_rows))


def extract_image_points_multicam(
    videos: Mapping[int, Path | str],
    tracker: Tracker,
    *,
    frame_step: int = 1,
    timestamps: FrameTimestamps | Path | str | None = None,
    rotation_counts: Mapping[int, int] | None = None,
    progress: ProgressCallback | None = _AUTO,
) -> ImagePoints:
    """Extract synchronized 2D landmark observations from multiple camera videos.

    For each sync index (a common moment in time across all cameras), reads the
    corresponding frame from each camera, runs the tracker, and assembles all
    observations into a flat DataFrame. Designed for extrinsic calibration where
    frame correspondence across cameras is required.

    The tracker must be thread-safe: it will be called concurrently from
    multiple threads (one per camera). Stateless trackers (CharucoTracker,
    ArucoTracker) are safe. ONNX trackers with shared session state may
    require external locking.

    Args:
        videos: Mapping of cam_id to video file path.
        tracker: Tracker instance applied to each frame.
        frame_step: Process every Nth sync index (default 1 = every sync index).
            Operates on sync indices, not raw frame indices. For example,
            frame_step=5 processes sync indices 0, 5, 10, ... regardless of
            which raw frame index each camera uses for that sync index.
        timestamps: Per-camera capture timing as a ``FrameTimestamps`` instance,
            a path to a timestamps CSV file (columns ``cam_id`` and
            ``frame_time``), or ``None``. When omitted, frame-0 constant-interval
            timestamps are inferred from video metadata. Providing a CSV or
            ``FrameTimestamps.from_videos(..., anchors=...)`` is recommended when
            cameras did not start at the same instant.
        rotation_counts: Optional cam_id to quarter-turn mapping, matching
            ``CameraData.rotation_count``. Cameras left out default to 0. See
            ``extract_image_points`` for what rotation does and does not change.
        progress: Callback invoked per-frame for progress reporting.
            Defaults to a Rich progress bar.  Pass ``None`` to suppress output.
            A single instance is shared across all camera threads (safe because
            ``RichProgressBar`` uses a threading lock internally).

    Returns:
        ImagePoints containing columns: sync_index, cam_id, frame_index,
        frame_time, object_id, keypoint_id, img_loc_x, img_loc_y, obj_loc_x, obj_loc_y,
        obj_loc_z. Each row is one detected landmark observation.

    Raises:
        CalibrationError: If no landmarks detected across all videos.
        FileNotFoundError: If any video paths (or the timestamps CSV) do not exist.
        ValueError: If frame_step < 1, videos is empty, or timestamps do not
            cover all active cameras.
        TypeError: If timestamps has an unsupported type.
    """
    import concurrent.futures
    import pandas as pd
    from concurrent.futures import ThreadPoolExecutor

    from caliscope.recording.frame_source import FrameSource
    from caliscope.recording.synchronized_timestamps import SynchronizedTimestamps
    from caliscope.recording.video_utils import camera_thread_budget

    if frame_step < 1:
        raise ValueError(f"frame_step must be >= 1, got {frame_step}")

    if not videos:
        raise ValueError("No video paths provided")

    # Normalize and validate all camera IDs and video paths upfront
    video_paths: dict[int, Path] = {}
    for raw_cam_id, raw_path in videos.items():
        cam_id = _validate_cam_id(raw_cam_id)
        video_paths[cam_id] = Path(raw_path)
    rotations: Mapping[int, int] = rotation_counts or {}

    # Validate all video paths at once
    missing = {cam_id: str(p) for cam_id, p in video_paths.items() if not p.exists()}
    if missing:
        detail = "\n".join(f"  cam {cid}: {p}" for cid, p in missing.items())
        raise FileNotFoundError(f"Video files not found:\n{detail}")

    resolved_timestamps = resolve_frame_timestamps(video_paths, timestamps)
    synced = SynchronizedTimestamps(resolved_timestamps)

    # Cameras decode concurrently; split the core budget so their multi-threaded
    # decoders share cores instead of oversubscribing and thrashing.
    max_workers, decode_threads = camera_thread_budget(len(video_paths))

    with _auto_progress(progress) as progress:
        # Select sync indices honoring frame_step
        selected_sync_indices = synced.sync_indices[::frame_step]

        if frame_step > 1 and progress is not None:
            progress.on_info(
                f"Extracting every {frame_step}th time-aligned frame "
                f"({len(selected_sync_indices)} of {len(synced.sync_indices)})"
            )

        # Per-camera work list: (sync_index, frame_index) pairs where the camera
        # has a valid (non-dropped) frame for that sync index.
        def _build_work_list(cam_id: int) -> list[tuple[int, int]]:
            work: list[tuple[int, int]] = []
            for sync_index in selected_sync_indices:
                frame_index = synced.frame_for(sync_index, cam_id)
                if frame_index is not None:
                    work.append((sync_index, frame_index))
            return work

        def _process_camera(cam_id: int, work_list: list[tuple[int, int]], video_path: Path) -> list[dict]:
            sync_for: dict[int, int] = {frame_index: sync_index for sync_index, frame_index in work_list}

            frame_source = FrameSource.from_path(
                video_path,
                cam_id=cam_id,
                decode_threads=decode_threads,
                wanted_indices=set(sync_for),
                pixel_format=tracker.pixel_format,
            )
            try:
                if progress is not None:
                    progress.on_video_start(cam_id, len(work_list))

                rows: list[dict] = []
                processed = 0
                while (raw := frame_source.next_frame()) is not None:
                    point_packet = tracker.get_points(raw.frame, cam_id=cam_id, rotation_count=rotations.get(cam_id, 0))
                    n_points = len(point_packet.keypoint_id)
                    sync_index = sync_for[raw.frame_index]
                    frame_time = synced.time_for(cam_id, raw.frame_index)
                    if n_points > 0:
                        rows.append(
                            {
                                "sync_index": [sync_index] * n_points,
                                "cam_id": [cam_id] * n_points,
                                "frame_index": [raw.frame_index] * n_points,
                                "frame_time": [frame_time] * n_points,
                                "object_id": point_packet.object_id.tolist(),
                                "keypoint_id": point_packet.keypoint_id.tolist(),
                                "img_loc_x": point_packet.img_loc[:, 0].tolist(),
                                "img_loc_y": point_packet.img_loc[:, 1].tolist(),
                                "obj_loc_x": point_packet.obj_loc_list[0],
                                "obj_loc_y": point_packet.obj_loc_list[1],
                                "obj_loc_z": point_packet.obj_loc_list[2],
                            }
                        )
                    processed += 1
                    if progress is not None:
                        progress.on_frame(cam_id, processed, n_points)

                if progress is not None:
                    progress.on_video_complete(cam_id)

                return rows
            finally:
                frame_source.close()

        # Process cameras concurrently
        all_camera_rows: list[list[dict]] = []

        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = {
                executor.submit(_process_camera, cam_id, _build_work_list(cam_id), video_paths[cam_id]): cam_id
                for cam_id in video_paths
            }
            try:
                for future in concurrent.futures.as_completed(futures):
                    all_camera_rows.append(future.result())
            except Exception:
                for f in futures:
                    f.cancel()
                raise

        # Flatten per-camera row lists
        all_rows: list[dict] = [row for camera_rows in all_camera_rows for row in camera_rows]

        if not all_rows:
            raise CalibrationError(
                "No landmarks detected in any video. Check that:\n"
                "  1. The calibration target is visible in the videos\n"
                "  2. The correct tracker is being used\n"
                "  3. Video files are not corrupted"
            )

        flat_rows: dict[str, list] = {k: [] for k in all_rows[0].keys()}
        for row in all_rows:
            for k, v in row.items():
                flat_rows[k].extend(v)

        return ImagePoints(pd.DataFrame(flat_rows))


def calibrate_intrinsics(
    image_points: ImagePoints,
    camera: CameraData,
    *,
    fix_k3: bool = True,
) -> IntrinsicCalibrationOutput:
    """Calibrate camera intrinsic parameters from 2D observations.

    Args:
        image_points: 2D observations with obj_loc columns (from charuco tracking).
        camera: Camera to calibrate (provides cam_id, image size, fisheye flag).
        fix_k3: If True (default), lock the Brown-Conrady k3 term to 0.0 via
            cv2.CALIB_FIX_K3. Passing fix_k3=False lets the standard solver fit
            k3; any resulting nonzero k3 locks downstream BA intrinsic refinement
            for that camera. Default fix_k3=True works on fisheye cameras;
            explicit fix_k3=False with a fisheye camera raises CalibrationError.

    Returns:
        IntrinsicCalibrationOutput with .camera and .report.

    Raises:
        CalibrationError: If obj_loc data missing, calibration fails, or
            fix_k3=False is passed for a fisheye camera.
    """
    from caliscope.core.calibrate_intrinsics import run_intrinsic_calibration

    # Validate obj_loc presence
    if image_points.df[["obj_loc_x", "obj_loc_y"]].isna().all().all():
        raise CalibrationError(
            "ImagePoints contain no object location data (obj_loc columns are all NaN). "
            "Intrinsic calibration requires a tracker that provides known 3D positions "
            "(e.g., CharucoTracker). Body pose trackers (ONNX) do not provide object locations."
        )

    try:
        return run_intrinsic_calibration(camera, image_points, fix_k3=fix_k3)
    except ValueError as e:
        raise CalibrationError(str(e)) from e
