"""Box tracking, keypoint estimation, and re-identification embeddings for synchronized recordings.

track_objects_and_keypoints detects, tracks, and estimates keypoints in one
decode pass.  track_objects and estimate_keypoints run the same steps as
separate passes, for keypoints limited to selected boxes.  Boxes are stored in
the original video coordinate system so they can be inspected and persisted
without depending on inference rotation.
"""

from __future__ import annotations

import concurrent.futures
import math
import threading
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol, TypeVar

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from caliscope.core.box_tracks import BOX_TRACK_COLUMNS, MIN_CROP_SIDE_PX, BoxTracks
from caliscope.core.frame_timestamps import FrameTimestamps, _validate_cam_id, resolve_frame_timestamps
from caliscope.core.point_data import ImagePoints
from caliscope.core.reidentification_embeddings import KEY_COLUMNS, ReidentificationEmbeddings
from caliscope.packets import PixelFormat
from caliscope.progress import ProgressCallback
from caliscope.recording.frame_source import FrameSource
from caliscope.recording.synchronized_timestamps import SynchronizedTimestamps
from caliscope.recording.video_utils import (
    camera_thread_budget,
    get_cached_video_index,
    scan_video_indices,
)
from caliscope.trackers.byte_tracker import LOW_SCORE_THRESHOLD, ByteTracker
from caliscope.trackers.helper import apply_rotation, unrotate_points

_T = TypeVar("_T")


class ObjectDetector(Protocol):
    def detect(self, frame: np.ndarray, min_score: float | None = None) -> tuple[np.ndarray, np.ndarray]: ...


class BoxKeypointTracker(Protocol):
    pixel_format: Any

    def keypoints_in_box(
        self, frame: np.ndarray, box: tuple[float, float, float, float]
    ) -> tuple[np.ndarray, np.ndarray]: ...


class CropEncoder(Protocol):
    def encode(self, crops: Sequence[np.ndarray]) -> np.ndarray: ...


@dataclass(frozen=True)
class _BoxColumnChunk:
    sync_index: NDArray[np.int64]
    cam_id: NDArray[np.int64]
    frame_index: NDArray[np.int64]
    frame_time: NDArray[np.float64]
    track_id: NDArray[np.int64]
    box_x1: NDArray[np.float64]
    box_y1: NDArray[np.float64]
    box_x2: NDArray[np.float64]
    box_y2: NDArray[np.float64]
    detector_score: NDArray[np.float64]
    image_width: NDArray[np.int64]
    image_height: NDArray[np.int64]
    rotation_count: NDArray[np.int64]


@dataclass(frozen=True)
class _KeypointColumnChunk:
    sync_index: NDArray[np.int64]
    cam_id: NDArray[np.int64]
    frame_index: NDArray[np.int64]
    frame_time: NDArray[np.float64]
    keypoint_id: NDArray[np.int64]
    img_loc_x: NDArray[np.float64]
    img_loc_y: NDArray[np.float64]
    confidence: NDArray[np.float64]
    track_id: NDArray[np.int64]


def _empty_box_chunk() -> _BoxColumnChunk:
    return _BoxColumnChunk(
        sync_index=np.empty(0, dtype=np.int64),
        cam_id=np.empty(0, dtype=np.int64),
        frame_index=np.empty(0, dtype=np.int64),
        frame_time=np.empty(0, dtype=np.float64),
        track_id=np.empty(0, dtype=np.int64),
        box_x1=np.empty(0, dtype=np.float64),
        box_y1=np.empty(0, dtype=np.float64),
        box_x2=np.empty(0, dtype=np.float64),
        box_y2=np.empty(0, dtype=np.float64),
        detector_score=np.empty(0, dtype=np.float64),
        image_width=np.empty(0, dtype=np.int64),
        image_height=np.empty(0, dtype=np.int64),
        rotation_count=np.empty(0, dtype=np.int64),
    )


def _empty_keypoint_chunk() -> _KeypointColumnChunk:
    return _KeypointColumnChunk(
        sync_index=np.empty(0, dtype=np.int64),
        cam_id=np.empty(0, dtype=np.int64),
        frame_index=np.empty(0, dtype=np.int64),
        frame_time=np.empty(0, dtype=np.float64),
        keypoint_id=np.empty(0, dtype=np.int64),
        img_loc_x=np.empty(0, dtype=np.float64),
        img_loc_y=np.empty(0, dtype=np.float64),
        confidence=np.empty(0, dtype=np.float64),
        track_id=np.empty(0, dtype=np.int64),
    )


def _assign_unlinked_ids(cam_ids: NDArray[np.int64], track_ids: NDArray[np.int64]) -> dict[tuple[int, int], int]:
    """Map sorted ``(cam_id, track_id)`` pairs to deterministic negative object_ids (-1, -2, ...)."""
    camera_tracks = sorted(set(zip(cam_ids.tolist(), track_ids.tolist(), strict=True)))
    return {camera_track: -(position + 1) for position, camera_track in enumerate(camera_tracks)}


def _stamp_object_ids(
    cam_ids: NDArray[np.int64],
    track_ids: NDArray[np.int64],
    unlinked_ids: Mapping[tuple[int, int], int],
) -> NDArray[np.int64]:
    return np.fromiter(
        (
            unlinked_ids[(cam_id, track_id)]
            for cam_id, track_id in zip(cam_ids.tolist(), track_ids.tolist(), strict=True)
        ),
        dtype=np.int64,
        count=len(cam_ids),
    )


def _track_pass(
    videos: Mapping[int, Path | str],
    detector: ObjectDetector,
    keypoint_tracker: BoxKeypointTracker | None,
    *,
    timestamps: FrameTimestamps | Path | str | None = None,
    min_confidence: float | None = None,
    frame_step: int = 1,
    rotation_counts: Mapping[int, int] | None = None,
    progress: ProgressCallback | None = None,
) -> tuple[BoxTracks, ImagePoints | None]:
    if detector is None:  # pyright: ignore[reportUnnecessaryComparison]
        raise ValueError("detector must not be None; ensure the model card includes a person detector before tracking.")
    if frame_step < 1:
        raise ValueError(f"frame_step must be >= 1, got {frame_step}")
    if keypoint_tracker is not None:
        if min_confidence is None or not np.isfinite(min_confidence) or min_confidence < 0:
            raise ValueError(f"min_confidence must be finite and non-negative, got {min_confidence}")
        if keypoint_tracker.pixel_format != PixelFormat.BGR:
            raise ValueError(
                f"track_objects_and_keypoints requires a BGR keypoint_tracker, got {keypoint_tracker.pixel_format!r}"
            )

    video_paths = _video_paths(videos)
    resolved = resolve_frame_timestamps(video_paths, timestamps)
    synced = SynchronizedTimestamps(resolved)
    selected_sync_indices = synced.sync_indices[::frame_step]
    rotations = rotation_counts or {}
    _, decode_threads = camera_thread_budget(len(video_paths))

    def process_camera(
        cam_id: int, path: Path, stop_event: threading.Event
    ) -> tuple[_BoxColumnChunk, _KeypointColumnChunk | None]:
        work = _sync_work(synced, cam_id, selected_sync_indices)
        if progress is not None:
            progress.on_video_start(cam_id, len(work))
        if not work:
            if progress is not None:
                progress.on_video_complete(cam_id)
            return _empty_box_chunk(), (_empty_keypoint_chunk() if keypoint_tracker is not None else None)

        tracker = ByteTracker()
        sync_for_frame = {frame_index: sync_index for sync_index, frame_index in work}
        source = FrameSource.from_path(
            path, cam_id=cam_id, decode_threads=decode_threads, wanted_indices=set(sync_for_frame)
        )

        b_sync: list[int] = []
        b_frame: list[int] = []
        b_time: list[float] = []
        b_track: list[int] = []
        b_x1: list[float] = []
        b_y1: list[float] = []
        b_x2: list[float] = []
        b_y2: list[float] = []
        b_score: list[float] = []
        b_w: list[int] = []
        b_h: list[int] = []
        b_rot: list[int] = []

        k_sync: list[NDArray[np.int64]] = []
        k_frame: list[NDArray[np.int64]] = []
        k_time: list[NDArray[np.float64]] = []
        k_kpt: list[NDArray[np.int64]] = []
        k_x: list[NDArray[np.float64]] = []
        k_y: list[NDArray[np.float64]] = []
        k_conf: list[NDArray[np.float64]] = []
        k_track: list[NDArray[np.int64]] = []

        try:
            processed = 0
            while not stop_event.is_set() and (raw := source.next_frame()) is not None:
                rotation_count = rotations.get(cam_id, 0)
                src_h, src_w = raw.frame.shape[:2]
                inference_frame = apply_rotation(raw.frame, rotation_count)
                inf_h, inf_w = inference_frame.shape[:2]
                boxes, scores = detector.detect(inference_frame, min_score=LOW_SCORE_THRESHOLD)
                sync_idx = sync_for_frame[raw.frame_index]
                frame_time = float(synced.time_for(cam_id, raw.frame_index))
                for track_id, detected_box, detector_score in tracker.update(boxes, scores):
                    source_box = _unrotate_box(detected_box, rotation_count, src_w, src_h)
                    b_sync.append(sync_idx)
                    b_frame.append(raw.frame_index)
                    b_time.append(frame_time)
                    b_track.append(int(track_id))
                    b_x1.append(source_box[0])
                    b_y1.append(source_box[1])
                    b_x2.append(source_box[2])
                    b_y2.append(source_box[3])
                    b_score.append(float(detector_score))
                    b_w.append(src_w)
                    b_h.append(src_h)
                    b_rot.append(rotation_count)

                    if keypoint_tracker is not None:
                        assert min_confidence is not None
                        inference_box = (
                            float(detected_box[0]),
                            float(detected_box[1]),
                            float(detected_box[2]),
                            float(detected_box[3]),
                        )
                        xy, confidence = keypoint_tracker.keypoints_in_box(inference_frame, inference_box)
                        xy = _unrotate_keypoints(xy, rotation_count, inf_w, inf_h)
                        keep = _valid_keypoints(xy, confidence, min_confidence, src_w, src_h)
                        valid_ids = np.flatnonzero(keep).astype(np.int64)
                        n_valid = len(valid_ids)
                        if n_valid > 0:
                            k_sync.append(np.full(n_valid, sync_idx, dtype=np.int64))
                            k_frame.append(np.full(n_valid, raw.frame_index, dtype=np.int64))
                            k_time.append(np.full(n_valid, frame_time, dtype=np.float64))
                            k_kpt.append(valid_ids)
                            k_x.append(np.asarray(xy[valid_ids, 0], dtype=np.float64))
                            k_y.append(np.asarray(xy[valid_ids, 1], dtype=np.float64))
                            k_conf.append(np.asarray(confidence[valid_ids], dtype=np.float64))
                            k_track.append(np.full(n_valid, int(track_id), dtype=np.int64))

                processed += 1
                if progress is not None:
                    progress.on_frame(cam_id, processed, len(boxes))
        finally:
            source.close()
        if progress is not None:
            progress.on_video_complete(cam_id)

        n_boxes = len(b_sync)
        box_chunk = (
            _BoxColumnChunk(
                sync_index=np.asarray(b_sync, dtype=np.int64),
                cam_id=np.full(n_boxes, cam_id, dtype=np.int64),
                frame_index=np.asarray(b_frame, dtype=np.int64),
                frame_time=np.asarray(b_time, dtype=np.float64),
                track_id=np.asarray(b_track, dtype=np.int64),
                box_x1=np.asarray(b_x1, dtype=np.float64),
                box_y1=np.asarray(b_y1, dtype=np.float64),
                box_x2=np.asarray(b_x2, dtype=np.float64),
                box_y2=np.asarray(b_y2, dtype=np.float64),
                detector_score=np.asarray(b_score, dtype=np.float64),
                image_width=np.asarray(b_w, dtype=np.int64),
                image_height=np.asarray(b_h, dtype=np.int64),
                rotation_count=np.asarray(b_rot, dtype=np.int64),
            )
            if n_boxes > 0
            else _empty_box_chunk()
        )

        if keypoint_tracker is None:
            return box_chunk, None

        if k_kpt:
            total_k = sum(len(arr) for arr in k_kpt)
            kpt_chunk = _KeypointColumnChunk(
                sync_index=np.concatenate(k_sync),
                cam_id=np.full(total_k, cam_id, dtype=np.int64),
                frame_index=np.concatenate(k_frame),
                frame_time=np.concatenate(k_time),
                keypoint_id=np.concatenate(k_kpt),
                img_loc_x=np.concatenate(k_x),
                img_loc_y=np.concatenate(k_y),
                confidence=np.concatenate(k_conf),
                track_id=np.concatenate(k_track),
            )
        else:
            kpt_chunk = _empty_keypoint_chunk()

        return box_chunk, kpt_chunk

    box_chunks: list[_BoxColumnChunk] = []
    kpt_chunks: list[_KeypointColumnChunk] = []
    for box_chunk, kpt_chunk in _run_per_camera_chunks(video_paths, process_camera):
        if len(box_chunk.sync_index) > 0:
            box_chunks.append(box_chunk)
        if kpt_chunk is not None and len(kpt_chunk.sync_index) > 0:
            kpt_chunks.append(kpt_chunk)

    if not box_chunks:
        empty_boxes = BoxTracks(pd.DataFrame(columns=list(BOX_TRACK_COLUMNS)))
        return empty_boxes, (_empty_image_points() if keypoint_tracker is not None else None)

    all_cam_ids = np.concatenate([c.cam_id for c in box_chunks])
    all_track_ids = np.concatenate([c.track_id for c in box_chunks])
    # Assigned after all workers finish so thread completion order cannot change the IDs.
    unlinked_ids = _assign_unlinked_ids(all_cam_ids, all_track_ids)
    box_object_ids = _stamp_object_ids(all_cam_ids, all_track_ids, unlinked_ids)

    boxes_df = pd.DataFrame(
        {
            "sync_index": np.concatenate([c.sync_index for c in box_chunks]),
            "cam_id": all_cam_ids,
            "frame_index": np.concatenate([c.frame_index for c in box_chunks]),
            "frame_time": np.concatenate([c.frame_time for c in box_chunks]),
            "track_id": all_track_ids,
            "object_id": box_object_ids,
            "box_x1": np.concatenate([c.box_x1 for c in box_chunks]),
            "box_y1": np.concatenate([c.box_y1 for c in box_chunks]),
            "box_x2": np.concatenate([c.box_x2 for c in box_chunks]),
            "box_y2": np.concatenate([c.box_y2 for c in box_chunks]),
            "detector_score": np.concatenate([c.detector_score for c in box_chunks]),
            "image_width": np.concatenate([c.image_width for c in box_chunks]),
            "image_height": np.concatenate([c.image_height for c in box_chunks]),
            "rotation_count": np.concatenate([c.rotation_count for c in box_chunks]),
        }
    )
    box_tracks = BoxTracks(boxes_df)

    if keypoint_tracker is None:
        return box_tracks, None

    if not kpt_chunks:
        return box_tracks, _empty_image_points()

    k_cam_ids = np.concatenate([c.cam_id for c in kpt_chunks])
    k_track_ids = np.concatenate([c.track_id for c in kpt_chunks])
    k_object_ids = _stamp_object_ids(k_cam_ids, k_track_ids, unlinked_ids)
    n_kpts = len(k_cam_ids)
    nan_col = np.full(n_kpts, np.nan, dtype=np.float64)

    points_df = pd.DataFrame(
        {
            "sync_index": np.concatenate([c.sync_index for c in kpt_chunks]),
            "cam_id": k_cam_ids,
            "frame_index": np.concatenate([c.frame_index for c in kpt_chunks]),
            "frame_time": np.concatenate([c.frame_time for c in kpt_chunks]),
            "object_id": k_object_ids,
            "keypoint_id": np.concatenate([c.keypoint_id for c in kpt_chunks]),
            "img_loc_x": np.concatenate([c.img_loc_x for c in kpt_chunks]),
            "img_loc_y": np.concatenate([c.img_loc_y for c in kpt_chunks]),
            "obj_loc_x": nan_col,
            "obj_loc_y": nan_col,
            "obj_loc_z": nan_col,
            "confidence": np.concatenate([c.confidence for c in kpt_chunks]),
            "track_id": k_track_ids,
        }
    )
    return box_tracks, ImagePoints(points_df)


def track_objects(
    videos: Mapping[int, Path | str],
    detector: ObjectDetector,
    *,
    timestamps: FrameTimestamps | Path | str | None = None,
    frame_step: int = 1,
    rotation_counts: Mapping[int, int] | None = None,
    progress: ProgressCallback | None = None,
) -> BoxTracks:
    """Detect and track every object box at sampled synchronized moments.

    ``timestamps`` provides per-camera capture timing as a ``FrameTimestamps``,
    a timestamps CSV path, or ``None`` (frame-0 constant-interval inference from
    video metadata). ``frame_step`` counts synchronized moments, and a camera
    with no frame at a sampled moment is skipped there.

    Every returned row is unlinked: object_id is negative and unique per camera
    and track. IDs run -1, -2, ... over the (cam_id, track_id) pairs in
    ascending order.
    """
    boxes, _ = _track_pass(
        videos,
        detector,
        None,
        timestamps=timestamps,
        frame_step=frame_step,
        rotation_counts=rotation_counts,
        progress=progress,
    )
    return boxes


def track_objects_and_keypoints(
    videos: Mapping[int, Path | str],
    detector: ObjectDetector,
    keypoint_tracker: BoxKeypointTracker,
    *,
    min_confidence: float,
    timestamps: FrameTimestamps | Path | str | None = None,
    frame_step: int = 1,
    rotation_counts: Mapping[int, int] | None = None,
    progress: ProgressCallback | None = None,
) -> tuple[BoxTracks, ImagePoints]:
    """Detect, track, and estimate 2D keypoints in a single decode pass per video.

    Returns ``(boxes, points)`` sharing consistent unlinked negative
    ``object_id``s per ``(cam_id, track_id)``. Downstream stages
    (``primary_tracks()``, ``sample_for_association()``,
    ``apply_associations()``) can then filter and relabel ``points`` in memory
    via ``points.filter_to_boxes(subset)`` without re-decoding video or re-running
    pose inference.
    """
    boxes, points = _track_pass(
        videos,
        detector,
        keypoint_tracker,
        timestamps=timestamps,
        min_confidence=min_confidence,
        frame_step=frame_step,
        rotation_counts=rotation_counts,
        progress=progress,
    )
    assert points is not None
    return boxes, points


def estimate_keypoints(
    videos: Mapping[int, Path | str],
    keypoint_tracker: BoxKeypointTracker,
    box_tracks: BoxTracks,
    *,
    min_confidence: float,
    progress: ProgressCallback | None = None,
) -> ImagePoints:
    """Estimate keypoints in each supplied box, copying object_id and track_id from it.

    Accepts several boxes per camera and frame, one per object (guaranteed by
    BoxTracks validation). Serves both the sampled association pass (unlinked
    boxes, negative object IDs) and the full-rate pass (linked boxes).

    The recorded rows are the timing authority for this pass.  It does not
    resynchronize videos or infer observations for gaps in the box table.
    """
    # Some supported model decoders expose unnormalised confidence scores, so
    # a hard upper bound would reject otherwise valid tracker output.
    if not np.isfinite(min_confidence) or min_confidence < 0:
        raise ValueError(f"min_confidence must be finite and non-negative, got {min_confidence}")
    boxes = box_tracks.df
    table_cameras = set(boxes["cam_id"].unique())
    missing_cameras = sorted(table_cameras - set(videos))
    if missing_cameras:
        raise ValueError(f"BoxTracks contains camera IDs absent from videos: {missing_cameras}")
    video_paths = _video_paths(videos)

    active_cameras = [cam_id for cam_id in video_paths if cam_id in table_cameras]
    if not active_cameras:
        return _empty_image_points()
    _, decode_threads = camera_thread_budget(len(active_cameras))

    def process_camera(cam_id: int, path: Path, stop_event: threading.Event) -> list[dict[str, Any]]:
        camera_boxes = boxes.loc[boxes["cam_id"] == cam_id].copy()
        by_frame = _rows_by_frame(camera_boxes)
        if progress is not None:
            progress.on_video_start(cam_id, len(by_frame))
        source = FrameSource.from_path(
            path,
            cam_id=cam_id,
            decode_threads=decode_threads,
            wanted_indices=set(by_frame),
            pixel_format=keypoint_tracker.pixel_format,
        )
        rows: list[dict[str, Any]] = []
        seen_frames: set[int] = set()
        try:
            processed = 0
            while not stop_event.is_set() and (raw := source.next_frame()) is not None:
                seen_frames.add(raw.frame_index)
                kept_in_frame = 0
                for box in by_frame[raw.frame_index]:
                    rotation_count = int(box.rotation_count)
                    _validate_source_geometry(box, raw.frame.shape[1], raw.frame.shape[0], cam_id)
                    inference_frame = apply_rotation(raw.frame, rotation_count)
                    inference_box = _rotate_box(
                        (box.box_x1, box.box_y1, box.box_x2, box.box_y2),
                        rotation_count,
                        raw.frame.shape[1],
                        raw.frame.shape[0],
                    )
                    xy, confidence = keypoint_tracker.keypoints_in_box(inference_frame, inference_box)
                    xy = _unrotate_keypoints(xy, rotation_count, inference_frame.shape[1], inference_frame.shape[0])
                    keep = _valid_keypoints(xy, confidence, min_confidence, raw.frame.shape[1], raw.frame.shape[0])
                    kept_in_frame += int(keep.sum())
                    for keypoint_id in np.flatnonzero(keep):
                        rows.append(
                            {
                                "sync_index": int(box.sync_index),
                                "cam_id": cam_id,
                                "frame_index": int(box.frame_index),
                                "frame_time": float(box.frame_time),
                                "object_id": int(box.object_id),
                                "keypoint_id": int(keypoint_id),
                                "img_loc_x": float(xy[keypoint_id, 0]),
                                "img_loc_y": float(xy[keypoint_id, 1]),
                                "obj_loc_x": np.nan,
                                "obj_loc_y": np.nan,
                                "obj_loc_z": np.nan,
                                "confidence": float(confidence[keypoint_id]),
                                "track_id": int(box.track_id),
                            }
                        )
                processed += 1
                if progress is not None:
                    progress.on_frame(cam_id, processed, kept_in_frame)
        finally:
            source.close()
        if not stop_event.is_set():
            _check_frames_seen(by_frame, seen_frames, cam_id)
        if progress is not None:
            progress.on_video_complete(cam_id)
        return rows

    rows = _run_per_camera({cam_id: video_paths[cam_id] for cam_id in active_cameras}, process_camera)
    return ImagePoints(pd.DataFrame(rows)) if rows else _empty_image_points()


def sample_keyframe_boxes(
    videos: Mapping[int, Path | str],
    box_tracks: BoxTracks,
    *,
    min_frames_per_track: int = 4,
    max_frames_per_track: int = 12,
) -> BoxTracks:
    """Select keyframe-snapped boxes per track using the videos' keyframe indices.

    Scans packet headers (without decoding frames) for only the cameras present
    in ``box_tracks``, populating the process-local video index cache so a
    following :func:`extract_reidentification_embeddings` call can seek directly
    to those keyframes without rescanning.
    """
    boxes = box_tracks.df
    table_cameras = set(boxes["cam_id"].unique())
    missing_cameras = sorted(table_cameras - set(videos))
    if missing_cameras:
        raise ValueError(f"BoxTracks contains camera IDs absent from videos: {missing_cameras}")
    video_paths = _video_paths(videos)

    active_cameras = [cam_id for cam_id in video_paths if cam_id in table_cameras]
    if not active_cameras:
        return BoxTracks(boxes.iloc[0:0].copy())

    indices = scan_video_indices({cam_id: video_paths[cam_id] for cam_id in active_cameras})
    keyframes_by_cam = {cam_id: vi.keyframe_indices if vi.usable else () for cam_id, vi in indices.items()}
    return box_tracks.sample_at_keyframes(
        keyframes_by_cam,
        min_frames_per_track=min_frames_per_track,
        max_frames_per_track=max_frames_per_track,
    )


def extract_reidentification_embeddings(
    videos: Mapping[int, Path | str],
    encoder: CropEncoder,
    box_tracks: BoxTracks,
    *,
    progress: ProgressCallback | None = None,
) -> ReidentificationEmbeddings:
    """Encode the crop inside each supplied box as one re-identification embedding.

    Returns one unit-length vector per box keyed by its sync_index, cam_id and
    track_id. Boxes too small to crop after clamping to the frame are skipped.
    If a usable video index was already cached (for example by
    :func:`sample_keyframe_boxes`), FrameSource seeks over unwanted GOPs;
    otherwise decoding stays sequential forward-only.

    The recorded rows are the timing authority for this pass.  It does not
    resynchronize videos or infer observations for gaps in the box table.
    """
    boxes = box_tracks.df
    table_cameras = set(boxes["cam_id"].unique())
    missing_cameras = sorted(table_cameras - set(videos))
    if missing_cameras:
        raise ValueError(f"BoxTracks contains camera IDs absent from videos: {missing_cameras}")
    video_paths = _video_paths(videos)

    active_cameras = [cam_id for cam_id in video_paths if cam_id in table_cameras]
    if not active_cameras:
        return _empty_embeddings()
    _, decode_threads = camera_thread_budget(len(active_cameras))

    def process_camera(cam_id: int, path: Path, stop_event: threading.Event) -> list[dict[str, Any]]:
        camera_boxes = boxes.loc[boxes["cam_id"] == cam_id].copy()
        by_frame = _rows_by_frame(camera_boxes)
        if progress is not None:
            progress.on_video_start(cam_id, len(by_frame))
        cached_index = get_cached_video_index(path)
        video_index = cached_index if (cached_index is not None and cached_index.usable) else None
        source = FrameSource.from_path(
            path,
            cam_id=cam_id,
            decode_threads=decode_threads,
            wanted_indices=set(by_frame),
            video_index=video_index,
        )
        rows: list[dict[str, Any]] = []
        seen_frames: set[int] = set()
        try:
            processed = 0
            while not stop_event.is_set() and (raw := source.next_frame()) is not None:
                seen_frames.add(raw.frame_index)
                inference_frames: dict[int, np.ndarray] = {}
                crops: list[np.ndarray] = []
                cropped_boxes: list[Any] = []
                for box in by_frame[raw.frame_index]:
                    rotation_count = int(box.rotation_count)
                    _validate_source_geometry(box, raw.frame.shape[1], raw.frame.shape[0], cam_id)
                    if rotation_count not in inference_frames:
                        inference_frames[rotation_count] = apply_rotation(raw.frame, rotation_count)
                    inference_frame = inference_frames[rotation_count]
                    inference_box = _rotate_box(
                        (box.box_x1, box.box_y1, box.box_x2, box.box_y2),
                        rotation_count,
                        raw.frame.shape[1],
                        raw.frame.shape[0],
                    )
                    crop = _crop_box(inference_frame, inference_box)
                    if crop is not None:
                        crops.append(crop)
                        cropped_boxes.append(box)
                if crops:
                    vectors = np.asarray(encoder.encode(crops), dtype=np.float32)
                    for box, vector in zip(cropped_boxes, vectors, strict=True):
                        rows.append(
                            {
                                "sync_index": int(box.sync_index),
                                "cam_id": cam_id,
                                "track_id": int(box.track_id),
                                "vector": vector,
                            }
                        )
                processed += 1
                if progress is not None:
                    progress.on_frame(cam_id, processed, len(crops))
        finally:
            source.close()
        if not stop_event.is_set():
            _check_frames_seen(by_frame, seen_frames, cam_id)
        if progress is not None:
            progress.on_video_complete(cam_id)
        return rows

    rows = _run_per_camera({cam_id: video_paths[cam_id] for cam_id in active_cameras}, process_camera)
    if not rows:
        return _empty_embeddings()
    index = pd.DataFrame([{column: row[column] for column in KEY_COLUMNS} for row in rows], columns=KEY_COLUMNS)
    return ReidentificationEmbeddings(index, np.stack([row["vector"] for row in rows]))


def _crop_box(frame: np.ndarray, box: tuple[float, float, float, float]) -> np.ndarray | None:
    """Cut a box out of a frame, widened to whole pixels and clamped to the frame."""
    height, width = frame.shape[:2]
    x1 = min(max(math.floor(box[0]), 0), width)
    y1 = min(max(math.floor(box[1]), 0), height)
    x2 = min(max(math.ceil(box[2]), 0), width)
    y2 = min(max(math.ceil(box[3]), 0), height)
    if x2 - x1 < MIN_CROP_SIDE_PX or y2 - y1 < MIN_CROP_SIDE_PX:
        return None
    return frame[y1:y2, x1:x2]


def _empty_embeddings() -> ReidentificationEmbeddings:
    return ReidentificationEmbeddings(pd.DataFrame(columns=KEY_COLUMNS), np.empty((0, 0), dtype=np.float32))


def _check_frames_seen(by_frame: Mapping[int, Any], seen_frames: set[int], cam_id: int) -> None:
    missing_frames = sorted(set(by_frame) - seen_frames)
    if missing_frames:
        shown = ", ".join(str(frame_index) for frame_index in missing_frames[:10])
        suffix = "..." if len(missing_frames) > 10 else ""
        raise ValueError(
            f"BoxTracks references frames unavailable in video for camera {cam_id}: {shown}{suffix}. "
            "Regenerate boxes from this video or select only available frames."
        )


def _video_paths(videos: Mapping[int, Path | str]) -> dict[int, Path]:
    if not videos:
        raise ValueError("videos must contain at least one camera")
    paths: dict[int, Path] = {}
    for raw_cam_id, raw_path in videos.items():
        cam_id = _validate_cam_id(raw_cam_id)
        paths[cam_id] = Path(raw_path)
    missing = {cam_id: path for cam_id, path in paths.items() if not path.exists()}
    if missing:
        detail = "\n".join(f"  cam {cam_id}: {path}" for cam_id, path in missing.items())
        raise FileNotFoundError(f"Video files not found:\n{detail}")
    return paths


def _sync_work(timestamps: SynchronizedTimestamps, cam_id: int, sync_indices: list[int]) -> list[tuple[int, int]]:
    return [
        (sync_index, frame_index)
        for sync_index in sync_indices
        if (frame_index := timestamps.frame_for(sync_index, cam_id)) is not None
    ]


def _run_per_camera_chunks(
    videos: Mapping[int, Path],
    work: Callable[[int, Path, threading.Event], _T],
) -> list[_T]:
    results: list[_T] = []
    stop_event = threading.Event()
    max_workers, _ = camera_thread_budget(len(videos))
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
        pending: set[concurrent.futures.Future[_T]] = {
            executor.submit(work, cam_id, path, stop_event) for cam_id, path in videos.items()
        }
        try:
            while pending:
                done, pending = concurrent.futures.wait(pending, return_when=concurrent.futures.FIRST_COMPLETED)
                for future in done:
                    results.append(future.result())
        except BaseException:
            stop_event.set()
            for future in pending:
                future.cancel()
            raise
    return results


def _run_per_camera(videos: Mapping[int, Path], work: Any) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for camera_rows in _run_per_camera_chunks(videos, work):
        rows.extend(camera_rows)
    return rows


def _rows_by_frame(boxes: pd.DataFrame) -> dict[int, list[Any]]:
    by_frame: dict[int, list[Any]] = {}
    for frame_index, row in zip(boxes["frame_index"].tolist(), boxes.itertuples(index=False)):
        by_frame.setdefault(int(frame_index), []).append(row)
    return by_frame


def _valid_keypoints(
    xy: np.ndarray, confidence: np.ndarray, min_confidence: float, width: int, height: int
) -> np.ndarray:
    return (
        np.isfinite(xy).all(axis=1)
        & np.isfinite(confidence)
        & (confidence > 0)
        & (confidence >= min_confidence)
        & (xy[:, 0] >= 0)
        & (xy[:, 0] < width)
        & (xy[:, 1] >= 0)
        & (xy[:, 1] < height)
    )


def _validate_source_geometry(box: Any, width: int, height: int, cam_id: int) -> None:
    if int(box.image_width) != width or int(box.image_height) != height:
        raise ValueError(
            f"BoxTracks image dimensions for camera {cam_id}, frame {box.frame_index} are "
            f"{box.image_width}x{box.image_height}, but the supplied video is {width}x{height}. "
            "Use the source video that produced these boxes."
        )


def _unrotate_keypoints(xy: np.ndarray, rotation_count: int, width: int, height: int) -> np.ndarray:
    """Return rotated-frame pixel centres in source coordinates.

    ``unrotate_points`` models image edges, which is appropriate for boxes.
    Keypoints are pixel centres, so their valid coordinate extents end at
    width - 1 and height - 1.  Keep that distinction local to this new path
    rather than changing legacy tracker rotation behaviour.
    """
    return unrotate_points(xy, rotation_count, width - 1, height - 1)


def _empty_image_points() -> ImagePoints:
    return ImagePoints(
        pd.DataFrame(
            columns=[
                "sync_index",
                "cam_id",
                "frame_index",
                "frame_time",
                "object_id",
                "keypoint_id",
                "img_loc_x",
                "img_loc_y",
                "obj_loc_x",
                "obj_loc_y",
                "obj_loc_z",
                "confidence",
                "track_id",
            ]
        )
    )


def _rotate_box(
    box: tuple[float, float, float, float], rotation_count: int, width: int, height: int
) -> tuple[float, float, float, float]:
    points = np.array([[box[0], box[1]], [box[0], box[3]], [box[2], box[1]], [box[2], box[3]]], dtype=float)
    if rotation_count in (1, -3):
        rotated = np.column_stack((height - points[:, 1], points[:, 0]))
    elif rotation_count in (2, -2):
        rotated = np.column_stack((width - points[:, 0], height - points[:, 1]))
    elif rotation_count in (-1, 3):
        rotated = np.column_stack((points[:, 1], width - points[:, 0]))
    else:
        rotated = points
    return (
        float(rotated[:, 0].min()),
        float(rotated[:, 1].min()),
        float(rotated[:, 0].max()),
        float(rotated[:, 1].max()),
    )


def _unrotate_box(box: np.ndarray, rotation_count: int, width: int, height: int) -> tuple[float, float, float, float]:
    box_tuple: tuple[float, float, float, float] = (
        float(box[0]),
        float(box[1]),
        float(box[2]),
        float(box[3]),
    )
    if rotation_count % 2:
        return _rotate_box(box_tuple, -rotation_count, height, width)
    return _rotate_box(box_tuple, -rotation_count, width, height)
