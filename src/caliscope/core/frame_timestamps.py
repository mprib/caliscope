"""Immutable per-camera capture timestamps (frame_index -> seconds).

FrameTimestamps is the public timing value object in ``caliscope.api``. It
records when each decoded frame was captured without committing callers to a
specific cross-camera alignment algorithm (nearest-neighbor slotting, 2D
interpolation, or offset refinement).
"""

from __future__ import annotations

import logging
import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import ClassVar, Self

import numpy as np
import pandas as pd

from caliscope.persistence import PersistenceError, _safe_write_csv

logger = logging.getLogger(__name__)


def _validate_cam_id(cam_id: object) -> int:
    """Validate and normalize a camera identifier to a plain Python int.

    Rejects booleans (``bool`` / ``np.bool_``) and non-integers so ``True`` /
    ``False`` never alias camera 1 / 0 in dict or set lookups.
    """
    if isinstance(cam_id, (bool, np.bool_)) or not isinstance(cam_id, (int, np.integer)):
        raise ValueError(f"cam_id must be an integer, got {cam_id!r}")
    return int(cam_id)


def _validate_non_negative_int(value: object, name: str) -> int:
    """Validate and normalize a non-negative integer (rejecting booleans)."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an integer, got {value!r}")
    result = int(value)
    if result < 0:
        raise ValueError(f"{name} must be non-negative, got {result}")
    return result


def _validate_finite_float(value: object, name: str) -> float:
    """Validate and normalize a finite numeric value (rejecting booleans)."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise ValueError(f"{name} must be a finite number, got {value!r}")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return result


@dataclass(frozen=True)
class FrameTimestamps:
    """Immutable per-camera capture timestamps (frame_index -> seconds).

    Represents capture timing facts without committing to a specific
    cross-camera alignment method (nearest-neighbor slotting, 2D interpolation,
    or offset refinement).
    """

    _camera_times: Mapping[int, Mapping[int, float]]

    __hash__: ClassVar[None] = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if not isinstance(self._camera_times, Mapping) or not self._camera_times:
            raise ValueError("FrameTimestamps must contain at least one camera")

        normalized: dict[int, Mapping[int, float]] = {}
        for raw_cam_id, raw_times in self._camera_times.items():
            cam_id = _validate_cam_id(raw_cam_id)
            if cam_id in normalized:
                raise ValueError(f"Duplicate cam_id {cam_id} in FrameTimestamps")
            if not isinstance(raw_times, Mapping) or not raw_times:
                raise ValueError(f"Timestamps for cam_{cam_id} must be a non-empty mapping")

            validated_entries: dict[int, float] = {}
            for raw_idx, raw_time in raw_times.items():
                frame_idx = _validate_non_negative_int(raw_idx, f"frame_index for cam_{cam_id}")
                if frame_idx in validated_entries:
                    raise ValueError(f"Duplicate frame_index {frame_idx} for cam_{cam_id}")
                frame_time = _validate_finite_float(raw_time, f"frame_time for cam_{cam_id} frame {frame_idx}")
                validated_entries[frame_idx] = frame_time

            ordered_times: dict[int, float] = {}
            prev_time: float | None = None
            prev_idx: int | None = None
            for frame_idx in sorted(validated_entries):
                t = validated_entries[frame_idx]
                if prev_time is not None and t <= prev_time:
                    raise ValueError(
                        f"Timestamps for cam_{cam_id} must be strictly increasing "
                        f"(frame {prev_idx}: {prev_time}, frame {frame_idx}: {t})"
                    )
                ordered_times[frame_idx] = t
                prev_time = t
                prev_idx = frame_idx

            normalized[cam_id] = MappingProxyType(ordered_times)

        ordered_cameras = {cam_id: normalized[cam_id] for cam_id in sorted(normalized)}
        object.__setattr__(self, "_camera_times", MappingProxyType(ordered_cameras))

    def __repr__(self) -> str:
        counts = {cam_id: len(times) for cam_id, times in self._camera_times.items()}
        return f"FrameTimestamps(cam_ids={self.cam_ids!r}, frame_counts={counts!r})"

    # -------------------------------------------------------------------------
    # Constructors
    # -------------------------------------------------------------------------

    @classmethod
    def _from_mapping(
        cls,
        camera_frame_times: Mapping[int, Mapping[int, float] | Sequence[float]],
    ) -> Self:
        """Validated internal builder from per-camera dicts or sequences."""
        if not isinstance(camera_frame_times, Mapping) or not camera_frame_times:
            raise ValueError("camera_frame_times must be a non-empty mapping")

        converted: dict[int, Mapping[int, float]] = {}
        for raw_cam_id, times in camera_frame_times.items():
            cam_id = _validate_cam_id(raw_cam_id)
            if cam_id in converted:
                raise ValueError(f"Duplicate cam_id {cam_id} in camera_frame_times")
            if isinstance(times, Mapping):
                converted[cam_id] = times
            elif isinstance(times, Sequence) and not isinstance(times, (str, bytes, bytearray)):
                converted[cam_id] = {i: t for i, t in enumerate(times)}
            else:
                raise ValueError(
                    f"Timestamps for cam_{cam_id} must be a mapping or sequence of floats, got {type(times).__name__}"
                )

        return cls(converted)

    @classmethod
    def from_csv(cls, path: Path | str) -> Self:
        """Load per-camera frame timestamps from a CSV file.

        Requires ``cam_id`` and ``frame_time`` columns. Any legacy ``sync_index``
        or ``frame_index`` columns are ignored; decoded frame indices ``0..N-1``
        are assigned in per-camera CSV row order. Rows from different cameras
        may be interleaved in any order, while rows within each camera must have
        strictly increasing ``frame_time`` values.

        Args:
            path: Path to the timestamps CSV file.

        Raises:
            FileNotFoundError: If ``path`` does not exist.
            ValueError: If the CSV is empty, missing required columns, or
                contains invalid, null, boolean, non-finite, or non-increasing
                values.
        """
        csv_path = Path(path)
        if not csv_path.exists():
            raise FileNotFoundError(f"Timestamps file not found: {csv_path}")

        try:
            df = pd.read_csv(csv_path, float_precision="round_trip")
        except pd.errors.EmptyDataError as exc:
            raise ValueError(f"Timestamps file is empty: {csv_path}") from exc

        missing_cols = {"cam_id", "frame_time"} - set(df.columns)
        if missing_cols:
            raise ValueError(f"Timestamps CSV {csv_path} missing required columns: {sorted(missing_cols)}")

        if df.empty:
            raise ValueError(f"Timestamps CSV {csv_path} contains no rows")

        if pd.api.types.is_bool_dtype(df["cam_id"]):
            raise ValueError(f"cam_id column in {csv_path} contains boolean values")
        if pd.api.types.is_bool_dtype(df["frame_time"]):
            raise ValueError(f"frame_time column in {csv_path} contains boolean values")

        if df["cam_id"].isna().any():
            raise ValueError(f"cam_id column in {csv_path} contains null values")

        if pd.api.types.is_integer_dtype(df["cam_id"]):
            cam_ids_clean = [int(c) for c in df["cam_id"].tolist()]
        else:
            cam_id_num = pd.to_numeric(df["cam_id"], errors="coerce")
            if cam_id_num.isna().any():
                raise ValueError(f"cam_id column in {csv_path} contains non-numeric values")
            cam_id_arr = cam_id_num.to_numpy(dtype=np.float64)
            if not np.isfinite(cam_id_arr).all() or not np.all(np.floor(cam_id_arr) == cam_id_arr):
                raise ValueError(f"cam_id column in {csv_path} must contain integer values")
            cam_ids_clean = [int(c) for c in cam_id_arr.tolist()]

        if df["frame_time"].isna().any():
            raise ValueError(f"frame_time column in {csv_path} contains null values")

        time_num = pd.to_numeric(df["frame_time"], errors="coerce")
        if time_num.isna().any():
            raise ValueError(f"frame_time column in {csv_path} contains non-numeric values")
        time_arr = time_num.to_numpy(dtype=np.float64)
        if not np.isfinite(time_arr).all():
            raise ValueError(f"frame_time column in {csv_path} contains non-finite values")

        camera_times: dict[int, list[float]] = {}
        for cam_id, frame_time in zip(cam_ids_clean, time_arr.tolist(), strict=True):
            camera_times.setdefault(cam_id, []).append(frame_time)

        logger.debug(f"Loaded frame timestamps from {csv_path} for {len(camera_times)} cameras")
        return cls._from_mapping(camera_times)

    @classmethod
    def from_videos(
        cls,
        videos: Mapping[int, Path | str],
        *,
        anchors: Mapping[int, int] | None = None,
        fps: float | None = None,
    ) -> Self:
        """Build constant-interval frame timestamps from video metadata.

        Each camera's frame ``i`` is assigned timestamp
        ``(i - anchor) / camera_fps`` seconds, where ``anchor`` defaults to ``0``
        when ``anchors`` is omitted (common-start, constant-interval timing).
        Frames before an anchor have negative timestamps. Nothing is assumed
        about where videos end, so differences in video length remain at the
        tail.

        Frame counts come from container metadata via ``read_video_properties``
        (``stream.frames``). On MP4 files with edit lists (discard packets),
        container ``stream.frames`` can slightly exceed the number of decoded
        frames; those extra indices simply produce no observations during
        decoding.

        Args:
            videos: Mapping of ``cam_id`` to video file path.
            anchors: Optional mapping of ``cam_id`` to a frame index known to
                show the same physical instant across all cameras. Must cover
                the exact same camera IDs as ``videos``. Defaults to frame 0
                for every camera.
            fps: Optional frame rate applied to every camera. When omitted,
                each camera uses the frame rate reported by its video file.

        Raises:
            ValueError: If ``videos`` is empty, camera IDs or anchors are
                invalid, ``fps`` is non-positive or non-finite, an anchor falls
                outside its video's frame range, or video metadata lacks a
                valid frame count or frame rate.
            FileNotFoundError: If any video path does not exist.
        """
        if not isinstance(videos, Mapping) or not videos:
            raise ValueError("No video paths provided: cannot build timestamps")

        validated_videos: dict[int, Path] = {}
        for raw_cam_id, raw_path in videos.items():
            cam_id = _validate_cam_id(raw_cam_id)
            if cam_id in validated_videos:
                raise ValueError(f"Duplicate cam_id {cam_id} in videos")
            validated_videos[cam_id] = Path(raw_path)

        validated_fps: float | None = None
        if fps is not None:
            validated_fps = _validate_finite_float(fps, "fps")
            if validated_fps <= 0:
                raise ValueError(f"fps must be positive, got {fps}")

        validated_anchors: dict[int, int]
        if anchors is not None:
            if not isinstance(anchors, Mapping):
                raise ValueError(f"anchors must be a mapping, got {type(anchors).__name__}")
            anchor_keys: dict[int, object] = {}
            for raw_cam_id, raw_anchor in anchors.items():
                cam_id = _validate_cam_id(raw_cam_id)
                if cam_id in anchor_keys:
                    raise ValueError(f"Duplicate cam_id {cam_id} in anchors")
                anchor_keys[cam_id] = raw_anchor

            if set(anchor_keys) != set(validated_videos):
                raise ValueError(
                    "Anchors must cover the same cameras as videos: "
                    f"{sorted(validated_videos)} vs {sorted(anchor_keys)}"
                )

            validated_anchors = {
                cam_id: _validate_non_negative_int(raw_anchor, f"anchor for cam_{cam_id}")
                for cam_id, raw_anchor in anchor_keys.items()
            }
        else:
            validated_anchors = {cam_id: 0 for cam_id in validated_videos}

        # Lazy import keeps caliscope.core free of eager PyAV/FFmpeg loading.
        from caliscope.recording.video_utils import read_video_properties

        props_by_cam: dict[int, tuple[int, float]] = {}
        for cam_id in sorted(validated_videos):
            video_path = validated_videos[cam_id]
            if not video_path.exists():
                raise FileNotFoundError(f"Video file not found: {video_path}")

            props = read_video_properties(video_path)
            frame_count = props["frame_count"]
            reported_fps = props["fps"]

            if frame_count <= 0:
                raise ValueError(f"Could not determine frame count for cam_{cam_id}")

            camera_fps = reported_fps if validated_fps is None else validated_fps
            if not math.isfinite(camera_fps) or camera_fps <= 0:
                raise ValueError(
                    f"Could not determine frame rate for cam_{cam_id}. "
                    f"The video file may be corrupted or in an unsupported format."
                )

            anchor = validated_anchors[cam_id]
            if not 0 <= anchor < frame_count:
                raise ValueError(f"Anchor {anchor} is outside cam_{cam_id}, which has {frame_count} frames")

            props_by_cam[cam_id] = (frame_count, camera_fps)

        if validated_fps is None and len(props_by_cam) > 1:
            all_fps = [cam_fps for _, cam_fps in props_by_cam.values()]
            max_fps = max(all_fps)
            min_fps = min(all_fps)
            if (max_fps - min_fps) / max_fps >= 0.01:
                fps_summary = ", ".join(f"cam_{c}: {f:.2f} fps" for c, (_, f) in sorted(props_by_cam.items()))
                logger.warning(
                    f"Frame rates differ across cameras ({fps_summary}). "
                    f"Inferred timestamps may not reflect actual recording timing. "
                    f"For best results, provide a timestamps.csv with per-frame timing."
                )

        if anchors is None and len(props_by_cam) > 1:
            counts = {c: fc for c, (fc, _) in props_by_cam.items()}
            if max(counts.values()) != min(counts.values()):
                summary = ", ".join(f"cam_{c}: {fc} frames" for c, fc in sorted(counts.items()))
                logger.warning(
                    f"Frame counts differ across cameras ({summary}). "
                    f"Extra frames at the tail of longer videos will remain unmatched. "
                    f"For best results, provide a timestamps.csv with per-frame timing."
                )

        camera_times = {
            cam_id: {i: (i - validated_anchors[cam_id]) / cam_fps for i in range(frame_count)}
            for cam_id, (frame_count, cam_fps) in props_by_cam.items()
        }

        total_frames = sum(fc for fc, _ in props_by_cam.values())
        logger.info(
            f"Built frame timestamps from video metadata for {len(props_by_cam)} cameras, {total_frames} frames"
        )
        return cls._from_mapping(camera_times)

    # -------------------------------------------------------------------------
    # Queries & transforms
    # -------------------------------------------------------------------------

    @property
    def cam_ids(self) -> tuple[int, ...]:
        """Sorted camera IDs present in this timing record."""
        return tuple(self._camera_times.keys())

    def time_for(self, cam_id: int, frame_index: int) -> float:
        """Capture timestamp in seconds for ``(cam_id, frame_index)``.

        Raises:
            KeyError: If ``cam_id`` or ``frame_index`` is not present.
        """
        return self._camera_times[cam_id][frame_index]

    def frame_times_for(self, cam_id: int) -> Mapping[int, float]:
        """Read-only ``frame_index -> seconds`` mapping for a single camera.

        Raises:
            KeyError: If ``cam_id`` is not present.
        """
        return self._camera_times[cam_id]

    def select(self, cam_ids: Iterable[int]) -> Self:
        """Return a new FrameTimestamps restricted to ``cam_ids``.

        Materializes ``cam_ids`` once and validates every element as an integer.

        Raises:
            ValueError: If ``cam_ids`` is empty, contains a non-integer, or
                references any camera ID not present in this object.
        """
        selected = [_validate_cam_id(c) for c in cam_ids]
        if not selected:
            raise ValueError("cam_ids must not be empty")

        unique_selected = sorted(set(selected))
        missing = [c for c in unique_selected if c not in self._camera_times]
        if missing:
            raise ValueError(f"Requested cameras not present in timestamps: {missing}")

        return type(self)._from_mapping({c: self._camera_times[c] for c in unique_selected})

    def shifted(self, offsets_sec: Mapping[int, float]) -> Self:
        """Return a new FrameTimestamps with per-camera time offsets added.

        Computes ``new_time = old_time + offsets_sec[cam_id]`` for cameras in
        ``offsets_sec``; omitted cameras keep a ``0.0`` offset. A positive
        offset moves a camera's frames later in world time (opposite sign to
        ``anchors``: ``anchors={c: k}`` corresponds to
        ``shifted({c: -k / fps})``).

        Raises:
            ValueError: If ``offsets_sec`` contains an unknown camera ID, a
                non-integer camera ID, or a non-finite / boolean offset.
        """
        if not isinstance(offsets_sec, Mapping):
            raise ValueError(f"offsets_sec must be a mapping, got {type(offsets_sec).__name__}")

        validated_offsets: dict[int, float] = {}
        for raw_cam_id, raw_offset in offsets_sec.items():
            cam_id = _validate_cam_id(raw_cam_id)
            if cam_id in validated_offsets:
                raise ValueError(f"Duplicate cam_id {cam_id} in offsets_sec")
            if cam_id not in self._camera_times:
                raise ValueError(f"Unknown cam_id in offsets_sec: {cam_id}")
            validated_offsets[cam_id] = _validate_finite_float(raw_offset, f"offset for cam_{cam_id}")

        shifted_times: dict[int, Mapping[int, float]] = {}
        for cam_id, frame_times in self._camera_times.items():
            offset = validated_offsets.get(cam_id, 0.0)
            if offset == 0.0:
                shifted_times[cam_id] = frame_times
            else:
                shifted_times[cam_id] = {idx: t + offset for idx, t in frame_times.items()}

        return type(self)._from_mapping(shifted_times)

    def to_csv(self, path: Path | str) -> None:
        """Atomically write timestamps to CSV in canonical ``(cam_id, frame_time)`` format.

        Creates parent directories if needed and writes with full IEEE-754
        float64 precision so ``FrameTimestamps.from_csv(path)`` round-trips
        bit-exactly.

        Raises:
            ValueError: If any camera has sparse or non-zero-based frame
                indices (cannot be losslessly represented in canonical
                positional ``timestamps.csv``).
            PersistenceError: On filesystem or I/O failure.
        """
        rows: list[dict[str, int | float]] = []
        for cam_id in self.cam_ids:
            frame_times = self._camera_times[cam_id]
            keys = list(frame_times.keys())
            if keys != list(range(len(keys))):
                raise ValueError(
                    f"Cannot write sparse or non-zero-based frame indices for cam_{cam_id} to canonical timestamps.csv"
                )
            for frame_index in keys:
                rows.append({"cam_id": cam_id, "frame_time": frame_times[frame_index]})

        csv_path = Path(path)
        try:
            csv_path.parent.mkdir(parents=True, exist_ok=True)
            df = pd.DataFrame(rows, columns=["cam_id", "frame_time"])
            _safe_write_csv(df, csv_path, index=False)
        except PersistenceError:
            raise
        except Exception as exc:
            raise PersistenceError(f"Failed to save timestamps to {csv_path}: {exc}") from exc


def resolve_frame_timestamps(
    videos: Mapping[int, Path | str],
    timestamps: FrameTimestamps | Path | str | None,
) -> FrameTimestamps:
    """Resolve user-provided ``timestamps`` against a mapping of camera videos.

    Validates ``videos`` upfront, loads or infers ``FrameTimestamps`` as needed,
    verifies every active camera is present, and restricts superset timestamps
    to the active cameras so absent cameras cannot perturb alignment.

    Raises:
        ValueError: If ``videos`` is empty, contains invalid camera IDs, or any
            video camera is missing from the resolved timestamps.
        TypeError: If ``timestamps`` is not ``FrameTimestamps``, ``Path``,
            ``str``, or ``None``.
        FileNotFoundError: If a CSV or video path does not exist.
    """
    if not isinstance(videos, Mapping) or not videos:
        raise ValueError("No video paths provided")

    validated_videos: dict[int, Path] = {}
    for raw_cam_id, raw_path in videos.items():
        cam_id = _validate_cam_id(raw_cam_id)
        if cam_id in validated_videos:
            raise ValueError(f"Duplicate cam_id {cam_id} in videos")
        validated_videos[cam_id] = Path(raw_path)

    if timestamps is None:
        resolved = FrameTimestamps.from_videos(validated_videos)
    elif isinstance(timestamps, (Path, str)):
        resolved = FrameTimestamps.from_csv(timestamps)
    elif isinstance(timestamps, FrameTimestamps):
        resolved = timestamps
    else:
        raise TypeError(f"timestamps must be FrameTimestamps, Path, str, or None, got {type(timestamps).__name__}")

    missing = set(validated_videos) - set(resolved.cam_ids)
    if missing:
        raise ValueError(f"Timestamps have no entry for cameras {sorted(missing)}")

    if len(resolved.cam_ids) == len(validated_videos):
        return resolved
    return resolved.select(validated_videos.keys())
