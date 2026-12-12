"""Validated detection boxes retained between tracking and pose stages."""

from __future__ import annotations

import logging
from bisect import bisect_right
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, cast

import numpy as np
import pandas as pd

from caliscope.core.point_data import _validate_dataframe
from caliscope.persistence import CSV_FLOAT_PRECISION, PersistenceError, _safe_write_csv

if TYPE_CHECKING:
    from caliscope.core.track_association import TrackAssociations

logger = logging.getLogger(__name__)

# Crops narrower or shorter than this many pixels after clamping to the frame are skipped.
MIN_CROP_SIDE_PX = 2

BOX_TRACK_COLUMNS: dict[str, dict[str, object]] = {
    "sync_index": {"dtype": "int", "nullable": False},
    "cam_id": {"dtype": "int", "nullable": False},
    "frame_index": {"dtype": "int", "nullable": False},
    "frame_time": {"dtype": "float", "nullable": False},
    "track_id": {"dtype": "int", "nullable": False},
    "object_id": {"dtype": "int", "nullable": False},
    "box_x1": {"dtype": "float", "nullable": False},
    "box_y1": {"dtype": "float", "nullable": False},
    "box_x2": {"dtype": "float", "nullable": False},
    "box_y2": {"dtype": "float", "nullable": False},
    "detector_score": {"dtype": "float", "nullable": False},
    "image_width": {"dtype": "int", "nullable": False},
    "image_height": {"dtype": "int", "nullable": False},
    "rotation_count": {"dtype": "int", "nullable": False},
}


def _covered_area(track: pd.DataFrame) -> int:
    """Count the image pixels covered by at least one of a track's boxes."""
    width = int(track["image_width"].iloc[0])
    height = int(track["image_height"].iloc[0])
    stamped = np.zeros((height, width), dtype=bool)

    corners = track[["box_x1", "box_y1", "box_x2", "box_y2"]].to_numpy(dtype=float)
    for x1, y1, x2, y2 in corners:
        left, top = max(int(np.floor(x1)), 0), max(int(np.floor(y1)), 0)
        right, bottom = max(int(np.ceil(x2)), 0), max(int(np.ceil(y2)), 0)
        stamped[top:bottom, left:right] = True

    return int(stamped.sum())


def _bit_reversed_priorities(moments: list[int]) -> dict[int, int]:
    """Map each sorted moment to its rank with the bits reversed (van der Corput order)."""
    bits = max(len(moments) - 1, 0).bit_length()
    priorities: dict[int, int] = {}
    for rank, moment in enumerate(moments):
        reversed_rank = 0
        for bit in range(bits):
            reversed_rank = (reversed_rank << 1) | ((rank >> bit) & 1)
        priorities[moment] = reversed_rank
    return priorities


class BoxTracks:
    """An immutable table of tracked detection boxes in original image pixels."""

    def __init__(self, df: pd.DataFrame) -> None:
        self._df = _validate_dataframe(df.copy(), BOX_TRACK_COLUMNS, "BoxTracks")
        self._validate_geometry()

    @property
    def df(self) -> pd.DataFrame:
        """Return a copy of the tracked-box table."""
        return self._df.copy()

    def _validate_geometry(self) -> None:
        finite_columns = [
            "frame_time",
            "box_x1",
            "box_y1",
            "box_x2",
            "box_y2",
            "detector_score",
        ]
        values = self._df[finite_columns].to_numpy(dtype=float)
        if not np.isfinite(values).all():
            raise ValueError("BoxTracks validation failed: numeric values must be finite")

        invalid = (
            (self._df["box_x2"] <= self._df["box_x1"])
            | (self._df["box_y2"] <= self._df["box_y1"])
            | (self._df["image_width"] <= 0)
            | (self._df["image_height"] <= 0)
        )
        if invalid.any():
            raise ValueError("BoxTracks validation failed: boxes and source image dimensions must have positive area")

        for key_columns in (
            ["cam_id", "frame_index", "track_id"],
            ["cam_id", "frame_index", "object_id"],
            ["cam_id", "sync_index", "track_id"],
        ):
            duplicates = self._df.duplicated(subset=key_columns)
            if duplicates.any():
                raise ValueError(
                    f"BoxTracks validation failed: duplicate ({', '.join(key_columns)}) observations are not allowed"
                )

        object_ids_per_track = self._df.groupby(["cam_id", "track_id"])["object_id"].nunique()
        split_tracks = object_ids_per_track[object_ids_per_track > 1]
        if not split_tracks.empty:
            shown = ", ".join(str(camera_track) for camera_track in split_tracks.index)
            raise ValueError(
                "BoxTracks validation failed: each (cam_id, track_id) needs a single object_id; "
                f"found several for {shown}"
            )

        unlinked = self._df[self._df["object_id"] < 0]
        tracks_per_unlinked_id = unlinked.drop_duplicates(["cam_id", "track_id"]).groupby("object_id").size()
        shared_ids = tracks_per_unlinked_id[tracks_per_unlinked_id > 1]
        if not shared_ids.empty:
            shown = ", ".join(str(object_id) for object_id in shared_ids.index)
            raise ValueError(
                "BoxTracks validation failed: each negative object_id must belong to a single camera track; "
                f"found {shown}"
            )

    @classmethod
    def from_csv(cls, path: str | Path) -> BoxTracks:
        """Load tracked boxes saved by :meth:`to_csv`."""
        return cls(pd.read_csv(path))

    def to_csv(self, path: str | Path) -> None:
        """Save tracked boxes with Caliscope's atomic CSV persistence convention."""
        path = Path(path)
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            _safe_write_csv(self._df, path, index=False, float_format=CSV_FLOAT_PRECISION)
        except Exception as e:
            raise PersistenceError(f"Failed to save box tracks to {path}: {e}") from e

    def primary_tracks(self) -> BoxTracks:
        """Keep each camera's track with the largest bounding box footprint, as object 0.

        A track's footprint is the count of image pixels covered by at least one
        of its boxes, so a subject crossing the view outranks one standing still.
        Ties go to the lower track_id. This assumes the largest track in every
        camera shows the same subject; it does not check that across cameras.
        """
        footprints = pd.DataFrame(
            [
                (cast(int, cam_id), cast(int, track_id), _covered_area(track))
                for (cam_id, track_id), track in self._df.groupby(["cam_id", "track_id"], sort=True)
            ],
            columns=["cam_id", "track_id", "footprint"],
        ).sort_values(["cam_id", "footprint", "track_id"], ascending=[True, False, True], kind="stable")
        primaries = footprints.drop_duplicates("cam_id", keep="first")[["cam_id", "track_id"]]
        kept = self._df.merge(primaries, on=["cam_id", "track_id"])
        return BoxTracks(kept.assign(object_id=0))

    def filter_to_objects(self, object_ids: Iterable[int]) -> BoxTracks:
        """Return a copy containing only rows whose object_id is in object_ids.

        Mirrors ImagePoints.filter_to_objects: absent IDs are not an error, and
        dropped object IDs are logged at info level.
        """
        valid = set(object_ids)
        mask = self._df["object_id"].isin(valid)
        dropped = self._df[~mask]
        if len(dropped) > 0:
            for oid in sorted(dropped["object_id"].unique()):
                n = int((dropped["object_id"] == oid).sum())
                logger.info(f"filter_to_objects: dropped object_id={oid} ({n} rows)")
        return BoxTracks(self._df[mask].copy())

    def exclude_edge_boxes(self, margin_px: float = 24.0) -> BoxTracks:
        """Remove boxes touching an inclusive source-image edge margin."""
        if not np.isfinite(margin_px) or margin_px < 0:
            raise ValueError("margin_px must be finite and non-negative")

        keep = (
            (self._df["box_x1"] > margin_px)
            & (self._df["box_y1"] > margin_px)
            & (self._df["box_x2"] < self._df["image_width"] - margin_px)
            & (self._df["box_y2"] < self._df["image_height"] - margin_px)
        )
        return BoxTracks(self._df[keep].copy())

    def sample_for_association(self, frames_per_track: int = 12) -> BoxTracks:
        """Keep every box at a set of moments chosen so each track is sampled.

        Only moments where at least two cameras have a box are candidates. These
        are ranked by one global coarse-to-fine order, and each camera track
        nominates its frames_per_track best-ranked candidates, or all of them if
        it has fewer. Because the order is shared, tracks of one object in
        different cameras nominate the same moments. Every box at any nominated
        moment is kept, in every camera and track, so frames_per_track is a floor
        per track where enough shared moments exist, not a cap.

        Deterministic, and image position plays no part. Compose with
        exclude_edge_boxes to drop edge boxes first. The result is ordinary
        BoxTracks, empty when no moment is shared between cameras.

        Raises:
            ValueError: if frames_per_track is not an integer >= 1.
        """
        if isinstance(frames_per_track, bool) or not isinstance(frames_per_track, int) or frames_per_track < 1:
            raise ValueError("frames_per_track must be an integer >= 1")

        cameras_per_moment = self._df.groupby("sync_index")["cam_id"].nunique()
        shared_moments = sorted(int(moment) for moment in cameras_per_moment.index[cameras_per_moment >= 2])
        priorities = _bit_reversed_priorities(shared_moments)

        eligible = self._df[self._df["sync_index"].isin(shared_moments)]
        chosen: set[int] = set()
        for _, track in eligible.groupby(["cam_id", "track_id"]):
            track_moments = sorted({int(moment) for moment in track["sync_index"]}, key=priorities.__getitem__)
            chosen.update(track_moments[:frames_per_track])

        return BoxTracks(self._df[self._df["sync_index"].isin(chosen)].copy())

    def sample_at_keyframes(
        self,
        keyframes_by_cam: Mapping[int, Sequence[int]],
        *,
        min_frames_per_track: int = 4,
        max_frames_per_track: int = 12,
    ) -> BoxTracks:
        """Select per-track boxes snapped to earliest observations in each GOP.

        For each ``(cam_id, track_id)``, filters out uncroppable sliver boxes
        (narrower or shorter than ``MIN_CROP_SIDE_PX`` after clamping to the
        source image), groups remaining boxes by GOP using ``keyframes_by_cam``,
        and nominates the earliest box in each GOP. Caps long multi-GOP tracks
        at ``max_frames_per_track`` evenly spaced GOPs and supplements short or
        single-GOP tracks from their remaining valid boxes up to
        ``min_frames_per_track``.

        Cameras absent from ``keyframes_by_cam`` (or with an empty keyframe
        sequence) fall back cleanly to evenly spaced sampling up to
        ``min_frames_per_track`` valid boxes per track.
        """
        if (
            isinstance(min_frames_per_track, bool)
            or not isinstance(min_frames_per_track, int)
            or min_frames_per_track < 1
        ):
            raise ValueError("min_frames_per_track must be an integer >= 1")
        if (
            isinstance(max_frames_per_track, bool)
            or not isinstance(max_frames_per_track, int)
            or max_frames_per_track < min_frames_per_track
        ):
            raise ValueError("max_frames_per_track must be an integer >= min_frames_per_track")

        if self._df.empty:
            return BoxTracks(self._df.iloc[0:0].copy())

        widths = self._df["image_width"].to_numpy(dtype=float)
        heights = self._df["image_height"].to_numpy(dtype=float)
        x1 = np.clip(np.floor(self._df["box_x1"].to_numpy(dtype=float)), 0.0, widths)
        y1 = np.clip(np.floor(self._df["box_y1"].to_numpy(dtype=float)), 0.0, heights)
        x2 = np.clip(np.ceil(self._df["box_x2"].to_numpy(dtype=float)), 0.0, widths)
        y2 = np.clip(np.ceil(self._df["box_y2"].to_numpy(dtype=float)), 0.0, heights)
        croppable_mask = (x2 - x1 >= MIN_CROP_SIDE_PX) & (y2 - y1 >= MIN_CROP_SIDE_PX)
        croppable = self._df.loc[croppable_mask]
        if croppable.empty:
            return BoxTracks(self._df.iloc[0:0].copy())

        sorted_kfs_by_cam: dict[int, list[int]] = {
            int(cam_id): sorted({int(kf) for kf in kfs}) for cam_id, kfs in keyframes_by_cam.items()
        }

        all_nominated: set[int] = set()
        for (cam_id, _track_id), track in croppable.groupby(["cam_id", "track_id"], sort=True):
            track_sorted = track.sort_values("frame_index", kind="stable")
            row_indices = track_sorted.index.tolist()
            frame_indices = track_sorted["frame_index"].to_numpy(dtype=int)
            keyframes = sorted_kfs_by_cam.get(cast(int, cam_id), [])

            nominated: list[int] = []
            if keyframes:
                seen_gops: set[int] = set()
                gop_nominated: list[int] = []
                for row_idx, frame_idx in zip(row_indices, frame_indices, strict=True):
                    gop = bisect_right(keyframes, int(frame_idx)) - 1
                    if gop not in seen_gops:
                        seen_gops.add(gop)
                        gop_nominated.append(row_idx)

                if len(gop_nominated) > max_frames_per_track:
                    picks = np.linspace(0, len(gop_nominated) - 1, max_frames_per_track).round().astype(int)
                    nominated = [gop_nominated[int(p)] for p in picks]
                else:
                    nominated = gop_nominated

            if len(nominated) < min_frames_per_track:
                nominated_set = set(nominated)
                remaining = [row_idx for row_idx in row_indices if row_idx not in nominated_set]
                needed = min(min_frames_per_track - len(nominated), len(remaining))
                if needed > 0:
                    if needed >= len(remaining):
                        nominated.extend(remaining)
                    else:
                        picks = np.linspace(0, len(remaining) - 1, needed).round().astype(int)
                        nominated.extend(remaining[int(p)] for p in picks)

            all_nominated.update(nominated)

        return BoxTracks(self._df.loc[self._df.index.isin(all_nominated)].copy())

    def apply_associations(self, associations: TrackAssociations, keep_unlinked: bool = False) -> BoxTracks:
        """Write linked object IDs onto the boxes of each associated track.

        Rows of tracks absent from associations.linked are dropped, or kept with
        their current object_id when keep_unlinked is True.

        Raises:
            ValueError: if associations name a (cam_id, track_id) absent from these
                boxes, or if two tracks mapped to one object overlap in time in one
                camera (raised by BoxTracks validation).
        """
        links = associations.linked[["cam_id", "track_id", "object_id"]].rename(
            columns={"object_id": "linked_object_id"}
        )
        present = set(zip(self._df["cam_id"].tolist(), self._df["track_id"].tolist()))
        absent = sorted(
            (int(cam_id), int(track_id))
            for cam_id, track_id in zip(links["cam_id"].tolist(), links["track_id"].tolist())
            if (cam_id, track_id) not in present
        )
        if absent:
            raise ValueError(f"associations name (cam_id, track_id) {absent} absent from these boxes")

        merged = self._df.merge(links, on=["cam_id", "track_id"], how="left", validate="many_to_one")
        is_linked = merged["linked_object_id"].notna()
        if not keep_unlinked:
            merged = merged[is_linked]
        merged = merged.assign(object_id=merged["linked_object_id"].fillna(merged["object_id"]))
        return BoxTracks(merged.drop(columns=["linked_object_id"]))
