import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from caliscope.cameras.camera_array import CameraArray
from caliscope.core.point_data import STATIC_SYNC_INDEX, WorldPoints
from caliscope.gui.geometry.camera_frustum import build_camera_geometry
from caliscope.gui.geometry.wireframe import WireframeSegment

logger = logging.getLogger(__name__)


@dataclass
class FrameGeometry:
    """Holds the raw buffers for a single frame, ready for the GPU."""

    points: NDArray[np.float32]  # (N, 3) float32, includes NaNs for missing points


class PlaybackViewModel:
    def __init__(
        self,
        camera_array: CameraArray,
        world_points: WorldPoints | None = None,
        wireframe_segments: list[WireframeSegment] | None = None,
        fps: int = 30,
    ) -> None:
        self.world_points = world_points
        self.camera_array = camera_array
        self.wireframe_segments = wireframe_segments or []
        self.frame_rate = fps

        # Initialize all buffers up front so camera-only, empty, and static-only
        # modes share one consistent representation.
        self.all_point_keys: list[tuple[int, int]] = []
        self.n_points = 0
        self.id_to_index: dict[tuple[int, int], int] = {}
        self._static_lines = np.empty((0, 2), dtype=np.int32)
        self._valid_sync_indices = np.empty(0, dtype=np.int64)
        self._valid_sync_indices.setflags(write=False)
        self._frame_starts = np.empty(0, dtype=np.intp)
        self._frame_ends = np.empty(0, dtype=np.intp)
        self._dyn_point_indices = np.empty(0, dtype=np.intp)
        self._dyn_coords = np.empty((0, 3), dtype=np.float32)
        self._static_point_indices = np.empty(0, dtype=np.intp)
        self._static_coords = np.empty((0, 3), dtype=np.float32)

        # Handle camera-only mode (no points)
        if world_points is None:
            logger.info("PlaybackViewModel initialized in camera-only mode (no points).")
            return

        # 1. Single DataFrame extraction and canonical (object_id, keypoint_id) map
        df = world_points.df
        if len(df) == 0:
            logger.info("PlaybackViewModel initialized with 0 unique points.")
            return

        sync_col = df["sync_index"].to_numpy(dtype=np.int64)
        obj_col = df["object_id"].to_numpy(dtype=np.int64)
        kp_col = df["keypoint_id"].to_numpy(dtype=np.int64)
        xyz_col = df[["x_coord", "y_coord", "z_coord"]].to_numpy(dtype=np.float32)

        order = np.lexsort((kp_col, obj_col))
        sorted_obj = obj_col[order]
        sorted_kp = kp_col[order]
        is_new = np.empty(len(order), dtype=bool)
        is_new[0] = True
        is_new[1:] = (sorted_obj[1:] != sorted_obj[:-1]) | (sorted_kp[1:] != sorted_kp[:-1])
        unique_obj = sorted_obj[is_new]
        unique_kp = sorted_kp[is_new]

        point_buf_indices = np.empty(len(order), dtype=np.intp)
        point_buf_indices[order] = np.cumsum(is_new, dtype=np.intp) - 1

        self.all_point_keys = list(zip(unique_obj.tolist(), unique_kp.tolist()))
        self.n_points = len(self.all_point_keys)
        self.id_to_index = {key: i for i, key in enumerate(self.all_point_keys)}

        logger.info(f"PlaybackViewModel initialized with {self.n_points} unique points.")

        # 2. Pre-compute Static Wireframe Topology
        # Converts point IDs to buffer indices: (n_lines, 2) array of [index_A, index_B].
        self._static_lines = self._build_static_topology()

        # 3. Partition static vs. dynamic rows into contiguous sorted arrays
        static_mask = sync_col == STATIC_SYNC_INDEX
        if static_mask.any():
            self._static_point_indices = np.ascontiguousarray(point_buf_indices[static_mask])
            self._static_coords = np.ascontiguousarray(xyz_col[static_mask])

        dyn_mask = ~static_mask
        if dyn_mask.any():
            dyn_sync = sync_col[dyn_mask]
            dyn_pt_idx = point_buf_indices[dyn_mask]
            dyn_xyz = xyz_col[dyn_mask]

            if len(dyn_sync) > 1 and not np.all(dyn_sync[1:] >= dyn_sync[:-1]):
                sort_order = np.argsort(dyn_sync, kind="mergesort")
                dyn_sync = dyn_sync[sort_order]
                dyn_pt_idx = dyn_pt_idx[sort_order]
                dyn_xyz = dyn_xyz[sort_order]

            self._dyn_point_indices = np.ascontiguousarray(dyn_pt_idx)
            self._dyn_coords = np.ascontiguousarray(dyn_xyz)

            change = np.flatnonzero(dyn_sync[1:] != dyn_sync[:-1]) + 1
            self._frame_starts = np.concatenate(([0], change)).astype(np.intp, copy=False)
            self._frame_ends = np.concatenate((change, [len(dyn_sync)])).astype(np.intp, copy=False)
            self._valid_sync_indices = dyn_sync[self._frame_starts].copy()
            self._valid_sync_indices.setflags(write=False)

    @classmethod
    def from_xyz_csv(
        cls,
        xyz_path: str | Path,
        camera_array: CameraArray,
        wireframe_segments: list[WireframeSegment] | None = None,
        fps: int = 30,
    ) -> "PlaybackViewModel":
        """Create PlaybackViewModel from an xyz CSV file.

        Convenience factory for post-processing visualization where xyz data
        is loaded from disk rather than live triangulation.
        """
        world_points = WorldPoints.from_csv(xyz_path)
        return cls(
            camera_array=camera_array,
            world_points=world_points,
            wireframe_segments=wireframe_segments,
            fps=fps,
        )

    @classmethod
    def from_camera_array_only(cls, camera_array: CameraArray) -> "PlaybackViewModel":
        """Create a ViewModel with cameras only (no points).

        Used for preview mode before reconstruction — shows camera frustums
        without any tracked points.
        """
        return cls(camera_array=camera_array)

    @property
    def has_points(self) -> bool:
        """True if this contains point data, False if camera-only preview."""
        return self.world_points is not None

    @property
    def min_index(self) -> int:
        if self.world_points is None or self.world_points.min_index is None:
            return 0
        return self.world_points.min_index

    @property
    def max_index(self) -> int:
        if self.world_points is None or self.world_points.max_index is None:
            return 0  # Single frame for camera-only mode
        return self.world_points.max_index

    @property
    def valid_sync_indices(self) -> np.ndarray:
        """Return sorted read-only array of sync indices that have dynamic point data.

        Used for slider navigation - the slider should only stop at frames
        that actually have data, not every frame in the min/max range.
        For sparse data (e.g., every 5th frame), this returns [0, 5, 10, ...]
        """
        return self._valid_sync_indices

    def get_camera_geometry(self, scale: float = 0.0005) -> dict[str, Any] | None:
        """Pass-through to the static camera builder."""
        return build_camera_geometry(self.camera_array, scale=scale)

    def get_camera_positions(self) -> NDArray[np.float64] | None:
        """Get world positions of all cameras.

        Returns (n_cameras, 3) array of camera centers in world coordinates,
        or None if no cameras have extrinsics.

        Used by visualization to compute appropriate camera/view positioning.
        """
        positions = []
        for camera in self.camera_array.cameras.values():
            if camera.rotation is None or camera.translation is None:
                continue
            # Camera center in world: C = -R^T @ t
            center = -camera.rotation.T @ camera.translation
            positions.append(center)

        if not positions:
            return None

        return np.array(positions, dtype=np.float64)

    def get_static_wireframe_data(self) -> NDArray[np.int32]:
        """Return the wireframe as an (L, 2) int32 array of point buffer index pairs."""
        return self._static_lines

    def get_frame_geometry(self, sync_index: int) -> FrameGeometry:
        """
        Returns the point coordinates for a specific frame.

        Crucially, this returns a FIXED SIZE array (N, 3).
        Points missing in this frame are filled with NaN.
        """
        # Initialize with NaN (invisible — Qt3D moves these off-screen)
        points_buffer = np.full((self.n_points, 3), np.nan, dtype=np.float32)

        if sync_index == STATIC_SYNC_INDEX:
            if len(self._static_point_indices) > 0:
                points_buffer[self._static_point_indices] = self._static_coords
            return FrameGeometry(points=points_buffer)

        if len(self._valid_sync_indices) > 0:
            pos = int(np.searchsorted(self._valid_sync_indices, sync_index))
            if pos < len(self._valid_sync_indices) and self._valid_sync_indices[pos] == sync_index:
                start = self._frame_starts[pos]
                end = self._frame_ends[pos]
                points_buffer[self._dyn_point_indices[start:end]] = self._dyn_coords[start:end]

        # Static points (rigid objects) are present at every frame (static takes precedence)
        if len(self._static_point_indices) > 0:
            points_buffer[self._static_point_indices] = self._static_coords

        return FrameGeometry(points=points_buffer)

    def _build_static_topology(self) -> NDArray[np.int32]:
        """
        Converts the logical wireframe (Point A -> Point B) into
        buffer indices (Index 5 -> Index 12).
        """
        lines = []

        for segment in self.wireframe_segments:
            # Wireframe segments use keypoint IDs within object 0
            key_a = (0, segment.point_a_id)
            key_b = (0, segment.point_b_id)
            if key_a in self.id_to_index and key_b in self.id_to_index:
                lines.append([self.id_to_index[key_a], self.id_to_index[key_b]])

        if not lines:
            return np.empty((0, 2), dtype=np.int32)
        return np.array(lines, dtype=np.int32)
