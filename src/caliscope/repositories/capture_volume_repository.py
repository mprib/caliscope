"""Read and write a capture volume snapshot in one directory."""

from pathlib import Path
import logging

from caliscope.cameras.camera_array import CameraArray
from caliscope.core.constraints import ConstraintSet
from caliscope.core.point_data import ImagePoints, WorldPoints
from caliscope.core.capture_volume import CaptureVolume
from caliscope.persistence import PersistenceError

logger = logging.getLogger(__name__)


class CaptureVolumeRepository:
    """Store the cameras, image points, world points and optional constraints together.

    The workspace coordinator keeps this repository across operations so a
    change of coordinate frame can reuse the existing image points file.
    """

    def __init__(self, base_path: Path) -> None:
        """
        Initialize repository for a specific capture volume directory.

        Args:
            base_path: Snapshot directory, normally outputs/extrinsic/capture_volume.
        """
        self.base_path = base_path

        # Define file paths relative to base_path (directory created lazily on save)
        self.camera_array_path = base_path / "camera_array.toml"
        self.image_points_path = base_path / "image_points.csv"
        self.world_points_path = base_path / "world_points.csv"

        # Tracks the last ImagePoints object known to match image_points.csv on disk
        # so rigid transforms (rotate, set origin) skip rewriting unchanged 2D observations.
        self._last_saved_image_points: ImagePoints | None = None
        self._last_saved_image_points_stat: tuple[int, int] | None = None

    def _image_points_stat(self) -> tuple[int, int] | None:
        try:
            st = self.image_points_path.stat()
        except OSError:
            return None
        return (st.st_mtime_ns, st.st_size)

    def load(self) -> CaptureVolume:
        """
        Load complete capture volume from self-contained directory.

        Returns:
            CaptureVolume with all components loaded and validated

        Raises:
            PersistenceError: If any required file is missing or corrupted
        """
        try:
            # Load components in dependency order
            camera_array = CameraArray.from_toml(self.camera_array_path)
            image_points = ImagePoints.from_csv(self.image_points_path)
            image_points_stat = self._image_points_stat()
            world_points = WorldPoints.from_csv(self.world_points_path)

            constraints_path = self.base_path / "constraints.toml"
            constraints = ConstraintSet.from_toml(constraints_path) if constraints_path.exists() else None

            capture_volume = CaptureVolume(
                camera_array=camera_array,
                image_points=image_points,
                world_points=world_points,
                constraints=constraints,
            )
            self._last_saved_image_points = image_points
            self._last_saved_image_points_stat = image_points_stat
            return capture_volume
        except FileNotFoundError as e:
            raise PersistenceError(
                f"Capture volume file missing at {self.base_path}: {e}. "
                f"Expected files: camera_array.toml, image_points.csv, world_points.csv"
            ) from e
        except Exception as e:
            raise PersistenceError(f"Failed to load capture volume from {self.base_path}: {e}") from e

    def save(self, capture_volume: CaptureVolume) -> None:
        """
        Save the snapshot one file at a time.

        Skip the image points CSV when both the ImagePoints instance and
        the file metadata match the last load or save on this repository.

        Args:
            capture_volume: CaptureVolume to persist

        Raises:
            PersistenceError: If any write operation fails
        """
        try:
            self.base_path.mkdir(parents=True, exist_ok=True)
            capture_volume.camera_array.to_toml(self.camera_array_path)
            image_points_unchanged = (
                capture_volume.image_points is self._last_saved_image_points
                and self._last_saved_image_points_stat is not None
                and self._image_points_stat() == self._last_saved_image_points_stat
            )
            if not image_points_unchanged:
                capture_volume.image_points.to_csv(self.image_points_path)
                self._last_saved_image_points = capture_volume.image_points
                self._last_saved_image_points_stat = self._image_points_stat()
            capture_volume.world_points.to_csv(self.world_points_path)

            constraints_path = self.base_path / "constraints.toml"
            if capture_volume.constraints is not None:
                capture_volume.constraints.to_toml(constraints_path)
            elif constraints_path.exists():
                constraints_path.unlink()

            logger.info(f"Successfully saved CaptureVolume to {self.base_path}")
        except Exception as e:
            raise PersistenceError(f"Failed to save capture volume to {self.base_path}: {e}") from e
