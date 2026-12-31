"""Tests for process_synchronized_recording.

Verifies the batch processing function correctly extracts 2D landmarks
from synchronized multi-camera video recordings.
"""

from pathlib import Path
from threading import Thread, current_thread

import pytest
from av.error import InvalidDataError  # pyright: ignore[reportMissingModuleSource]

from caliscope.cameras.camera_array import CameraArray
from caliscope.core.charuco import Charuco
from caliscope.core.frame_timestamps import FrameTimestamps
from caliscope.core.process_synchronized_recording import (
    FrameData,
    get_initial_thumbnails,
    process_synchronized_recording,
)
from caliscope.recording.frame_source import FrameSource
from caliscope.recording.synchronized_timestamps import SynchronizedTimestamps
from caliscope.task_manager.cancellation import CancellationToken
from caliscope.trackers.charuco_tracker import CharucoTracker

# Test session with 4 cameras and charuco calibration data
TEST_SESSION = Path("tests/sessions/4_cam_recording")
RECORDING_DIR = TEST_SESSION / "calibration" / "extrinsic"


@pytest.fixture
def cameras():
    """Load camera array from test session."""
    camera_array = CameraArray.from_toml(TEST_SESSION / "camera_array.toml")
    return camera_array.cameras


@pytest.fixture
def tracker():
    """Create charuco tracker from test session config."""
    charuco = Charuco.from_toml(TEST_SESSION / "charuco.toml")
    return CharucoTracker(charuco)


@pytest.fixture
def synced_timestamps():
    """Load SynchronizedTimestamps from test session."""
    return SynchronizedTimestamps(FrameTimestamps.from_csv(RECORDING_DIR / "timestamps.csv"))


@pytest.fixture
def video_paths(cameras):
    """Explicit cam_id -> Path mapping for the test session."""
    return {cam_id: RECORDING_DIR / f"cam_{cam_id}.mp4" for cam_id in cameras}


class TestProcessSynchronizedRecording:
    """Tests for process_synchronized_recording function."""

    def test_produces_image_points(self, video_paths, cameras, tracker, synced_timestamps):
        """Verify function returns valid ImagePoints with tracked data."""
        # Process a small subset to keep test fast
        image_points = process_synchronized_recording(
            video_paths,
            cameras,
            tracker,
            synced_timestamps,
            subsample=50,  # Only process every 50th frame for speed
        )

        # Should have detected points
        assert len(image_points.df) > 0

        # Required columns should be present
        required_columns = [
            "sync_index",
            "cam_id",
            "object_id",
            "keypoint_id",
            "img_loc_x",
            "img_loc_y",
        ]
        for col in required_columns:
            assert col in image_points.df.columns

        # Should have data from multiple cameras
        cam_ids_in_data = image_points.df["cam_id"].unique()
        assert len(cam_ids_in_data) > 1

    def test_subsample_reduces_processed_frames(self, video_paths, cameras, tracker, synced_timestamps):
        """Verify subsample parameter reduces frames processed proportionally."""
        # Process every 50th frame (fast)
        all_50 = process_synchronized_recording(
            video_paths,
            cameras,
            tracker,
            synced_timestamps,
            subsample=50,
        )

        # Process every 100th frame (even faster)
        all_100 = process_synchronized_recording(
            video_paths,
            cameras,
            tracker,
            synced_timestamps,
            subsample=100,
        )

        # Should have roughly 2x difference in unique sync indices
        syncs_50 = all_50.df["sync_index"].nunique()
        syncs_100 = all_100.df["sync_index"].nunique()

        # Allow for some flexibility due to rounding
        assert syncs_50 >= syncs_100
        assert syncs_50 <= syncs_100 * 2 + 5  # Allow small margin

    def test_progress_callback_invoked(self, video_paths, cameras, tracker, synced_timestamps):
        """Verify progress callback is called during processing."""
        progress_calls: list[tuple[int, int]] = []

        def on_progress(current: int, total: int) -> None:
            progress_calls.append((current, total))

        process_synchronized_recording(
            video_paths,
            cameras,
            tracker,
            synced_timestamps,
            subsample=100,  # Fast
            on_progress=on_progress,
        )

        # Should have been called
        assert len(progress_calls) > 0

        # First call should be (1, total)
        assert progress_calls[0][0] == 1

        # All calls should have same total
        totals = {t for _, t in progress_calls}
        assert len(totals) == 1

        # Last call's current should equal total
        last_current, last_total = progress_calls[-1]
        assert last_current == last_total

    def test_frame_data_callback_invoked(self, video_paths, cameras, tracker, synced_timestamps):
        """Verify frame_data callback receives frame data for each sync index."""
        frame_data_calls: list[tuple[int, dict[int, FrameData]]] = []

        def on_frame_data(sync_index: int, data: dict[int, FrameData]) -> None:
            frame_data_calls.append((sync_index, data))

        process_synchronized_recording(
            video_paths,
            cameras,
            tracker,
            synced_timestamps,
            subsample=100,  # Fast
            on_frame_data=on_frame_data,
        )

        # Should have been called
        assert len(frame_data_calls) > 0

        # Each call should have frame data with valid structure
        for sync_index, data in frame_data_calls[:5]:  # Check first 5
            assert isinstance(sync_index, int)
            assert isinstance(data, dict)
            # Should have at least some cameras with data
            assert len(data) > 0
            for cam_id, frame_data in data.items():
                assert isinstance(cam_id, int)
                assert frame_data.frame is not None
                assert frame_data.frame.ndim in (2, 3)  # grayscale or BGR depending on tracker

    def test_raises_when_requested_camera_video_is_missing(self, video_paths, cameras, tracker, synced_timestamps):
        """Missing video for a requested camera fails explicitly instead of silently dropping it."""
        incomplete = {cam_id: path for cam_id, path in video_paths.items() if cam_id != 0}
        with pytest.raises(ValueError, match="camera 0"):
            process_synchronized_recording(incomplete, cameras, tracker, synced_timestamps, subsample=100)

    @pytest.mark.parametrize("failure", ["open", "tracker"])
    def test_worker_failure_stops_recording(
        self, failure, tmp_path, monkeypatch, video_paths, cameras, tracker, synced_timestamps
    ):
        failed_cam, other_cam = sorted(cameras)[:2]
        selected = {cam: cameras[cam] for cam in (failed_cam, other_cam)}
        closed: dict[int, Thread] = {}
        close = FrameSource.close

        def record_close(source):
            close(source)
            closed[source.cam_id] = current_thread()

        monkeypatch.setattr(FrameSource, "close", record_close)
        if failure == "open":
            invalid = tmp_path / "invalid.mp4"
            invalid.write_bytes(b"invalid video")
            video_paths[failed_cam] = invalid
        else:
            get_points = tracker.get_points
            calls = 0

            def fail_on_second_frame(frame, cam_id, rotation_count):
                nonlocal calls
                if cam_id == failed_cam:
                    calls += 1
                    if calls == 2:
                        raise ValueError("tracker failed on frame two")
                return get_points(frame, cam_id, rotation_count)

            monkeypatch.setattr(tracker, "get_points", fail_on_second_frame)

        progress: list[tuple[int, int]] = []
        errors: list[Exception] = []

        def record():
            try:
                process_synchronized_recording(
                    video_paths,
                    selected,
                    tracker,
                    synced_timestamps,
                    subsample=10,
                    on_progress=lambda current, total: progress.append((current, total)),
                )
            except Exception as exc:
                errors.append(exc)

        # A missing end-of-stream signal must fail this test without hanging pytest.
        caller = Thread(target=record, daemon=True)
        caller.start()
        caller.join(timeout=10)
        assert not caller.is_alive()
        assert len(errors) == 1
        error = errors[0]
        assert isinstance(error, RuntimeError)
        assert f"camera {failed_cam}" in str(error)
        if failure == "open":
            assert isinstance(error.__cause__, InvalidDataError)
        else:
            assert isinstance(error.__cause__, ValueError)
            assert str(error.__cause__) == "tracker failed on frame two"
            assert failed_cam in closed
        assert other_cam in closed
        assert all(not worker.is_alive() for worker in closed.values())
        assert all(current < total for current, total in progress)


class TestCancellation:
    """Tests for cancellation support."""

    def test_cancellation_stops_processing(self, video_paths, cameras, tracker, synced_timestamps):
        """Verify CancellationToken stops processing gracefully."""
        token = CancellationToken()
        frames_seen: list[int] = []

        def on_frame_data(sync_index: int, data: dict[int, FrameData]) -> None:
            frames_seen.append(sync_index)
            if len(frames_seen) >= 5:
                token.cancel()

        process_synchronized_recording(
            video_paths,
            cameras,
            tracker,
            synced_timestamps,
            subsample=10,  # Process more frames to see cancellation
            on_frame_data=on_frame_data,
            token=token,
        )

        # Should have stopped early (well before processing all frames)
        assert len(frames_seen) < 20  # Would be many more without cancellation


class TestGetInitialThumbnails:
    """Tests for get_initial_thumbnails function."""

    def test_returns_frame_for_each_camera(self, video_paths, cameras):
        """Verify thumbnail extraction returns frame for each camera."""
        thumbnails = get_initial_thumbnails(video_paths, cameras)

        # Should have thumbnails for all cameras with videos
        assert len(thumbnails) > 0

        # Each thumbnail should be a valid BGR image
        for cam_id, thumb in thumbnails.items():
            assert thumb.ndim == 3
            assert thumb.shape[2] == 3  # BGR channels


if __name__ == "__main__":
    # Debug harness
    from pathlib import Path

    debug_dir = Path(__file__).parent / "tmp"
    debug_dir.mkdir(parents=True, exist_ok=True)

    # Load fixtures manually
    camera_array = CameraArray.from_toml(TEST_SESSION / "camera_array.toml")
    cams = camera_array.cameras
    charuco = Charuco.from_toml(TEST_SESSION / "charuco.toml")
    trk = CharucoTracker(charuco)
    synced = SynchronizedTimestamps(FrameTimestamps.from_csv(RECORDING_DIR / "timestamps.csv"))

    # Run a basic test
    print("Testing process_synchronized_recording...")
    debug_video_paths = {cam_id: RECORDING_DIR / f"cam_{cam_id}.mp4" for cam_id in cams}
    image_points = process_synchronized_recording(
        debug_video_paths,
        cams,
        trk,
        synced,
        subsample=50,
    )
    print(f"Found {len(image_points.df)} point observations")
    print(f"Unique sync indices: {image_points.df['sync_index'].nunique()}")
    print(f"Camera IDs in data: {sorted(image_points.df['cam_id'].unique())}")

    # Save for inspection
    output_path = debug_dir / "process_sync_recording_output.csv"
    image_points.df.to_csv(output_path, index=False)
    print(f"Saved to {output_path}")
