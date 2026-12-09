"""Tests for video_utils.read_video_properties (PyAV backend)."""

from pathlib import Path

import pytest

from caliscope.recording.video_utils import read_video_dimensions, read_video_properties

EXTRINSIC_DIR = Path(__file__).parent / "sessions" / "4_cam_recording" / "calibration" / "extrinsic"


class TestReadVideoProperties:
    """read_video_properties returns correct metadata and raises on bad input."""

    def test_returns_correct_metadata_for_test_video(self):
        """Reads a real test video and validates all fields are sensible."""
        video_path = EXTRINSIC_DIR / "cam_0.mp4"
        props = read_video_properties(video_path)

        assert props["fps"] > 0
        assert props["frame_count"] > 0
        assert props["width"] > 0
        assert props["height"] > 0
        assert props["size"] == (props["width"], props["height"])

    def test_file_not_found_raises(self, tmp_path: Path):
        """FileNotFoundError for nonexistent path."""
        with pytest.raises(FileNotFoundError, match="Video file not found"):
            read_video_properties(tmp_path / "nonexistent.mp4")

    def test_corrupt_file_raises_value_error(self, tmp_path: Path):
        """ValueError (not av.error.*) for a file that isn't valid video."""
        fake_video = tmp_path / "not_a_video.mp4"
        fake_video.write_text("this is not a video file")

        with pytest.raises(ValueError, match="Could not open video file"):
            read_video_properties(fake_video)

    def test_consistent_across_cameras(self):
        """All 4 test cameras return plausible, consistent FPS."""
        fps_values = []
        for cam_id in range(4):
            props = read_video_properties(EXTRINSIC_DIR / f"cam_{cam_id}.mp4")
            fps_values.append(props["fps"])

        # All cameras should have the same FPS (within rounding)
        for fps in fps_values:
            assert abs(fps - fps_values[0]) < 0.1


class TestReadVideoDimensions:
    def test_reads_dimensions_without_timing_metadata(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
        video_path = tmp_path / "cam_0.mp4"
        video_path.touch()

        class Stream:
            width = 1920
            height = 1080
            average_rate = None
            frames = 0

        class Container:
            streams = type("Streams", (), {"video": [Stream()]})()

            def __init__(self):
                self.closed = False

            def close(self):
                self.closed = True

        container = Container()
        monkeypatch.setattr("caliscope.recording.video_utils.av.open", lambda _: container)

        assert read_video_dimensions(video_path) == (1920, 1080)
        assert container.closed

    def test_rejects_nonpositive_dimensions_and_closes_container(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
        video_path = tmp_path / "cam_0.mp4"
        video_path.touch()

        class Stream:
            width = 0
            height = 1080

        class Container:
            streams = type("Streams", (), {"video": [Stream()]})()

            def __init__(self):
                self.closed = False

            def close(self):
                self.closed = True

        container = Container()
        monkeypatch.setattr("caliscope.recording.video_utils.av.open", lambda _: container)

        with pytest.raises(ValueError, match="positive video dimensions"):
            read_video_dimensions(video_path)
        assert container.closed


def _write_rotated_mp4(path: Path, rotation_deg: int) -> None:
    import av
    import numpy as np

    with av.open(str(path), "w") as out:
        stream = out.add_stream("libx264", rate=30)
        stream.width = 64
        stream.height = 48
        stream.pix_fmt = "yuv420p"
        if rotation_deg != 0:
            if not hasattr(stream, "set_display_rotation"):
                pytest.skip("PyAV version does not support stream.set_display_rotation")
            stream.set_display_rotation(rotation_deg)
        for _ in range(3):
            frame = av.VideoFrame.from_ndarray(np.zeros((48, 64, 3), dtype=np.uint8), format="bgr24")
            for pkt in stream.encode(frame):
                out.mux(pkt)
        for pkt in stream.encode():
            out.mux(pkt)


class TestDisplayRotation:
    @pytest.mark.parametrize(
        ("written_deg", "expected_deg"),
        [(0, 0), (90, 90), (-90, -90), (180, 180), (270, -90)],
    )
    def test_read_video_properties_reports_display_rotation(
        self, tmp_path: Path, written_deg: int, expected_deg: int
    ) -> None:
        video_path = tmp_path / f"rot_{written_deg}.mp4"
        _write_rotated_mp4(video_path, written_deg)

        props = read_video_properties(video_path)
        assert props["size"] == (64, 48)
        assert props["display_rotation"] == expected_deg

    def test_first_frame_fallback_when_coded_side_data_absent(self, tmp_path: Path) -> None:
        """Simulates PyAV < 19.0 (no coded_side_data) falling back to first-frame DISPLAYMATRIX."""
        from types import SimpleNamespace

        from caliscope.recording.video_utils import read_display_rotation

        video_path = tmp_path / "rot_neg90.mp4"
        _write_rotated_mp4(video_path, -90)

        fake_stream = SimpleNamespace(codec_context=SimpleNamespace(), metadata={})
        assert read_display_rotation(fake_stream, probe_path=video_path) == -90  # type: ignore[arg-type]

    @pytest.mark.parametrize(
        ("rotate_tag", "expected_deg"),
        [
            ("90", -90),
            ("-90", 90),
            ("180", 180),
            ("270", 90),
            ("0", 0),
            ("inf", 0),
            ("-inf", 0),
            ("nan", 0),
            ("bad", 0),
        ],
    )
    def test_legacy_rotate_metadata_tag_fallback(self, rotate_tag: str, expected_deg: int) -> None:
        """Legacy clockwise rotate tag negates to CCW degrees and ignores non-finite/invalid values."""
        from types import SimpleNamespace

        from caliscope.recording.video_utils import read_display_rotation

        fake_stream = SimpleNamespace(
            codec_context=SimpleNamespace(coded_side_data={}), metadata={"rotate": rotate_tag}
        )
        assert read_display_rotation(fake_stream) == expected_deg  # type: ignore[arg-type]


if __name__ == "__main__":
    debug_dir = Path(__file__).parent / "tmp"
    debug_dir.mkdir(parents=True, exist_ok=True)

    for cam_id in range(4):
        path = EXTRINSIC_DIR / f"cam_{cam_id}.mp4"
        props = read_video_properties(path)
        print(f"cam_{cam_id}: {props}")
