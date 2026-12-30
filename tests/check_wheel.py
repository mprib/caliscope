"""Exercise an installed wheel without pytest or a development checkout on sys.path."""

import sys
from importlib.util import find_spec
from pathlib import Path

import numpy as np

from caliscope.api import ArucoTracker, Charuco, CharucoTracker
from caliscope.recording.frame_source import FrameSource

TESTS = Path(__file__).resolve().parent


def check_calibration() -> None:
    session = TESTS / "sessions" / "post_optimization"
    aruco = ArucoTracker(inverted=True)
    charuco = CharucoTracker(Charuco.from_toml(session / "charuco.toml"))
    video = session / "calibration" / "extrinsic" / "cam_0.mp4"
    with FrameSource.from_path(video, cam_id=0, pixel_format=aruco.pixel_format) as source:
        packet = source.next_frame()
        assert packet is not None
        assert len(aruco.get_points(packet.frame).keypoint_id) > 0
        assert len(charuco.get_points(packet.frame).keypoint_id) > 0


def check_tracking() -> None:
    from caliscope.trackers.model_card import ModelCard
    from caliscope.trackers.onnx_tracker import OnnxTracker

    fixtures = TESTS / "fixtures" / "onnx"
    tracker = OnnxTracker(ModelCard.from_toml(fixtures / "simcc_3pt.toml", models_dir=fixtures))
    points = tracker.get_points(np.zeros((480, 640, 3), dtype=np.uint8))
    np.testing.assert_array_equal(points.keypoint_id, [0, 1, 2])


def check_gui() -> None:
    from PySide6.QtCore import QTimer
    from PySide6.QtWidgets import QApplication

    from caliscope.__main__ import CLI_parser

    windows: list[str] = []

    def inspect_windows() -> None:
        windows.extend(w.windowTitle() for w in QApplication.topLevelWidgets() if w.isVisible())
        QApplication.quit()

    QTimer.singleShot(0, inspect_windows)
    CLI_parser()
    assert "Caliscope" in windows


if __name__ == "__main__":
    install = sys.argv.pop(1)
    assert install in {"base", "tracking", "gui"}
    assert (find_spec("PySide6") is not None) == (install == "gui")
    assert (find_spec("onnxruntime") is not None) == (install != "base")
    check_calibration()
    if install != "base":
        check_tracking()
    if install == "gui":
        check_gui()
