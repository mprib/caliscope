"""Tests for WorkspaceCoordinator's extrinsic constraint-factory wiring.

Charuco calibration used to run with constraints=None: board geometry seeded
PnP but never entered bundle adjustment as a constraint. These tests confirm
create_extrinsic_calibration_presenter() wires a constraint factory that
compiles board-geometry distance constraints for the default (charuco)
target, and still wires the ArUco marker-set factory for the ArUco target.
"""

import threading
from pathlib import Path
import numpy as np
import pytest
from PySide6.QtTest import QSignalSpy

from caliscope.cameras.camera_array import CameraArray, CameraData
from caliscope.core.capture_volume import CaptureVolume
from caliscope.workspace_coordinator import WorkspaceCoordinator


@pytest.fixture
def coordinator(tmp_path: Path, qapp) -> WorkspaceCoordinator:
    return WorkspaceCoordinator(tmp_path)


def test_charuco_extrinsic_presenter_gets_board_geometry_constraints(coordinator: WorkspaceCoordinator):
    """Default routing is charuco/charuco; the presenter's constraint factory
    should compile a non-empty ConstraintSet from board geometry, not None."""
    assert coordinator.targets_repository.extrinsic_target_type == "charuco"

    presenter = coordinator.create_extrinsic_calibration_presenter()

    assert presenter._constraint_factory is not None
    constraints = presenter._constraint_factory()
    assert constraints is not None
    assert len(constraints.distances) > 0
    assert constraints.static_object_ids == frozenset()
    assert constraints.centroid_distances == ()
    assert presenter._extrinsic_target_type == "charuco"


def test_aruco_extrinsic_presenter_gets_marker_set_constraints(coordinator: WorkspaceCoordinator):
    """Switching routing to aruco keeps the marker-set constraint factory
    (regression check for the branch this task modified)."""
    routing = coordinator.targets_repository.get_routing()
    coordinator.targets_repository.save_routing(
        type(routing)(
            intrinsic_target_type=routing.intrinsic_target_type,
            extrinsic_target_type="aruco",
            extrinsic_charuco_same_as_intrinsic=routing.extrinsic_charuco_same_as_intrinsic,
        )
    )

    presenter = coordinator.create_extrinsic_calibration_presenter()

    assert presenter._constraint_factory is not None
    constraints = presenter._constraint_factory()
    assert constraints is not None
    assert len(constraints.distances) > 0
    assert presenter._extrinsic_target_type == "aruco"


def test_empty_workspace_video_status_is_not_ready(coordinator: WorkspaceCoordinator):
    status = coordinator.get_workflow_status()

    assert status.intrinsic_videos_available is False
    assert status.extrinsic_videos_available is False
    assert status.extrinsic_video_issues[0].code == "missing_camera_video"


def test_deleted_extrinsic_video_is_reported_as_missing(
    coordinator: WorkspaceCoordinator,
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setattr(
        "caliscope.workspace_coordinator.read_video_properties",
        lambda _path: {"size": (640, 480)},
    )
    extrinsic = coordinator.workspace_guide.extrinsic_dir
    intrinsic = coordinator.workspace_guide.intrinsic_dir
    for cam_id in (0, 1):
        (extrinsic / f"cam_{cam_id}.mp4").touch()
        (intrinsic / f"cam_{cam_id}.mp4").touch()
    coordinator.load_camera_array()

    (extrinsic / "cam_1.mp4").unlink()
    status = coordinator.get_workflow_status()

    assert status.camera_count == 2
    assert status.extrinsic_videos_available is False
    assert status.extrinsic_videos_missing == [1]
    assert [issue.relative_path for issue in status.extrinsic_video_issues] == ["calibration/extrinsic/cam_1.mp4"]
    assert status.intrinsic_videos_missing == []
    assert status.intrinsic_video_issues == ()


def test_directory_change_discovers_cameras_and_keeps_persisted_calibration(
    coordinator: WorkspaceCoordinator,
    monkeypatch: pytest.MonkeyPatch,
    qtbot,
):
    reader_threads = []

    def read_video_properties(_path):
        reader_threads.append(threading.current_thread())
        return {"size": (640, 480)}

    monkeypatch.setattr("caliscope.workspace_coordinator.read_video_properties", read_video_properties)
    calibrated = CameraData(cam_id=0, size=(640, 480), matrix=np.eye(3), distortions=np.zeros(5))
    coordinator.camera_repository.save(CameraArray({0: calibrated}))
    extrinsic = coordinator.workspace_guide.extrinsic_dir
    intrinsic = coordinator.workspace_guide.intrinsic_dir
    for cam_id in (0, 1):
        (extrinsic / f"cam_{cam_id}.mp4").touch()
        (intrinsic / f"cam_{cam_id}.mp4").touch()

    assert coordinator.camera_array.cameras == {}
    assert coordinator.multi_camera_tab_enabled is False

    # First poll establishes empty baseline if not yet loaded, or discovers immediately
    coordinator.poll_workspace_now()
    # Trigger diff by simulating initial baseline before files appeared
    coordinator._workspace_snapshot = None
    coordinator._discover_new_cameras()
    qtbot.waitUntil(lambda: 1 in coordinator.camera_array.cameras)

    assert reader_threads
    assert all(thread is not threading.main_thread() for thread in reader_threads)
    assert tuple(coordinator.camera_array.cameras) == (0, 1)
    assert coordinator.camera_array.cameras[0].matrix is not None
    assert coordinator.camera_repository.load().cameras[0].matrix is not None
    assert coordinator.cameras_tab_enabled is True
    assert coordinator.multi_camera_tab_enabled is True


def test_reconstruction_status_counts_all_sessions_and_ready_sessions(
    coordinator: WorkspaceCoordinator,
):
    coordinator.camera_array = CameraArray(
        {
            0: CameraData(cam_id=0, size=(640, 480)),
            2: CameraData(cam_id=2, size=(640, 480)),
        }
    )
    recordings = coordinator.workspace_guide.recording_dir
    ready = recordings / "ready"
    partial = recordings / "partial"
    empty = recordings / "empty"
    for session in (ready, partial, empty):
        session.mkdir()
    for cam_id in (0, 2):
        (ready / f"cam_{cam_id}.mp4").touch()
    (partial / "cam_0.mp4").touch()

    status = coordinator.get_workflow_status()

    assert status.recording_names == ["empty", "partial", "ready"]
    assert status.ready_recording_names == ["ready"]
    assert status.recordings_available is True
    assert [issue.relative_path for issue in status.recording_issues] == [
        "recordings/empty/cam_0.mp4",
        "recordings/empty/cam_2.mp4",
        "recordings/partial/cam_2.mp4",
    ]


def test_reconstruction_tab_only_requires_capture_volume_bundle(
    coordinator: WorkspaceCoordinator,
):
    assert coordinator.workspace_guide.assess_recordings([]) == {}
    coordinator.capture_volume_repository.camera_array_path.parent.mkdir(parents=True, exist_ok=True)
    coordinator.capture_volume_repository.camera_array_path.touch()

    assert coordinator.reconstruction_tab_enabled is True


def test_recording_sessions_and_videos_are_polled_not_watched(
    coordinator: WorkspaceCoordinator,
):
    """Workspace change detection uses off-thread polling with no QFileSystemWatcher."""
    assert not hasattr(coordinator, "_watcher")

    session = coordinator.workspace_guide.recording_dir / "walk"
    session.mkdir()
    video = session / "cam_0.mp4"
    video.touch()

    coordinator.poll_workspace_now()

    assert coordinator._workspace_snapshot is not None
    assert "walk" in coordinator._workspace_snapshot.recordings


@pytest.mark.parametrize("linked_inputs", [False, True], ids=["regular", "linked-session-and-video"])
def test_recording_poll_reports_each_change_once(
    coordinator: WorkspaceCoordinator,
    tmp_path: Path,
    linked_inputs: bool,
):
    """Each session or video change produces one signal, and a quiet poll none."""
    session = coordinator.workspace_guide.recording_dir / "walk"
    if linked_inputs:
        session_target = tmp_path / "external-session"
        video_target = tmp_path / "external-cam_4.mp4"
        session_target.mkdir()
        video_target.write_bytes(b"first")
        try:
            session.symlink_to(session_target, target_is_directory=True)
            video = session / "cam_4.mp4"
            video.symlink_to(video_target)
        except OSError as error:
            pytest.skip(f"symlinks are unavailable: {error}")
    else:
        session.mkdir()
        video = session / "cam_4.mp4"
        video.write_bytes(b"first")
    coordinator.poll_workspace_now()

    sessions_spy = QSignalSpy(coordinator.recording_sessions_changed)
    session_spy = QSignalSpy(coordinator.recording_session_changed)

    def emitted_sessions(spy: QSignalSpy) -> list[str]:
        return [str(spy.at(index)[0]) for index in range(spy.count())]

    (session / "notes.txt").touch()
    coordinator.poll_workspace_now()
    assert sessions_spy.count() == 0
    assert emitted_sessions(session_spy) == ["walk"]

    video.write_bytes(b"changed")
    coordinator.poll_workspace_now()
    assert emitted_sessions(session_spy) == ["walk", "walk"]

    # Atomic replacement keeps the name, so it reads as an edit of that video.
    replacement = session / "replacement.tmp"
    replacement.write_bytes(b"replacement")
    replacement.replace(video)
    coordinator.poll_workspace_now()
    assert emitted_sessions(session_spy) == ["walk", "walk", "walk"]

    coordinator.poll_workspace_now()
    assert sessions_spy.count() == 0
    assert session_spy.count() == 3


def test_rotation_from_multi_camera_presenter_is_persisted(tmp_path: Path, qapp):
    """The presenter must not mutate the coordinator's cameras in place, or the
    coordinator sees no change and skips the save."""
    camera = CameraData(cam_id=0, size=(640, 480), matrix=np.eye(3), distortions=np.zeros(5))
    coordinator = WorkspaceCoordinator(tmp_path)
    coordinator.camera_repository.save(CameraArray({0: camera}))
    coordinator.load_camera_array()
    assert coordinator.camera_array.cameras[0].rotation_count == 0

    presenter = coordinator.create_multi_camera_presenter()
    presenter.rotation_changed.connect(coordinator.persist_camera_rotation)
    presenter.set_cameras(coordinator.camera_array.cameras)
    rotation_spy = QSignalSpy(coordinator.camera_rotation_changed)
    calibration_spy = QSignalSpy(coordinator.calibration_changed)

    presenter.set_rotation(0, 1)

    assert coordinator.camera_repository.load().cameras[0].rotation_count == 1
    assert rotation_spy.count() == 1
    assert rotation_spy.at(0) == [0, 1]
    assert calibration_spy.count() == 0
    presenter.cleanup()


def test_generated_outputs_never_write_into_read_only_input_dirs(tmp_path: Path, qapp):
    """All generated artifacts live under outputs/, leaving input directories strictly read-only."""
    import os
    import shutil
    import pandas as pd
    from caliscope.core.point_data import ImagePoints
    from caliscope.recording.synchronized_timestamps import SynchronizedTimestamps

    session_src = Path("tests/sessions/4_cam_recording/calibration/extrinsic")
    intrinsic_dir = tmp_path / "calibration" / "intrinsic"
    extrinsic_dir = tmp_path / "calibration" / "extrinsic"
    recording_session = tmp_path / "recordings" / "walk_01"
    for d in (intrinsic_dir, extrinsic_dir, recording_session):
        d.mkdir(parents=True, exist_ok=True)
        shutil.copy(session_src / "cam_0.mp4", d / "cam_0.mp4")

    before_trees = {
        d: sorted(p.relative_to(d).as_posix() for p in d.rglob("*"))
        for d in (intrinsic_dir, extrinsic_dir, recording_session)
    }

    try:
        for d in (intrinsic_dir, extrinsic_dir, recording_session):
            os.chmod(d, 0o555)

        coordinator = WorkspaceCoordinator(tmp_path)
        try:
            # CaptureVolumeRepository must not eagerly mkdir on open
            assert not coordinator.workspace_guide.capture_volume_dir.exists()

            # Persist extrinsic image points -> goes under outputs/extrinsic/CHARUCO/
            ip = ImagePoints(
                pd.DataFrame(
                    {
                        "sync_index": [0],
                        "cam_id": [0],
                        "object_id": [0],
                        "keypoint_id": [0],
                        "img_loc_x": [10.0],
                        "img_loc_y": [20.0],
                    }
                )
            )
            coordinator.persist_extrinsic_image_points(ip, "CHARUCO")
            assert coordinator.workspace_guide.extrinsic_image_points_path("CHARUCO").exists()
            assert (
                coordinator.workspace_guide.outputs_dir
                in coordinator.workspace_guide.extrinsic_image_points_path("CHARUCO").parents
            )

            # Pure in-memory timestamp inference writes nothing to recording_session
            video_set = coordinator.workspace_guide.recording_video_set("walk_01")
            synced = SynchronizedTimestamps.from_video_set(video_set, [0])
            assert len(synced.sync_indices) > 0
        finally:
            coordinator.cleanup()

        after_trees = {
            d: sorted(p.relative_to(d).as_posix() for p in d.rglob("*"))
            for d in (intrinsic_dir, extrinsic_dir, recording_session)
        }
        assert after_trees == before_trees
    finally:
        for d in (intrinsic_dir, extrinsic_dir, recording_session):
            os.chmod(d, 0o755)


# ---------------------------------------------------------------------------
# GH #1047: Detection rotation persistence with calibration snapshots
# ---------------------------------------------------------------------------


def _make_calibrated_camera(
    cam_id: int,
    *,
    rotation_count: int = 0,
    tx: float = 0.0,
) -> CameraData:
    return CameraData(
        cam_id=cam_id,
        size=(640, 480),
        rotation_count=rotation_count,
        matrix=np.array([[500.0, 0.0, 320.0], [0.0, 500.0, 240.0], [0.0, 0.0, 1.0]]),
        distortions=np.zeros(5),
        rotation=np.eye(3),
        translation=np.array([tx, 0.0, 2.0]),
    )


def _make_capture_volume(cameras: dict[int, CameraData]) -> CaptureVolume:
    import pandas as pd
    from caliscope.core.point_data import ImagePoints, WorldPoints

    cam_ids = sorted(cameras)
    img_rows = [
        {
            "sync_index": 0,
            "cam_id": cid,
            "object_id": 0,
            "keypoint_id": kp,
            "img_loc_x": 320.0 + kp * 10.0,
            "img_loc_y": 240.0 + kp * 5.0,
        }
        for cid in cam_ids
        for kp in range(4)
    ]
    world_rows = [
        {
            "sync_index": 0,
            "frame_time": 0.0,
            "object_id": 0,
            "keypoint_id": kp,
            "x_coord": float(kp) * 0.1,
            "y_coord": float(kp) * 0.05,
            "z_coord": 0.0,
        }
        for kp in range(4)
    ]
    return CaptureVolume(
        camera_array=CameraArray(cameras),
        image_points=ImagePoints(pd.DataFrame(img_rows)),
        world_points=WorldPoints(pd.DataFrame(world_rows)),
    )


def _wait_for_signal(signal, timeout_ms: int = 5000) -> bool:
    from PySide6.QtCore import QEventLoop, QTimer

    loop = QEventLoop()
    fired = [False]

    def _on_signal(*_args):
        fired[0] = True
        loop.quit()

    signal.connect(_on_signal)
    QTimer.singleShot(timeout_ms, loop.quit)
    loop.exec()
    try:
        signal.disconnect(_on_signal)
    except (RuntimeError, TypeError):
        pass
    return fired[0]


def _load_coordinator_workspace(coordinator: WorkspaceCoordinator) -> None:
    handle = coordinator.load_workspace()
    coordinator.start_load(handle)
    assert _wait_for_signal(coordinator.workspace_loaded), "workspace_loaded timed out"


def _assert_camera_isolated(ws_cam: CameraData, cv_cam: CameraData) -> None:
    assert ws_cam is not cv_cam
    for field_name in ("matrix", "distortions", "rotation", "translation"):
        ws_arr = getattr(ws_cam, field_name)
        cv_arr = getattr(cv_cam, field_name)
        assert ws_arr is not None and cv_arr is not None
        assert not np.shares_memory(ws_arr, cv_arr)


def test_detection_rotation_preserved_on_reopen_with_snapshot(tmp_path: Path, qapp, monkeypatch):
    """GH #1047: Reopening a calibrated project retains workspace rotation_count
    without modifying or aliasing the capture-volume snapshot."""
    seed = WorkspaceCoordinator(tmp_path)
    try:
        cameras = {0: _make_calibrated_camera(0, tx=-0.5), 1: _make_calibrated_camera(1, tx=0.5)}
        volume = _make_capture_volume(cameras)
        seed.camera_repository.save(volume.camera_array)
        seed.capture_volume_repository.save(volume)
    finally:
        seed.cleanup()

    coord1 = WorkspaceCoordinator(tmp_path)
    try:
        _load_coordinator_workspace(coord1)
        assert coord1.capture_volume is not None
        _assert_camera_isolated(coord1.camera_array.cameras[0], coord1.capture_volume.camera_array.cameras[0])

        snapshot_path = coord1.capture_volume_repository.camera_array_path
        before_bytes = snapshot_path.read_bytes()
        before_mtime_ns = snapshot_path.stat().st_mtime_ns

        save_calls = []
        orig_save = coord1.capture_volume_repository.save
        monkeypatch.setattr(
            coord1.capture_volume_repository,
            "save",
            lambda cv: (save_calls.append(cv), orig_save(cv)),
        )

        coord1.persist_camera_rotation(0, 1)

        assert save_calls == []
        assert snapshot_path.read_bytes() == before_bytes
        assert snapshot_path.stat().st_mtime_ns == before_mtime_ns
        assert coord1.capture_volume.camera_array.cameras[0].rotation_count == 0
        assert coord1.camera_array.cameras[0].rotation_count == 1
    finally:
        coord1.cleanup()

    coord2 = WorkspaceCoordinator(tmp_path)
    try:
        _load_coordinator_workspace(coord2)
        assert coord2.capture_volume is not None
        ws_cam0 = coord2.camera_array.cameras[0]
        cv_cam0 = coord2.capture_volume.camera_array.cameras[0]
        assert ws_cam0.rotation_count == 1
        assert cv_cam0.rotation_count == 0
        _assert_camera_isolated(ws_cam0, cv_cam0)
        assert np.allclose(ws_cam0.matrix, cv_cam0.matrix)
        assert np.allclose(ws_cam0.distortions, cv_cam0.distortions)
        assert np.allclose(ws_cam0.rotation, cv_cam0.rotation)
        assert np.allclose(ws_cam0.translation, cv_cam0.translation)
    finally:
        coord2.cleanup()


def test_reopen_discovery_stub_preserves_snapshot_fallback_while_explicit_zero_wins(tmp_path: Path, qapp):
    """O1: Missing workspace record falls back to snapshot rotation_count;
    explicitly saved rotation_count=0 overrides the snapshot."""
    import shutil

    video_src = Path("tests/sessions/4_cam_recording/calibration/extrinsic/cam_0.mp4")
    extrinsic_dir = tmp_path / "calibration" / "extrinsic"
    extrinsic_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy(video_src, extrinsic_dir / "cam_0.mp4")
    shutil.copy(video_src, extrinsic_dir / "cam_1.mp4")

    seed = WorkspaceCoordinator(tmp_path)
    try:
        bundle_cameras = {
            0: _make_calibrated_camera(0, rotation_count=2, tx=-0.5),
            1: _make_calibrated_camera(1, rotation_count=2, tx=0.5),
        }
        seed.capture_volume_repository.save(_make_capture_volume(bundle_cameras))
        # Workspace TOML omits cam 0 entirely, and explicitly stores 0 for cam 1.
        seed.camera_repository.save(CameraArray({1: _make_calibrated_camera(1, rotation_count=0, tx=0.5)}))
    finally:
        seed.cleanup()

    coord = WorkspaceCoordinator(tmp_path)
    try:
        _load_coordinator_workspace(coord)
        assert coord.camera_array.cameras[0].rotation_count == 2
        assert coord.camera_array.cameras[1].rotation_count == 0
    finally:
        coord.cleanup()


def test_detection_rotation_preserved_on_capture_volume_update_and_membership(tmp_path: Path, qapp):
    """GH #1047 + O2: update_capture_volume preserves workspace rotation_count,
    retains unposed workspace-only cameras, drops stale workspace-only posed cameras,
    and delivers status_changed on the GUI thread."""
    from PySide6.QtCore import QThread

    seed = WorkspaceCoordinator(tmp_path)
    try:
        bundle_cameras = {0: _make_calibrated_camera(0, tx=-0.5), 1: _make_calibrated_camera(1, tx=0.5)}
        volume = _make_capture_volume(bundle_cameras)
        seed.capture_volume_repository.save(volume)
        workspace_cameras = {
            0: _make_calibrated_camera(0, tx=-0.5),
            1: _make_calibrated_camera(1, tx=0.5),
            4: CameraData(cam_id=4, size=(640, 480), rotation_count=1),  # unposed new camera
            9: _make_calibrated_camera(9, tx=3.0),  # stale workspace-only posed camera
        }
        seed.camera_repository.save(CameraArray(workspace_cameras))
    finally:
        seed.cleanup()

    coord = WorkspaceCoordinator(tmp_path)
    try:
        _load_coordinator_workspace(coord)
        assert 4 in coord.camera_array.cameras
        assert 9 not in coord.camera_array.cameras

        # Re-insert a stale workspace-only posed camera to exercise update_capture_volume directly.
        coord.camera_array.cameras[9] = _make_calibrated_camera(9, tx=3.0)
        coord.persist_camera_rotation(0, 1)

        assert coord.capture_volume is not None
        rotated_volume = coord.capture_volume.rotate("z", 15.0)
        assert rotated_volume.camera_array.cameras[0].rotation_count == 0

        signal_threads: list[QThread] = []
        coord.status_changed.connect(lambda: signal_threads.append(QThread.currentThread()))

        coord.update_capture_volume(rotated_volume)
        assert _wait_for_signal(coord.status_changed), "status_changed timed out"

        assert signal_threads == [qapp.thread()]
        assert coord.camera_array.cameras[0].rotation_count == 1
        assert coord.camera_repository.load().cameras[0].rotation_count == 1
        assert 4 in coord.camera_array.cameras
        assert coord.camera_array.cameras[4].rotation_count == 1
        assert 9 not in coord.camera_array.cameras
        _assert_camera_isolated(coord.camera_array.cameras[0], coord.capture_volume.camera_array.cameras[0])
        assert np.allclose(coord.camera_array.cameras[0].rotation, rotated_volume.camera_array.cameras[0].rotation)
        assert np.allclose(
            coord.camera_array.cameras[0].translation, rotated_volume.camera_array.cameras[0].translation
        )
    finally:
        coord.cleanup()

    reopened = WorkspaceCoordinator(tmp_path)
    try:
        _load_coordinator_workspace(reopened)
        assert reopened.camera_array.cameras[0].rotation_count == 1
        assert reopened.camera_array.cameras[4].rotation_count == 1
        assert 9 not in reopened.camera_array.cameras
        assert np.allclose(reopened.camera_array.cameras[0].rotation, rotated_volume.camera_array.cameras[0].rotation)
    finally:
        reopened.cleanup()


def test_update_capture_volume_sync_workspace_save_beats_inflight_bundle_save(tmp_path: Path, qapp, monkeypatch):
    """C1: Rotating a camera while a bundle save is in flight is not overwritten on disk."""
    coord = WorkspaceCoordinator(tmp_path)
    coord._capture_volume_save_debounce_ms = 0
    try:
        cameras = {0: _make_calibrated_camera(0, tx=-0.5), 1: _make_calibrated_camera(1, tx=0.5)}
        vol = _make_capture_volume(cameras)
        coord.camera_repository.save(vol.camera_array)
        coord.load_camera_array()

        entered = threading.Event()
        release = threading.Event()
        orig_save = coord.capture_volume_repository.save

        def gated_save(cv):
            entered.set()
            release.wait(timeout=5.0)
            orig_save(cv)

        monkeypatch.setattr(coord.capture_volume_repository, "save", gated_save)

        rotated = vol.rotate("z", 20.0)
        coord.update_capture_volume(rotated)
        assert entered.wait(timeout=5.0)

        coord.persist_camera_rotation(0, 2)
        release.set()
        assert _wait_for_signal(coord.status_changed), "status_changed timed out"

        assert coord.camera_repository.load().cameras[0].rotation_count == 2
    finally:
        coord.cleanup()

    reopened = WorkspaceCoordinator(tmp_path)
    try:
        _load_coordinator_workspace(reopened)
        assert reopened.camera_array.cameras[0].rotation_count == 2
        assert np.allclose(reopened.camera_array.cameras[0].rotation, rotated.camera_array.cameras[0].rotation)
    finally:
        reopened.cleanup()


def test_update_capture_volume_coalesces_concurrent_saves_and_recovers_from_failure(tmp_path: Path, qapp, monkeypatch):
    """C2: Concurrent updates serialize with latest-wins coalescing (A -> B, C saves A then C),
    and a failed worker still drains pending saves and unlocks future saves."""
    coord = WorkspaceCoordinator(tmp_path)
    coord._capture_volume_save_debounce_ms = 0
    try:
        base = _make_capture_volume({0: _make_calibrated_camera(0, tx=-0.5), 1: _make_calibrated_camera(1, tx=0.5)})
        coord.camera_repository.save(base.camera_array)
        coord.load_camera_array()

        vol_a = base.rotate("z", 10.0)
        vol_b = base.rotate("z", 20.0)
        vol_c = base.rotate("z", 30.0)

        entered_a = threading.Event()
        release_a = threading.Event()
        saved_volumes: list[object] = []
        orig_save = coord.capture_volume_repository.save

        def tracking_save(cv):
            saved_volumes.append(cv)
            if len(saved_volumes) == 1:
                entered_a.set()
                release_a.wait(timeout=5.0)
            orig_save(cv)

        monkeypatch.setattr(coord.capture_volume_repository, "save", tracking_save)

        coord.update_capture_volume(vol_a)
        assert entered_a.wait(timeout=5.0)
        coord.update_capture_volume(vol_b)
        coord.update_capture_volume(vol_c)
        release_a.set()
        assert _wait_for_signal(coord.status_changed), "status_changed timed out"

        assert saved_volumes == [vol_a, vol_c]
        reloaded = coord.capture_volume_repository.load()
        assert np.allclose(reloaded.camera_array.cameras[0].rotation, vol_c.camera_array.cameras[0].rotation)
        assert np.allclose(
            reloaded.world_points.df[["x_coord", "y_coord", "z_coord"]],
            vol_c.world_points.df[["x_coord", "y_coord", "z_coord"]],
        )

        # Now inject a non-PersistenceError failure with a pending update, then a lone failure.
        vol_d = base.rotate("z", 40.0)
        vol_e = base.rotate("z", 50.0)
        fail_entered = threading.Event()
        fail_release = threading.Event()
        attempt = [0]

        def failing_then_ok(cv):
            attempt[0] += 1
            if attempt[0] == 1:
                fail_entered.set()
                fail_release.wait(timeout=5.0)
                raise RuntimeError("transient disk error")
            if attempt[0] == 3:
                raise RuntimeError("lone failure")
            orig_save(cv)

        monkeypatch.setattr(coord.capture_volume_repository, "save", failing_then_ok)

        coord.update_capture_volume(vol_d)
        assert fail_entered.wait(timeout=5.0)
        coord.update_capture_volume(vol_e)
        fail_release.set()
        assert _wait_for_signal(coord.status_changed), "pending save after failure timed out"
        reloaded_e = coord.capture_volume_repository.load()
        assert np.allclose(reloaded_e.camera_array.cameras[0].rotation, vol_e.camera_array.cameras[0].rotation)

        # Lone failure must still clear in-flight state so a later save runs.
        coord.update_capture_volume(vol_d)
        assert _wait_for_signal(coord.status_changed), "lone failure completion timed out"
        coord.update_capture_volume(vol_a)
        assert _wait_for_signal(coord.status_changed), "recovery save after lone failure timed out"
        reloaded_a = coord.capture_volume_repository.load()
        assert np.allclose(reloaded_a.camera_array.cameras[0].rotation, vol_a.camera_array.cameras[0].rotation)
    finally:
        coord.cleanup()


def test_cleanup_waits_for_active_save_flushes_pending_and_ignores_late_signals(tmp_path: Path, qapp, monkeypatch):
    """O6: cleanup() waits for an active save, flushes any pending update without overlap,
    and ignores queued signals delivered after teardown."""
    coord = WorkspaceCoordinator(tmp_path)
    coord._capture_volume_save_debounce_ms = 0
    base = _make_capture_volume({0: _make_calibrated_camera(0, tx=-0.5), 1: _make_calibrated_camera(1, tx=0.5)})
    coord.camera_repository.save(base.camera_array)
    coord.load_camera_array()

    vol_a = base.rotate("z", 12.0)
    vol_b = base.rotate("z", 24.0)

    entered_a = threading.Event()
    release_a = threading.Event()
    in_save = threading.Lock()
    overlapped = [False]
    save_count = [0]
    orig_save = coord.capture_volume_repository.save

    def non_overlapping_save(cv):
        if not in_save.acquire(blocking=False):
            overlapped[0] = True
            in_save.acquire()
        try:
            save_count[0] += 1
            if save_count[0] == 1:
                entered_a.set()
                release_a.wait(timeout=5.0)
            orig_save(cv)
        finally:
            in_save.release()

    monkeypatch.setattr(coord.capture_volume_repository, "save", non_overlapping_save)

    coord.update_capture_volume(vol_a)
    assert entered_a.wait(timeout=5.0)
    coord.update_capture_volume(vol_b)

    # Release save A shortly after cleanup() starts waiting on it.
    timer = threading.Timer(0.05, release_a.set)
    timer.start()
    try:
        coord.cleanup()
    finally:
        timer.join()

    qapp.processEvents()
    assert not overlapped[0]
    assert save_count[0] == 2
    assert coord.task_manager.active_task_count == 0
    reloaded = coord.capture_volume_repository.load()
    assert np.allclose(reloaded.camera_array.cameras[0].rotation, vol_b.camera_array.cameras[0].rotation)


def test_update_capture_volume_debounces_rapid_clicks_and_flushes_on_cleanup(tmp_path: Path, qapp, monkeypatch):
    """Rapid updates coalesce inside the debounce window into one save, and cleanup flushes an unfired debounce."""
    coord = WorkspaceCoordinator(tmp_path)
    coord._capture_volume_save_debounce_ms = 40
    try:
        base = _make_capture_volume({0: _make_calibrated_camera(0, tx=-0.5), 1: _make_calibrated_camera(1, tx=0.5)})
        coord.camera_repository.save(base.camera_array)
        coord.load_camera_array()

        saved_volumes: list[object] = []
        orig_save = coord.capture_volume_repository.save

        def tracking_save(cv):
            saved_volumes.append(cv)
            orig_save(cv)

        monkeypatch.setattr(coord.capture_volume_repository, "save", tracking_save)

        vol_1 = base.rotate("z", 10.0)
        vol_2 = base.rotate("z", 20.0)
        vol_3 = base.rotate("z", 30.0)
        coord.update_capture_volume(vol_1)
        coord.update_capture_volume(vol_2)
        coord.update_capture_volume(vol_3)

        # Debounce timer has not fired yet -> zero background saves started synchronously
        assert saved_volumes == []
        assert _wait_for_signal(coord.status_changed), "debounced save timed out"
        assert saved_volumes == [vol_3]

        # Now queue another update with a long debounce and close immediately: cleanup() must flush it
        coord._capture_volume_save_debounce_ms = 5_000
        vol_4 = base.rotate("z", 40.0)
        coord.update_capture_volume(vol_4)
        assert saved_volumes == [vol_3]
    finally:
        coord.cleanup()

    assert saved_volumes == [vol_3, vol_4]
    reloaded = coord.capture_volume_repository.load()
    assert np.allclose(reloaded.camera_array.cameras[0].rotation, vol_4.camera_array.cameras[0].rotation)


def test_capture_volume_repository_skips_unchanged_image_points_csv(tmp_path: Path, monkeypatch):
    """Rotating a saved/loaded CaptureVolume skips rewriting image_points.csv unless changed or modified on disk."""
    from caliscope.core.point_data import ImagePoints
    from caliscope.repositories.capture_volume_repository import CaptureVolumeRepository

    repo = CaptureVolumeRepository(tmp_path / "capture_volume")
    base = _make_capture_volume({0: _make_calibrated_camera(0, tx=-0.5), 1: _make_calibrated_camera(1, tx=0.5)})

    write_calls = 0
    orig_to_csv = ImagePoints.to_csv

    def counting_to_csv(self, path):
        nonlocal write_calls
        write_calls += 1
        return orig_to_csv(self, path)

    monkeypatch.setattr(ImagePoints, "to_csv", counting_to_csv)

    # First save writes image_points.csv
    repo.save(base)
    assert write_calls == 1

    # Rotating shares the same ImagePoints object -> skips rewriting image_points.csv
    rotated = base.rotate("z", 90.0)
    assert rotated.image_points is base.image_points
    repo.save(rotated)
    assert write_calls == 1

    # Fresh repository loading from disk also records the loaded ImagePoints and skips rewrite on rotate
    repo2 = CaptureVolumeRepository(tmp_path / "capture_volume")
    loaded = repo2.load()
    repo2.save(loaded.rotate("x", 90.0))
    assert write_calls == 1

    # New ImagePoints object (e.g. post-filter) forces rewrite
    filtered_like = CaptureVolume(
        camera_array=loaded.camera_array,
        image_points=ImagePoints(loaded.image_points.df),
        world_points=loaded.world_points,
        constraints=loaded.constraints,
    )
    repo2.save(filtered_like)
    assert write_calls == 2

    # Deleting image_points.csv externally forces rewrite even for the same object
    repo2.image_points_path.unlink()
    repo2.save(filtered_like)
    assert write_calls == 3


def test_presenter_and_signal_contracts_for_detection_rotation(tmp_path: Path, qapp, monkeypatch):
    """O3/O4/§4.4: Signal split avoids ReconstructionPresenter rebuilds, ExtrinsicCalibrationPresenter
    reads latest camera_array via provider, persist_intrinsic_calibration preserves rotation_count,
    and persist_camera_rotation rolls back on save failure."""
    from caliscope.core.calibrate_intrinsics import IntrinsicCalibrationOutput, IntrinsicCalibrationReport

    coord = WorkspaceCoordinator(tmp_path)
    coord._capture_volume_save_debounce_ms = 0
    try:
        base = _make_capture_volume({0: _make_calibrated_camera(0, tx=-0.5), 1: _make_calibrated_camera(1, tx=0.5)})
        coord.camera_repository.save(base.camera_array)
        coord.capture_volume_repository.save(base)
        _load_coordinator_workspace(coord)

        recon_presenter = coord.create_reconstruction_presenter()
        coord.camera_rotation_changed.connect(recon_presenter.update_camera_rotation)
        coord.calibration_changed.connect(lambda: recon_presenter.refresh_camera_array(coord.camera_array))
        recon_changed_spy = QSignalSpy(recon_presenter.camera_array_changed)

        ext_presenter = coord.create_extrinsic_calibration_presenter()

        # O3: Rotating updates ReconstructionPresenter without emitting camera_array_changed.
        coord.persist_camera_rotation(0, 1)
        assert recon_presenter._camera_array.cameras[0].rotation_count == 1
        assert recon_changed_spy.count() == 0

        # O4: After update_capture_volume replaces coord.camera_array, ExtrinsicCalibrationPresenter sees it.
        rotated = base.rotate("z", 15.0)
        coord.update_capture_volume(rotated)
        assert _wait_for_signal(coord.status_changed)
        assert ext_presenter._current_camera_array() is coord.camera_array
        assert ext_presenter._current_camera_array().cameras[0].rotation_count == 1
        assert recon_presenter._camera_array.cameras[0].rotation_count == 1

        # §4.4: Stale intrinsic output with rotation_count=0 must not clobber workspace rotation_count=1.
        stale_cam = _make_calibrated_camera(0, rotation_count=0, tx=-0.5)
        report = IntrinsicCalibrationReport(
            rmse=0.3,
            frames_used=10,
            coverage_fraction=0.5,
            edge_coverage_fraction=0.3,
            corner_coverage_fraction=0.3,
            orientation_sufficient=True,
            orientation_count=4,
            selected_frames=(0,),
        )
        coord.persist_intrinsic_calibration(IntrinsicCalibrationOutput(camera=stale_cam, report=report))
        assert coord.camera_array.cameras[0].rotation_count == 1
        assert coord.camera_repository.load().cameras[0].rotation_count == 1

        # §4.4: Failed save in persist_camera_rotation rolls back in-memory rotation_count so retry works.
        orig_save = coord.camera_repository.save
        monkeypatch.setattr(
            coord.camera_repository,
            "save",
            lambda _arr: (_ for _ in ()).throw(ValueError("disk error")),
        )
        with pytest.raises(ValueError, match="disk error"):
            coord.persist_camera_rotation(0, 3)
        assert coord.camera_array.cameras[0].rotation_count == 1

        monkeypatch.setattr(coord.camera_repository, "save", orig_save)
        coord.persist_camera_rotation(0, 3)
        assert coord.camera_array.cameras[0].rotation_count == 3
        assert coord.camera_repository.load().cameras[0].rotation_count == 3

        recon_presenter.cleanup()
        ext_presenter.cleanup()
    finally:
        coord.cleanup()


def test_empty_camera_array_reports_extrinsics_incomplete_even_with_snapshot_file(
    coordinator: WorkspaceCoordinator,
):
    """An empty CameraArray must not vacuously satisfy extrinsic calibration status."""
    try:
        coordinator.camera_array = CameraArray({})
        snapshot_path = coordinator.capture_volume_repository.camera_array_path
        snapshot_path.parent.mkdir(parents=True, exist_ok=True)
        snapshot_path.write_text("")

        assert coordinator.all_extrinsics_estimated() is False
        assert coordinator.get_workflow_status().extrinsic_calibration_complete is False
    finally:
        coordinator.cleanup()
