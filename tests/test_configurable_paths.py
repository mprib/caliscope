"""Tests for configurable input paths, symlink hardening, and off-thread polling."""

from __future__ import annotations

import os
import shutil
from pathlib import Path

import numpy as np
import pytest
from PySide6.QtTest import QSignalSpy

from caliscope.cameras.camera_array import CameraArray, CameraData
from caliscope.core.workspace_paths import (
    InputPaths,
    InputSource,
    parse_input_paths,
    serialize_input_paths,
    validate_session_name,
)
from caliscope.recording.synchronized_timestamps import SynchronizedTimestamps
from caliscope.repositories.project_settings_repository import ProjectSettingsRepository
from caliscope.workspace_coordinator import WorkspaceCoordinator
from caliscope.workspace_guide import WorkspaceGuide

SESSION_EXTRINSIC = Path("tests/sessions/4_cam_recording/calibration/extrinsic")


class TestInputPathsCodec:
    """Pure TOML parsing, serialization, and validation (zero filesystem I/O)."""

    def test_round_trips_folder_and_explicit_files_preserving_symlink_spelling(self, tmp_path: Path):
        ws = tmp_path / "ws"
        ws.mkdir()
        external = tmp_path / "external_data"
        inputs = InputPaths(
            intrinsic=InputSource(folder=external / "intrinsics"),
            extrinsic=InputSource(
                files={0: external / "GX010042.MP4", 2: ws / "local_cam2.mov"},
                timestamps=external / "sync.csv",
            ),
            recordings={
                "walk_01": InputSource(folder=external / "walk_01"),
            },
        )
        serialized = serialize_input_paths(inputs, ws)
        assert serialized is not None
        # Workspace-internal path is stored relative POSIX; external path stays absolute
        assert serialized["extrinsic"]["files"]["2"] == "local_cam2.mov"
        assert Path(serialized["extrinsic"]["files"]["0"]).is_absolute()

        parsed = parse_input_paths(serialized, ws)
        assert parsed == inputs

    def test_rejects_invalid_entries_into_workspace_issues_without_raising(self, tmp_path: Path):
        ws = tmp_path / "ws"
        raw = {
            "intrinsic": {"folder": str(tmp_path / "a"), "files": {"0": str(tmp_path / "b.mp4")}},
            "extrinsic": {"files": {"01": str(tmp_path / "c.mp4"), "0": str(ws / "outputs" / "x.mp4")}},
            "recordings": {
                "CON": {"folder": str(tmp_path / "r")},
                "bad/name": {"folder": str(tmp_path / "r2")},
                "Walk": {"folder": str(tmp_path / "r3")},
                "walk": {"folder": str(tmp_path / "r4")},
            },
        }
        parsed = parse_input_paths(raw, ws)
        assert parsed.intrinsic is not None and not parsed.intrinsic.is_valid
        assert parsed.extrinsic is not None and not parsed.extrinsic.is_valid
        assert not parsed.recordings["CON"].is_valid
        assert not parsed.recordings["bad/name"].is_valid
        assert not parsed.recordings["Walk"].is_valid
        assert not parsed.recordings["walk"].is_valid

    @pytest.mark.parametrize(
        "bad_name", ["", ".", "..", "a/b", "a\\b", "CON", "nul.txt", "COM1", "LPT9", "end ", "end."]
    )
    def test_validate_session_name_rejects_invalid_names(self, bad_name: str):
        assert validate_session_name(bad_name) is not None

    def test_reload_before_write_preserves_hand_edited_inputs(self, tmp_path: Path):
        settings_path = tmp_path / "project_settings.toml"
        repo = ProjectSettingsRepository(settings_path)
        repo.set_refine_intrinsics(False)

        hand_edited_folder = (tmp_path.parent / "hand_edited_ext").absolute()
        # Simulate user hand-editing [inputs.extrinsic] on disk while app is running
        with open(settings_path, "a", encoding="utf-8") as f:
            f.write(f'\n[inputs.extrinsic]\nfolder = "{hand_edited_folder.as_posix()}"\n')

        # Unrelated setter must not clobber the hand-edited [inputs] section
        repo.set_refine_intrinsics(True)
        reloaded = ProjectSettingsRepository(settings_path)
        assert reloaded.get_refine_intrinsics() is True
        inputs = reloaded.get_input_paths(tmp_path)
        assert inputs.extrinsic is not None
        assert inputs.extrinsic.folder == hand_edited_folder

    def test_reset_to_default_strips_empty_inputs_table(self, tmp_path: Path):
        settings_path = tmp_path / "project_settings.toml"
        repo = ProjectSettingsRepository(settings_path)
        repo.set_input_paths(InputPaths(extrinsic=InputSource(folder=tmp_path / "ext")), tmp_path)
        assert repo.get_input_paths(tmp_path).has_overrides

        repo.set_input_paths(InputPaths(), tmp_path)
        reloaded = ProjectSettingsRepository(settings_path)
        assert not reloaded.get_input_paths(tmp_path).has_overrides


class TestInputModeMatrix:
    """Parametrized default, external folder, and explicit files modes against read-only inputs."""

    @pytest.mark.parametrize("mode", ["default", "external_folder", "explicit_files"])
    def test_video_resolution_and_readonly_inputs(self, tmp_path: Path, mode: str, qapp):
        ws = tmp_path / "workspace"
        ws.mkdir()
        ext_root = tmp_path / "external_readonly"
        ext_root.mkdir()

        if mode == "default":
            target_dir = ws / "calibration" / "extrinsic"
            target_dir.mkdir(parents=True)
            shutil.copy(SESSION_EXTRINSIC / "cam_0.mp4", target_dir / "cam_0.mp4")
            shutil.copy(SESSION_EXTRINSIC / "cam_1.mp4", target_dir / "cam_1.mp4")
            inputs = InputPaths()
            readonly_dirs = [target_dir]
        elif mode == "external_folder":
            target_dir = ext_root / "ext_folder"
            target_dir.mkdir()
            shutil.copy(SESSION_EXTRINSIC / "cam_0.mp4", target_dir / "cam_0.mp4")
            shutil.copy(SESSION_EXTRINSIC / "cam_1.mp4", target_dir / "cam_1.mp4")
            inputs = InputPaths(extrinsic=InputSource(folder=target_dir))
            readonly_dirs = [target_dir]
        else:
            dir_a = ext_root / "rig_left"
            dir_b = ext_root / "rig_right"
            dir_a.mkdir()
            dir_b.mkdir()
            file_0 = dir_a / "GX010042.MP4"
            file_2 = dir_b / "gopro_right.mov"
            shutil.copy(SESSION_EXTRINSIC / "cam_0.mp4", file_0)
            shutil.copy(SESSION_EXTRINSIC / "cam_1.mp4", file_2)
            inputs = InputPaths(extrinsic=InputSource(files={0: file_0, 2: file_2}))
            readonly_dirs = [dir_a, dir_b]

        repo = ProjectSettingsRepository(ws / "project_settings.toml")
        repo.set_input_paths(inputs, ws)

        before_trees = {d: sorted(p.relative_to(d).as_posix() for p in d.rglob("*")) for d in readonly_dirs}
        try:
            for d in readonly_dirs:
                os.chmod(d, 0o555)

            coordinator = WorkspaceCoordinator(ws)
            try:
                expected_ids = [0, 2] if mode == "explicit_files" else [0, 1]
                assert coordinator.workspace_guide.expected_extrinsic_cam_ids() == expected_ids
                assert coordinator.workspace_guide.all_extrinsic_mp4s_available() is True

                vs = coordinator.workspace_guide.extrinsic_video_set()
                assert sorted(vs.videos.keys()) == expected_ids
                synced = SynchronizedTimestamps.from_video_set(vs, expected_ids)
                assert len(synced.sync_indices) > 0

                if mode == "explicit_files":
                    assert coordinator.workspace_guide.extrinsic_folder() is None
                else:
                    assert coordinator.workspace_guide.extrinsic_folder() == readonly_dirs[0]
            finally:
                coordinator.cleanup()

            after_trees = {d: sorted(p.relative_to(d).as_posix() for p in d.rglob("*")) for d in readonly_dirs}
            assert after_trees == before_trees
        finally:
            for d in readonly_dirs:
                os.chmod(d, 0o755)

    def test_missing_explicit_extrinsic_file_is_not_available_and_never_falls_back(self, tmp_path: Path):
        ws = tmp_path / "ws"
        default_ext = ws / "calibration" / "extrinsic"
        default_ext.mkdir(parents=True)
        (default_ext / "cam_0.mp4").touch()

        inputs = InputPaths(extrinsic=InputSource(files={0: tmp_path / "missing_0.mp4"}))
        guide = WorkspaceGuide(ws, inputs)
        assert guide.expected_extrinsic_cam_ids() == [0]
        assert guide.available_extrinsic_cam_ids() == []
        assert guide.all_extrinsic_mp4s_available() is False
        assessment = guide.assess_extrinsic_videos([0])
        assert assessment.missing_camera_ids == (0,)


class TestSymlinkHardeningAndPolling:
    """Dangling links, symlink loops, broken->healed->retargeted transitions, and collisions."""

    def test_dangling_root_symlink_does_not_crash_coordinator_init(self, tmp_path: Path, qapp):
        ws = tmp_path / "ws"
        (ws / "calibration").mkdir(parents=True)
        dangling = ws / "calibration" / "extrinsic"
        try:
            dangling.symlink_to(tmp_path / "does_not_exist", target_is_directory=True)
        except OSError as exc:
            pytest.skip(f"symlinks unavailable: {exc}")

        coordinator = WorkspaceCoordinator(ws)
        try:
            status = coordinator.get_workflow_status()
            assert any(issue.code == "broken_symlink" for issue in status.extrinsic_video_issues)
        finally:
            coordinator.cleanup()

    def test_dangling_timestamps_and_video_symlinks_reported_and_polled(self, tmp_path: Path, qapp):
        ws = tmp_path / "ws"
        coordinator = WorkspaceCoordinator(ws)
        try:
            session = coordinator.workspace_guide.recording_dir / "walk"
            session.mkdir()
            target_a = tmp_path / "a.mp4"
            target_b = tmp_path / "b.mp4"
            target_a.write_bytes(b"aaa")
            target_b.write_bytes(b"bbbbbb")
            video_link = session / "cam_0.mp4"
            ts_link = session / "timestamps.csv"
            try:
                video_link.symlink_to(tmp_path / "missing_video.mp4")
                ts_link.symlink_to(tmp_path / "missing_ts.csv")
            except OSError as exc:
                pytest.skip(f"symlinks unavailable: {exc}")

            # Dangling video and timestamps symlinks emit broken_symlink issues
            assessment = coordinator.workspace_guide.assess_recording("walk", [0])
            assert assessment is not None
            codes = {issue.code for issue in assessment.issues}
            assert "broken_symlink" in codes
            assert not assessment.is_ready

            # Establish baseline, then heal video_link -> target_a, then retarget -> target_b
            coordinator.poll_workspace_now()
            spy = QSignalSpy(coordinator.recording_session_changed)

            video_link.unlink()
            video_link.symlink_to(target_a)
            coordinator.poll_workspace_now()
            assert spy.count() == 1
            assert spy.at(0)[0] == "walk"

            video_link.unlink()
            video_link.symlink_to(target_b)
            coordinator.poll_workspace_now()
            assert spy.count() == 2

            # Break it again
            target_b.unlink()
            coordinator.poll_workspace_now()
            assert spy.count() == 3
        finally:
            coordinator.cleanup()

    def test_symlink_loop_reports_issue_without_raising(self, tmp_path: Path):
        ws = tmp_path / "ws"
        ext = ws / "calibration" / "extrinsic"
        ext.mkdir(parents=True)
        loop_a = ext / "cam_0.mp4"
        loop_b = tmp_path / "loop_b.mp4"
        try:
            loop_a.symlink_to(loop_b)
            loop_b.symlink_to(loop_a)
        except OSError as exc:
            pytest.skip(f"symlinks unavailable: {exc}")

        guide = WorkspaceGuide(ws)
        assessment = guide.assess_extrinsic_videos([0])
        assert any(issue.code == "symlink_loop" for issue in assessment.issues)
        assert not assessment.is_ready

    def test_probe_path_recognizes_windows_symlink_loop_winerror(self, tmp_path: Path, monkeypatch):
        import errno as errno_mod
        from caliscope.workspace_guide import probe_path

        win_loop_err = OSError(errno_mod.EINVAL, "The name of the file cannot be resolved by the system")
        setattr(win_loop_err, "winerror", 1921)

        def fake_stat(self: Path, *, follow_symlinks: bool = True):
            raise win_loop_err

        monkeypatch.setattr(Path, "stat", fake_stat)
        assert probe_path(tmp_path / "loop.mp4") == "symlink_loop"

    def test_recording_name_collision_blocks_both_exact_and_case_differing(self, tmp_path: Path):
        ws = tmp_path / "ws"
        local_exact = ws / "recordings" / "trial_1"
        local_exact.mkdir(parents=True)
        (local_exact / "cam_0.mp4").touch()

        ext_dir = tmp_path / "ext_trial"
        ext_dir.mkdir()
        (ext_dir / "cam_0.mp4").touch()

        guide = WorkspaceGuide(ws, InputPaths(recordings={"trial_1": InputSource(folder=ext_dir)}))
        assessment = guide.assess_recording("trial_1", [0])
        assert assessment is not None
        assert any(issue.code == "recording_name_collision" for issue in assessment.issues)
        assert not assessment.is_ready

    def test_unmounted_external_extrinsic_preserves_calibrated_camera_array(self, tmp_path: Path, qapp, qtbot):
        ws = tmp_path / "ws"
        ws.mkdir()
        repo = ProjectSettingsRepository(ws / "project_settings.toml")
        repo.set_input_paths(InputPaths(extrinsic=InputSource(folder=tmp_path / "unmounted_nas")), ws)

        coordinator = WorkspaceCoordinator(ws)
        try:
            cam = CameraData(
                cam_id=0,
                size=(640, 480),
                matrix=np.eye(3),
                distortions=np.zeros(5),
                rotation=np.eye(3),
                translation=np.zeros(3),
            )
            coordinator.camera_repository.save(CameraArray({0: cam}))
            coordinator.capture_volume_repository.camera_array_path.parent.mkdir(parents=True, exist_ok=True)
            coordinator.camera_repository.load().to_toml(coordinator.capture_volume_repository.camera_array_path)

            handle = coordinator.load_workspace()
            coordinator.start_load(handle)
            qtbot.waitUntil(lambda: 0 in coordinator.camera_array.cameras, timeout=5000)

            assert coordinator.all_extrinsics_estimated() is True
            assert coordinator.reconstruction_tab_enabled is True
        finally:
            coordinator.cleanup()

    def test_resolution_mismatch_is_nonfatal_workspace_issue(self, tmp_path: Path, qapp, monkeypatch):
        ws = tmp_path / "ws"
        coordinator = WorkspaceCoordinator(ws)
        try:
            (coordinator.workspace_guide.intrinsic_dir / "cam_0.mp4").touch()
            (coordinator.workspace_guide.extrinsic_dir / "cam_0.mp4").touch()

            def fake_props(path: Path):
                if "intrinsic" in str(path):
                    return {"size": (640, 480), "fps": 30.0, "frame_count": 10}
                return {"size": (1280, 720), "fps": 30.0, "frame_count": 10}

            monkeypatch.setattr("caliscope.workspace_coordinator.read_video_properties", fake_props)

            # Must not raise CalibrationError
            coordinator.load_camera_array()
            status = coordinator.get_workflow_status()
            assert any(issue.code == "resolution_mismatch" for issue in status.extrinsic_video_issues)
        finally:
            coordinator.cleanup()


class TestCameraFilenamesConvention:
    def test_camera_filenames_round_trip_and_resolution(self, tmp_path: Path):
        ws = tmp_path / "ws"
        ws.mkdir()
        ext_int = tmp_path / "rig" / "intrinsic"
        ext_ext = tmp_path / "rig" / "extrinsic"
        ext_rec = tmp_path / "rig" / "walk_01"
        for d in (ext_int, ext_ext, ext_rec):
            d.mkdir(parents=True)

        for fname in ("front.mp4", "right_top.mp4"):
            (ext_int / fname).touch()
            (ext_ext / fname).touch()
        (ext_rec / "front.mp4").touch()  # right_top.mp4 intentionally missing in recording

        inputs = InputPaths(
            camera_filenames={0: "front.mp4", 1: "right_top.mp4"},
            intrinsic=InputSource(folder=ext_int),
            extrinsic=InputSource(folder=ext_ext),
            recordings={"walk_01": InputSource(folder=ext_rec)},
        )
        repo = ProjectSettingsRepository(ws / "project_settings.toml")
        repo.set_input_paths(inputs, ws)
        loaded = repo.get_input_paths(ws)

        assert loaded.has_overrides
        assert dict(loaded.camera_filenames) == {0: "front.mp4", 1: "right_top.mp4"}

        guide = WorkspaceGuide(ws, inputs=loaded)
        assert guide.expected_extrinsic_cam_ids() == [0, 1]
        assert guide.all_extrinsic_mp4s_available()
        assert guide.all_instrinsic_mp4s_available()

        ext_vs = guide.extrinsic_video_set()
        assert ext_vs.videos[0] == ext_ext / "front.mp4"
        assert ext_vs.videos[1] == ext_ext / "right_top.mp4"

        rec_assessment = guide.assess_recordings([0, 1])["walk_01"]
        assert rec_assessment.camera_ids == (0,)
        assert rec_assessment.missing_camera_ids == (1,)
        assert any("right_top.mp4" in issue.message for issue in rec_assessment.issues)

    def test_invalid_camera_filenames_become_nonfatal_issues(self, tmp_path: Path):
        raw = {
            "camera_filenames": {
                "0": "sub/front.mp4",
                "1": "right_top.mp4",
                "2": "RIGHT_TOP.MP4",
                "bad": "left.mp4",
            }
        }
        parsed = parse_input_paths(raw, tmp_path)
        assert len(parsed.camera_filenames_issues) == 3
        assert dict(parsed.camera_filenames) == {1: "right_top.mp4"}

    def test_custom_timestamps_on_local_recording_is_not_a_collision(self, tmp_path: Path):
        ws = tmp_path / "ws"
        local_rec = ws / "recordings" / "recording_001"
        local_rec.mkdir(parents=True)
        (local_rec / "cam_0.mp4").touch()
        custom_ts = local_rec / "frame_timestamps.csv"
        custom_ts.write_text("cam_id,frame_time\n0,0.0\n")

        guide = WorkspaceGuide(
            ws,
            InputPaths(recordings={"recording_001": InputSource(folder=local_rec, timestamps=custom_ts)}),
        )
        assessment = guide.assess_recording("recording_001", [0])
        assert assessment is not None
        assert not any(issue.code == "recording_name_collision" for issue in assessment.issues)
        assert assessment.is_ready
        assert guide.recording_video_set("recording_001").timestamps == custom_ts

    def test_extra_intrinsic_camera_never_mints_ghost_camera_and_stale_stub_pruned(
        self, tmp_path: Path, qapp, monkeypatch
    ):
        ws = tmp_path / "ws"
        ext_int = tmp_path / "five_cam_intrinsic"
        ext_int.mkdir(parents=True)
        for c in range(5):
            (ext_int / f"cam_{c}.mp4").touch()

        ws_ext = ws / "calibration" / "extrinsic"
        ws_ext.mkdir(parents=True)
        for c in range(4):
            (ws_ext / f"cam_{c}.mp4").touch()

        ProjectSettingsRepository(ws / "project_settings.toml").set_input_paths(
            InputPaths(intrinsic=InputSource(folder=ext_int)),
            ws,
        )

        # Seed camera_array.toml with 4 calibrated cameras plus a stale uncalibrated cam_4 stub
        seeded = CameraArray(
            {
                **{
                    c: CameraData(cam_id=c, size=(640, 480), matrix=np.eye(3), distortions=np.zeros(5))
                    for c in range(4)
                },
                4: CameraData(cam_id=4, size=(640, 480)),  # stale uncalibrated stub
            }
        )

        monkeypatch.setattr(
            "caliscope.workspace_coordinator.read_video_properties",
            lambda _path: {"size": (640, 480), "fps": 30.0, "frame_count": 10},
        )

        coordinator = WorkspaceCoordinator(ws)
        try:
            coordinator.camera_repository.save(seeded)
            coordinator.load_camera_array()

            assert sorted(coordinator.camera_array.cameras.keys()) == [0, 1, 2, 3]
            status = coordinator.get_workflow_status()
            assert status.extrinsic_videos_available is True
            assert not any("cam_4" in issue.message for issue in status.extrinsic_video_issues)
        finally:
            coordinator.cleanup()
