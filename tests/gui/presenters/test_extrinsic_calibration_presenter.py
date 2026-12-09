"""Tests for ExtrinsicCalibrationPresenter's origin-option labeling.

The "board" label used to fall out of `not constraints` being true only for
charuco (which passed constraints=None). Now that charuco calibration also
produces constraints (ConstraintSet.from_charuco), that condition is dead;
labeling is driven by the target type the coordinator hands the presenter.
"""

from pathlib import Path
from unittest.mock import MagicMock

import pandas as pd

from caliscope.cameras.camera_array import CameraArray
from caliscope.core.workflow_status import StepStatus
from caliscope.gui.presenters.extrinsic_calibration_presenter import (
    CalibrationStepData,
    ExtrinsicCalibrationState,
    ExtrinsicCalibrationPresenter,
)


def _make_presenter(extrinsic_target_type=None, image_points_path=None) -> ExtrinsicCalibrationPresenter:
    return ExtrinsicCalibrationPresenter(
        task_manager=MagicMock(),
        camera_array=CameraArray({}),
        image_points_path=image_points_path or Path("does_not_exist.csv"),
        extrinsic_target_type=extrinsic_target_type,
    )


def _write_minimal_image_points(path: Path) -> None:
    """Write a schema-valid image_points.csv with two cameras sharing one point."""
    pd.DataFrame(
        {
            "sync_index": [0, 0],
            "cam_id": [0, 1],
            "object_id": [0, 0],
            "keypoint_id": [0, 0],
            "img_loc_x": [1.0, 2.0],
            "img_loc_y": [3.0, 4.0],
            "obj_loc_x": [0.0, 0.0],
            "obj_loc_y": [0.0, 0.0],
            "obj_loc_z": [0.0, 0.0],
        }
    ).to_csv(path, index=False)


def test_is_board_origin_true_for_charuco_target(qapp):
    """Charuco always labels its single non-static object 'board', regardless
    of object/static counts, once the target type is known."""
    presenter = _make_presenter(extrinsic_target_type="charuco")
    assert presenter._is_board_origin(object_ids=[0], static_ids=frozenset()) is True
    # Still "board" even if a static id were somehow present (charuco never
    # produces one, but the label should track the known target type).
    assert presenter._is_board_origin(object_ids=[0], static_ids=frozenset({0})) is True


def test_is_board_origin_false_for_aruco_target(qapp):
    """A single-marker ArUco target is known precisely and labeled 'marker N',
    not 'board', now that the target type is available."""
    presenter = _make_presenter(extrinsic_target_type="aruco")
    assert presenter._is_board_origin(object_ids=[0], static_ids=frozenset()) is False


def test_is_board_origin_falls_back_to_heuristic_when_target_type_unknown(qapp):
    """Without a known target type (e.g. a presenter built directly in a
    test), fall back to the old heuristic: exactly one object, no statics."""
    presenter = _make_presenter(extrinsic_target_type=None)
    assert presenter._is_board_origin(object_ids=[0], static_ids=frozenset()) is True
    assert presenter._is_board_origin(object_ids=[0, 1], static_ids=frozenset()) is False
    assert presenter._is_board_origin(object_ids=[0], static_ids=frozenset({0})) is False


def test_refresh_from_workspace_picks_up_late_extraction(qapp, tmp_path):
    """Extraction output written after construction flips the extract step to
    COMPLETE and enables calibration once refresh_from_workspace runs."""
    image_points_path = tmp_path / "image_points.csv"
    presenter = _make_presenter(image_points_path=image_points_path)

    # Nothing on disk yet: extract step is not started, calibration is gated.
    assert presenter.has_extraction_data is False
    steps: list[CalibrationStepData] = []
    presenter.workflow_updated.connect(steps.append)
    presenter.emit_initial_state()
    assert steps[-1].extract[0] == StepStatus.NOT_STARTED

    # Extraction runs on the Multi-Camera tab and writes the CSV.
    _write_minimal_image_points(image_points_path)
    presenter.refresh_from_workspace()

    assert presenter.has_extraction_data is True
    assert steps[-1].extract[0] == StepStatus.COMPLETE


def test_refresh_from_workspace_noop_when_already_loaded(qapp, tmp_path):
    """A second refresh after data is loaded does not re-read or re-emit."""
    image_points_path = tmp_path / "image_points.csv"
    _write_minimal_image_points(image_points_path)
    presenter = _make_presenter(image_points_path=image_points_path)
    assert presenter.has_extraction_data is True

    steps: list[CalibrationStepData] = []
    presenter.workflow_updated.connect(steps.append)
    presenter.refresh_from_workspace()
    assert steps == []


def test_calibration_failure_reaches_view_and_allows_retry(qapp, fake_task_manager):
    """A failed calibration task reports its message and leaves the presenter ready to retry."""
    presenter = ExtrinsicCalibrationPresenter(
        task_manager=fake_task_manager,
        camera_array=CameraArray({}),
        image_points_path=Path("does_not_exist.csv"),
    )
    errors: list[str] = []
    presenter.calibration_failed.connect(errors.append)

    presenter.run_calibration()
    (handle,) = fake_task_manager.handles("Extrinsic calibration")
    assert presenter.state == ExtrinsicCalibrationState.CALIBRATING

    fake_task_manager.fail(handle, "ValueError", "not enough overlap")
    qapp.processEvents()

    assert errors == ["ValueError: not enough overlap"]
    assert presenter.state == ExtrinsicCalibrationState.NEEDS_CALIBRATION


def _make_synthetic_capture_volume():
    from caliscope.core.capture_volume import CaptureVolume
    from caliscope.synthetic import IDEAL, CalibrationObject, CameraSynthesizer, SyntheticScene, Trajectory

    scene = SyntheticScene.single(
        camera_array=CameraSynthesizer().add_ring(n=3, radius=2.0, height=0.5, lens=IDEAL).build(),
        calibration_object=CalibrationObject.planar_grid(rows=3, cols=4, spacing=0.05),
        trajectory=Trajectory.orbital(n_frames=5, radius=0.2, arc_extent_deg=90.0, tumble_rate=1.0),
        pixel_noise_sigma=0.2,
    )
    return CaptureVolume(
        camera_array=scene.camera_array,
        image_points=scene.image_points_noisy,
        world_points=scene.world_points,
    )


def test_rotate_and_align_skip_quality_refresh_and_use_atomic_set_origin(qapp, tmp_path, monkeypatch):
    """Rigid transforms skip quality/scale recompute, emit view_model & capture_volume, and write origin once."""
    from caliscope import persistence
    from caliscope.core.scale_cues import CameraDistance
    from caliscope.repositories.project_settings_repository import ProjectSettingsRepository

    cv = _make_synthetic_capture_volume()
    settings_repo = ProjectSettingsRepository(tmp_path / "project_settings.toml")
    presenter = ExtrinsicCalibrationPresenter(
        task_manager=MagicMock(),
        camera_array=cv.camera_array,
        image_points_path=tmp_path / "image_points.csv",
        existing_capture_volume=cv,
        project_settings=settings_repo,
    )

    events: list[str] = []
    presenter.quality_updated.connect(lambda _: events.append("quality"))
    presenter.volumetric_accuracy_updated.connect(lambda _: events.append("scale"))
    presenter.view_model_updated.connect(lambda _: events.append("view_model"))
    presenter.origin_options_changed.connect(lambda _: events.append("origin_options"))
    presenter.workflow_updated.connect(lambda _: events.append("workflow"))
    presenter.capture_volume_changed.connect(lambda _: events.append("cv"))

    # Initial emit populates origin_options AFTER view_model_updated
    presenter.emit_initial_state()
    assert events.index("view_model") < events.index("origin_options")
    assert set(presenter.current_cameras().keys()) == set(cv.camera_array.cameras.keys())

    # Rotate: skips quality, scale, workflow, and origin_options
    events.clear()
    presenter.rotate("z", 90.0)
    assert events == ["view_model", "cv"]

    # Align to origin: skips quality & scale, updates workflow, writes project_settings.toml once
    save_calls = 0
    real_save = persistence.save_project_settings

    def counting_save(settings, path):
        nonlocal save_calls
        save_calls += 1
        return real_save(settings, path)

    monkeypatch.setattr(persistence, "save_project_settings", counting_save)

    events.clear()
    first_sync = int(cv.unique_sync_indices[0])
    assert presenter.is_object_visible_at(0, first_sync) is True
    assert presenter.is_object_visible_at(0, 999999) is False
    presenter.align_to_origin(0, first_sync)
    assert events == ["view_model", "workflow", "cv"]
    assert save_calls == 1
    assert settings_repo.get_origin_object_id() == 0
    assert settings_repo.get_origin_sync_index() == first_sync

    # Non-rigid transform (scaled) changes volumetric_scale_report identity -> refreshes quality & scale
    events.clear()
    cam_ids = sorted(cv.camera_array.posed_cameras.keys())
    scaled = presenter.capture_volume.scaled(CameraDistance(cam_a=cam_ids[0], cam_b=cam_ids[1], meters=5.0))  # type: ignore[union-attr]
    presenter._apply_frame_transform_result(scaled, origin_changed=False)
    assert "quality" in events
    assert "scale" in events
    assert "workflow" in events
    assert "view_model" in events
    assert "cv" in events


def test_run_calibration_clears_origin_in_one_write_and_emits_empty_origin_options(
    qapp, tmp_path, fake_task_manager, monkeypatch
):
    """Starting recalibration clears persisted origin with a single TOML write and emits empty origin options."""
    from caliscope import persistence
    from caliscope.repositories.project_settings_repository import ProjectSettingsRepository

    cv = _make_synthetic_capture_volume()
    settings_repo = ProjectSettingsRepository(tmp_path / "project_settings.toml")
    settings_repo.set_origin(0, 1)

    save_calls = 0
    real_save = persistence.save_project_settings

    def counting_save(settings, path):
        nonlocal save_calls
        save_calls += 1
        return real_save(settings, path)

    monkeypatch.setattr(persistence, "save_project_settings", counting_save)

    presenter = ExtrinsicCalibrationPresenter(
        task_manager=fake_task_manager,
        camera_array=cv.camera_array,
        image_points_path=tmp_path / "image_points.csv",
        existing_capture_volume=cv,
        project_settings=settings_repo,
    )
    origin_emissions: list[list] = []
    presenter.origin_options_changed.connect(origin_emissions.append)

    presenter.run_calibration()
    assert save_calls == 1
    assert settings_repo.get_origin_object_id() is None
    assert settings_repo.get_origin_sync_index() is None
    assert origin_emissions == [[]]
    assert presenter.current_cameras() == {}


def test_intrinsic_refinement_skipped_surfaces_warning_and_locked_source(qapp, tmp_path):
    """When the depth-ratio check skips refinement, the summary warns and cameras show 'locked'."""
    from caliscope.core.calibrate_extrinsics import CalibrationRun, IntrinsicEstimate
    from caliscope.gui.presenters.extrinsic_calibration_presenter import CalibrationQualityData

    cv = _make_synthetic_capture_volume()
    presenter = ExtrinsicCalibrationPresenter(
        task_manager=MagicMock(),
        camera_array=cv.camera_array,
        image_points_path=tmp_path / "image_points.csv",
    )
    presenter.set_refine_intrinsics(True)

    estimates = tuple(
        IntrinsicEstimate(
            cam_id=cid,
            f_initial=float(cam.matrix[0, 0]),  # type: ignore[index]
            f_recovered=float(cam.matrix[0, 0]),  # type: ignore[index]
            k1_initial=0.0,
            k1_recovered=0.0,
            k2_initial=0.0,
            k2_recovered=0.0,
        )
        for cid, cam in sorted(cv.camera_array.posed_cameras.items())
    )

    emitted: list[CalibrationQualityData] = []
    presenter.quality_updated.connect(emitted.append)

    skipped_run = CalibrationRun(
        capture_volume=cv,
        synthesized_cam_ids=frozenset(),
        dropped_static_markers=(),
        intrinsic_estimates=estimates,
        intrinsic_refinement_skipped=True,
        depth_ratios=((0, 1.4), (1, 2.5), (2, float("nan"))),
    )
    presenter._on_calibration_completed(skipped_run)

    assert len(emitted) == 1
    data = emitted[-1]
    assert any(
        "Intrinsic refinement skipped" in w and "cam 0 (1.40x)" in w and "cam 2 (n/a)" in w for w in data.warnings
    )
    assert not any("cam 1" in w for w in data.warnings)
    assert all(row.source == "locked" for row in data.camera_rows)

    # Filter-and-reoptimize with refine_intrinsics=True clears the skipped banner and updates labels.
    presenter._pending_reoptimize_refined = True
    presenter._on_reoptimization_completed(cv)
    data_reopt = emitted[-1]
    assert not any("Intrinsic refinement skipped" in w for w in data_reopt.warnings)
    assert all(row.source == "refined" for row in data_reopt.camera_rows)

    applied_run = CalibrationRun(
        capture_volume=cv,
        synthesized_cam_ids=frozenset(),
        dropped_static_markers=(),
        intrinsic_estimates=estimates,
        intrinsic_refinement_skipped=False,
    )
    presenter._on_calibration_completed(applied_run)

    data_applied = emitted[-1]
    assert not any("Intrinsic refinement skipped" in w for w in data_applied.warnings)
    assert all(row.source == "refined" for row in data_applied.camera_rows)
