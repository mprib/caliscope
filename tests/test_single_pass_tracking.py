"""Tests for single-pass tracking, ImagePoints.filter_to_boxes, keyframe box sampling, and track-mean Re-ID."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import av
import numpy as np
import pandas as pd
import pytest

from caliscope.cameras.camera_array import CameraArray, CameraData
from caliscope.core.box_tracks import BoxTracks
from caliscope.core.object_tracking import (
    estimate_keypoints,
    extract_reidentification_embeddings,
    sample_keyframe_boxes,
    track_objects,
    track_objects_and_keypoints,
)
from caliscope.core.frame_timestamps import FrameTimestamps
from caliscope.core.point_data import ImagePoints
from caliscope.core.reidentification_embeddings import ReidentificationEmbeddings
from caliscope.core.track_association import associate_tracks
from caliscope.packets import PixelFormat
from tests.synthetic.tracked_scene import embeddings_by_true_object


def _box_row(
    *,
    sync_index: int = 0,
    cam_id: int = 0,
    frame_index: int = 0,
    track_id: int = 1,
    object_id: int = -1,
    x1: float = 10.0,
    y1: float = 20.0,
    x2: float = 50.0,
    y2: float = 80.0,
    width: int = 100,
    height: int = 100,
) -> dict[str, object]:
    return {
        "sync_index": sync_index,
        "cam_id": cam_id,
        "frame_index": frame_index,
        "frame_time": frame_index / 30.0,
        "track_id": track_id,
        "object_id": object_id,
        "box_x1": x1,
        "box_y1": y1,
        "box_x2": x2,
        "box_y2": y2,
        "detector_score": 0.9,
        "image_width": width,
        "image_height": height,
        "rotation_count": 0,
    }


def _point_row(
    *,
    sync_index: int = 0,
    cam_id: int = 0,
    frame_index: int | None = 0,
    track_id: int = 1,
    object_id: int = -1,
    keypoint_id: int = 0,
    x: float = 25.0,
    y: float = 40.0,
) -> dict[str, object]:
    return {
        "sync_index": sync_index,
        "cam_id": cam_id,
        "frame_index": frame_index,
        "frame_time": 0.0,
        "object_id": object_id,
        "keypoint_id": keypoint_id,
        "img_loc_x": x,
        "img_loc_y": y,
        "obj_loc_x": np.nan,
        "obj_loc_y": np.nan,
        "obj_loc_z": np.nan,
        "confidence": 0.9,
        "track_id": track_id,
    }


def test_box_tracks_rejects_duplicate_cam_sync_track() -> None:
    rows = [
        _box_row(sync_index=0, cam_id=0, frame_index=0, track_id=1, object_id=-1),
        _box_row(sync_index=0, cam_id=0, frame_index=1, track_id=1, object_id=-1),
    ]
    with pytest.raises(ValueError, match=r"duplicate \(cam_id, sync_index, track_id\)"):
        BoxTracks(pd.DataFrame(rows))


def test_image_points_filter_to_boxes_filters_and_relabels() -> None:
    boxes = BoxTracks(
        pd.DataFrame(
            [
                _box_row(sync_index=0, cam_id=0, frame_index=0, track_id=1, object_id=0),
                _box_row(sync_index=1, cam_id=0, frame_index=1, track_id=1, object_id=0),
            ]
        )
    )
    points = ImagePoints(
        pd.DataFrame(
            [
                _point_row(sync_index=0, cam_id=0, frame_index=0, track_id=1, object_id=-1, keypoint_id=0),
                _point_row(sync_index=1, cam_id=0, frame_index=None, track_id=1, object_id=-1, keypoint_id=0),
                _point_row(sync_index=2, cam_id=0, frame_index=2, track_id=2, object_id=-2, keypoint_id=0),
            ]
        )
    )

    selected = points.filter_to_boxes(boxes)
    assert len(selected.df) == 2
    assert set(selected.df["object_id"].tolist()) == {0}
    assert set(selected.df["sync_index"].tolist()) == {0, 1}


def test_image_points_filter_to_boxes_validation_and_empty_preservation() -> None:
    boxes = BoxTracks(pd.DataFrame([_box_row(sync_index=0, cam_id=0, frame_index=0, track_id=1, object_id=0)]))

    # Missing track_id raises ValueError.
    no_track = ImagePoints(pd.DataFrame([_point_row()]).drop(columns=["track_id"]))
    with pytest.raises(ValueError, match="track_id"):
        no_track.filter_to_boxes(boxes)

    # Mismatched non-null frame_index raises ValueError.
    bad_frame = ImagePoints(pd.DataFrame([_point_row(sync_index=0, cam_id=0, frame_index=99, track_id=1)]))
    with pytest.raises(ValueError, match="frame_index"):
        bad_frame.filter_to_boxes(boxes)

    # Empty boxes preserves optional columns.
    points = ImagePoints(pd.DataFrame([_point_row()]))
    empty_boxes = BoxTracks(boxes.df.iloc[0:0].copy())
    empty_out = points.filter_to_boxes(empty_boxes)
    assert empty_out.df.empty
    assert {"track_id", "confidence", "frame_index"}.issubset(empty_out.df.columns)


def test_sample_at_keyframes_multi_gop_floor_cap_late_track_and_slivers() -> None:
    rows = []
    # Track 1 on cam 0: 120 frames across 120 GOPs (every frame a keyframe) -> capped at 12.
    for f in range(120):
        rows.append(_box_row(sync_index=f, cam_id=0, frame_index=f, track_id=1, object_id=-1))
    # Track 2 on cam 0: late-starting track at frames 50..59, only 1 GOP at 0 -> floor supplements to 4.
    for f in range(50, 60):
        rows.append(_box_row(sync_index=f, cam_id=0, frame_index=f, track_id=2, object_id=-2))
    # Track 3 on cam 1: absent from keyframes_by_cam -> fallback floor of 4.
    for f in range(10):
        rows.append(_box_row(sync_index=f, cam_id=1, frame_index=f, track_id=1, object_id=-3))
    # Track 4 on cam 2: sliver boxes (< MIN_CROP_SIDE_PX after clamping) excluded.
    rows.append(
        _box_row(sync_index=0, cam_id=2, frame_index=0, track_id=1, object_id=-4, x1=99.2, y1=10.0, x2=100.5, y2=50.0)
    )
    rows.append(_box_row(sync_index=1, cam_id=2, frame_index=1, track_id=1, object_id=-4))

    boxes = BoxTracks(pd.DataFrame(rows))

    # Case A: cam 0 has 120 keyframes -> track 1 capped at 12, track 2 gets 10 (all in 50..59).
    sampled_many_gops = boxes.sample_at_keyframes(
        {0: list(range(120)), 2: [0]}, min_frames_per_track=4, max_frames_per_track=12
    )
    df = sampled_many_gops.df
    assert len(df[(df["cam_id"] == 0) & (df["track_id"] == 1)]) == 12
    assert len(df[(df["cam_id"] == 0) & (df["track_id"] == 2)]) == 10
    assert len(df[(df["cam_id"] == 1) & (df["track_id"] == 1)]) == 4
    # Cam 2 sliver at frame 0 was dropped, leaving only frame 1.
    cam2_frames = df[(df["cam_id"] == 2) & (df["track_id"] == 1)]["frame_index"].tolist()
    assert cam2_frames == [1]

    # Case B: cam 0 has only 1 keyframe at 0 -> both tracks supplemented to floor of 4.
    sampled_one_gop = boxes.sample_at_keyframes({0: [0]}, min_frames_per_track=4, max_frames_per_track=12)
    df1 = sampled_one_gop.df
    assert len(df1[(df1["cam_id"] == 0) & (df1["track_id"] == 1)]) == 4
    assert len(df1[(df1["cam_id"] == 0) & (df1["track_id"] == 2)]) == 4


def _write_synthetic_video(
    path: Path, n_frames: int = 20, gop_size: int = 10, width: int = 128, height: int = 96
) -> Path:
    container = av.open(str(path), mode="w")
    try:
        stream = container.add_stream("libx264", rate=30)
        stream.width = width
        stream.height = height
        stream.pix_fmt = "yuv420p"
        stream.options = {"g": str(gop_size), "keyint_min": str(gop_size), "sc_threshold": "0", "preset": "ultrafast"}
        for i in range(n_frames):
            img = np.full((height, width, 3), (i * 11) % 255, dtype=np.uint8)
            frame = av.VideoFrame.from_ndarray(img, format="bgr24")
            for pkt in stream.encode(frame):
                container.mux(pkt)
        for pkt in stream.encode():
            container.mux(pkt)
    finally:
        container.close()
    return path


class _FakeDetector:
    def detect(self, frame: np.ndarray, min_score: float | None = None) -> tuple[np.ndarray, np.ndarray]:
        h, w = frame.shape[:2]
        box = np.array([[w * 0.2, h * 0.2, w * 0.6, h * 0.8]], dtype=np.float32)
        score = np.array([0.95], dtype=np.float32)
        return box, score


class _FakeKeypointTracker:
    pixel_format = PixelFormat.BGR

    def keypoints_in_box(
        self, frame: np.ndarray, box: tuple[float, float, float, float]
    ) -> tuple[np.ndarray, np.ndarray]:
        cx = 0.5 * (box[0] + box[2])
        cy = 0.5 * (box[1] + box[3])
        xy = np.array([[cx, cy], [box[0] + 5.0, box[1] + 5.0]], dtype=np.float64)
        conf = np.array([0.9, 0.8], dtype=np.float64)
        return xy, conf


@pytest.mark.parametrize("rotation_count", [0, 1, 2, -1])
def test_track_objects_and_keypoints_parity_with_two_pass(tmp_path: Path, rotation_count: int) -> None:
    v0 = _write_synthetic_video(tmp_path / "cam_0.mp4", n_frames=10, gop_size=5)
    v1 = _write_synthetic_video(tmp_path / "cam_1.mp4", n_frames=10, gop_size=5)
    videos = {0: v0, 1: v1}
    timestamps = FrameTimestamps.from_videos(videos)
    detector = _FakeDetector()
    tracker = _FakeKeypointTracker()
    rotations = {0: rotation_count, 1: 0}

    boxes_1p, pts_1p = track_objects_and_keypoints(
        videos,
        detector,
        tracker,
        timestamps=timestamps,
        min_confidence=0.3,
        frame_step=2,
        rotation_counts=rotations,
    )

    boxes_2p = track_objects(
        videos,
        detector,
        timestamps=timestamps,
        frame_step=2,
        rotation_counts=rotations,
    )
    pts_2p = estimate_keypoints(videos, tracker, boxes_2p, min_confidence=0.3)

    sort_b = ["cam_id", "sync_index", "track_id"]
    pd.testing.assert_frame_equal(
        boxes_1p.df.sort_values(sort_b).reset_index(drop=True),
        boxes_2p.df.sort_values(sort_b).reset_index(drop=True),
    )

    sort_p = ["cam_id", "sync_index", "track_id", "keypoint_id"]
    df1 = pts_1p.df.sort_values(sort_p).reset_index(drop=True)
    df2 = pts_2p.df.sort_values(sort_p).reset_index(drop=True)
    assert len(df1) == len(df2) > 0
    assert (df1["object_id"] == df2["object_id"]).all()

    atol = 0.0 if rotation_count == 0 else 0.5
    np.testing.assert_allclose(df1["img_loc_x"].to_numpy(), df2["img_loc_x"].to_numpy(), atol=atol)
    np.testing.assert_allclose(df1["img_loc_y"].to_numpy(), df2["img_loc_y"].to_numpy(), atol=atol)


def test_single_pass_matches_separate_inference_through_triangulation(tmp_path: Path) -> None:
    class Detector:
        def detect(self, frame: np.ndarray, min_score: float | None = None) -> tuple[np.ndarray, np.ndarray]:
            # Camera 2 sees a bystander first, so the subject has different local track IDs.
            if frame.shape[1] == 160:
                boxes = [[8, 54, 48, 94], [60, 28, 100, 68]]
            else:
                boxes = [[34, 28, 74, 68]]
            return np.array(boxes, dtype=np.float32), np.full(len(boxes), 0.95, dtype=np.float32)

    class Keypoints:
        pixel_format = PixelFormat.BGR

        def keypoints_in_box(
            self, frame: np.ndarray, box: tuple[float, float, float, float]
        ) -> tuple[np.ndarray, np.ndarray]:
            offsets = np.array([[20, 10], [15, 20], [20, 20], [25, 20], [20, 30]])
            return offsets + box[:2], np.full(5, 0.95)

    widths = {2: 160, 7: 128}
    videos = {
        cam_id: _write_synthetic_video(tmp_path / f"cam_{cam_id}.mp4", n_frames=24, width=width)
        for cam_id, width in widths.items()
    }
    timestamps = FrameTimestamps.from_videos(videos)
    # Parallel cameras, 0.4 m apart. At 100 px focal length, 10 px disparity gives 4 m depth.
    cameras = CameraArray(
        {
            cam_id: CameraData(
                cam_id=cam_id,
                size=(width, 96),
                matrix=np.array([[100.0, 0, width / 2], [0, 100.0, 48], [0, 0, 1]]),
                distortions=np.zeros(5),
                rotation=np.eye(3),
                translation=np.array([0.0 if cam_id == 2 else -0.4, 0.0, 0.0]),
            )
            for cam_id, width in widths.items()
        }
    )
    detector, tracker = Detector(), Keypoints()
    min_confidence = 0.3
    truth = {(2, 1): 1, (2, 2): 0, (7, 1): 0}

    def reconstruct(boxes: BoxTracks, all_points: ImagePoints | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
        def points_for(selection: BoxTracks) -> ImagePoints:
            if all_points is not None:
                return all_points.filter_to_boxes(selection)
            return estimate_keypoints(videos, tracker, selection, min_confidence=min_confidence)

        sampled_boxes = boxes.sample_for_association(frames_per_track=12)
        sampled_points = points_for(sampled_boxes)
        sampled_counts = sampled_points.df.groupby(["cam_id", "track_id"])["sync_index"].nunique()
        assert sampled_counts.to_dict() == dict.fromkeys(truth, 12)
        embeddings = embeddings_by_true_object(sampled_points, truth)
        associations = associate_tracks(sampled_points, cameras, boxes, embeddings)
        assert set(associations.linked[["cam_id", "track_id", "object_id"]].itertuples(index=False, name=None)) == {
            (2, 2, 0),
            (7, 1, 0),
        }
        assert associations.unresolved[["cam_id", "track_id"]].values.tolist() == [[2, 1]]

        linked_points = points_for(boxes.apply_associations(associations))
        points = linked_points.df.set_index(["cam_id", "sync_index", "track_id", "keypoint_id"]).sort_index()
        world = linked_points.triangulate(cameras).df.set_index(["sync_index", "object_id", "keypoint_id"]).sort_index()
        return points.sort_index(axis=1), world

    separate = track_objects(videos, detector, timestamps=timestamps)
    expected_points, expected_world = reconstruct(separate)
    boxes, all_points = track_objects_and_keypoints(
        videos, detector, tracker, timestamps=timestamps, min_confidence=min_confidence
    )
    points, world = reconstruct(boxes, all_points)
    pd.testing.assert_frame_equal(points, expected_points, check_exact=True)
    pd.testing.assert_frame_equal(world, expected_world, check_exact=True)
    assert len(points) == 2 * 24 * 5
    assert world.index.equals(pd.MultiIndex.from_product([range(24), [0], range(5)]))
    xyz = [[0, -0.4, 4], [-0.2, 0, 4], [0, 0, 4], [0.2, 0, 4], [0, 0.4, 4]]
    np.testing.assert_allclose(world[["x_coord", "y_coord", "z_coord"]], np.tile(xyz, (24, 1)), atol=1e-6)


def test_track_objects_and_keypoints_guards(tmp_path: Path) -> None:
    v0 = _write_synthetic_video(tmp_path / "cam_0.mp4", n_frames=5, gop_size=5)
    videos = {0: v0}
    timestamps = FrameTimestamps.from_videos(videos)

    with pytest.raises(ValueError, match="detector must not be None"):
        track_objects_and_keypoints(
            videos,
            None,  # type: ignore[arg-type]
            _FakeKeypointTracker(),
            timestamps=timestamps,
            min_confidence=0.3,
        )

    class _GrayTracker(_FakeKeypointTracker):
        pixel_format = PixelFormat.GRAY

    with pytest.raises(ValueError, match="BGR"):
        track_objects_and_keypoints(
            videos,
            _FakeDetector(),
            _GrayTracker(),
            timestamps=timestamps,
            min_confidence=0.3,
        )


def test_sample_keyframe_boxes_and_reid_extraction_reuses_cache_to_seek(tmp_path: Path) -> None:
    v0 = _write_synthetic_video(tmp_path / "cam_0.mp4", n_frames=80, gop_size=20)
    videos = {0: v0}
    rows = [
        _box_row(sync_index=f, cam_id=0, frame_index=f, track_id=1, object_id=-1, width=128, height=96)
        for f in range(80)
    ]
    boxes = BoxTracks(pd.DataFrame(rows))

    reid_boxes = sample_keyframe_boxes(videos, boxes, min_frames_per_track=4, max_frames_per_track=12)
    assert reid_boxes.df["frame_index"].tolist() == [0, 20, 40, 60]

    class _FakeEncoder:
        def encode(self, crops):
            return np.tile(np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32), (len(crops), 1))

    created_sources = []
    from caliscope.recording.frame_source import FrameSource

    orig_from_path = FrameSource.from_path

    def spy_from_path(*args, **kwargs):
        src = orig_from_path(*args, **kwargs)
        created_sources.append(src)
        return src

    with patch.object(FrameSource, "from_path", side_effect=spy_from_path):
        embeddings = extract_reidentification_embeddings(videos, _FakeEncoder(), reid_boxes)

    assert len(embeddings) == 4
    assert len(created_sources) == 1
    assert created_sources[0]._seek_count > 0
    assert created_sources[0]._decoded_count <= 10


def test_track_mean_vectors_normalizes_and_guards_zero_norm() -> None:
    index = pd.DataFrame(
        [
            {"sync_index": 0, "cam_id": 0, "track_id": 1},
            {"sync_index": 1, "cam_id": 0, "track_id": 1},
            {"sync_index": 0, "cam_id": 0, "track_id": 2},
            {"sync_index": 1, "cam_id": 0, "track_id": 2},
        ]
    )
    vectors = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [1.0, 0.0, 0.0],
            [-1.0, 0.0, 0.0],  # Opposite vectors -> zero mean norm -> omitted.
        ],
        dtype=np.float32,
    )
    emb = ReidentificationEmbeddings(index, vectors)
    means = emb.track_mean_vectors()

    assert set(means) == {(0, 1)}
    np.testing.assert_allclose(means[(0, 1)], np.array([1.0, 1.0, 0.0]) / np.sqrt(2.0), atol=1e-6)
    assert np.linalg.norm(means[(0, 1)]) == pytest.approx(1.0, abs=1e-6)


def test_associate_tracks_rejects_cross_recording_embeddings_with_disjoint_sync_indices() -> None:
    k = np.array([[500.0, 0.0, 50.0], [0.0, 500.0, 50.0], [0.0, 0.0, 1.0]])
    d = np.zeros(5)
    cams = CameraArray(
        {
            0: CameraData(
                cam_id=0, size=(100, 100), matrix=k, distortions=d, rotation=np.eye(3), translation=np.zeros(3)
            ),
            1: CameraData(
                cam_id=1,
                size=(100, 100),
                matrix=k,
                distortions=d,
                rotation=np.eye(3),
                translation=np.array([1.0, 0.0, 0.0]),
            ),
        }
    )
    boxes = BoxTracks(
        pd.DataFrame(
            [
                _box_row(sync_index=0, cam_id=0, frame_index=0, track_id=1, object_id=-1),
                _box_row(sync_index=0, cam_id=1, frame_index=0, track_id=1, object_id=-2),
            ]
        )
    )
    points = ImagePoints(
        pd.DataFrame(
            [
                _point_row(sync_index=0, cam_id=0, frame_index=0, track_id=1, object_id=-1),
                _point_row(sync_index=0, cam_id=1, frame_index=0, track_id=1, object_id=-2),
            ]
        )
    )
    # Matching (cam_id, track_id) = (0, 1), but sync_index=999 is not in boxes -> rejected!
    wrong_emb = ReidentificationEmbeddings(
        pd.DataFrame([{"sync_index": 999, "cam_id": 0, "track_id": 1}]),
        np.array([[1.0, 0.0, 0.0]], dtype=np.float32),
    )
    with pytest.raises(ValueError, match="no usable embedding"):
        associate_tracks(points, cams, boxes, wrong_emb)
