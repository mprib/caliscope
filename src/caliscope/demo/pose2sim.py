"""One-command pose-based calibration demo on Pose2Sim's open 4-camera clip.

Downloads Pose2Sim's Demo_SinglePerson videos (~4.3 MB) and required ONNX
models (~260 MB on first run, cached locally), then runs Caliscope's
pose-based pipeline end to end so you can confirm your setup, see per-stage
timing on your hardware, and inspect the solved rig and 3D skeletons in a
synced browser viewer:

    1. Detect and track people in each camera (YOLOX + ByteTrack)
    2. Calibrate camera extrinsics from the primary walking subject (no board)
    3. Anchor the world frame with GeoCalib vertical, stature scale, and floor
    4. Associate tracked people across cameras (Dong 2019 + OSNet-AIN)
    5. Triangulate 3D pose and open an interactive synced video + 3D viewer

Usage:
    caliscope demo
    uvx --from "caliscope[tracking]" caliscope demo
"""

from __future__ import annotations

import argparse
import functools
import hashlib
import http.server
import importlib.util
import json
import mimetypes
import os
import re
import shutil
import socket
import socketserver
import sys
import time
import urllib.error
import urllib.request
import webbrowser
from importlib.resources import as_file, files
from pathlib import Path
from typing import Any, BinaryIO
from xml.etree import ElementTree

import numpy as np
from platformdirs import user_cache_dir

from caliscope import MODELS_DIR
from caliscope.api import (
    CalibrationError,
    CameraArray,
    CameraData,
    associate_tracks,
    calibrate_extrinsics,
    estimate_vertical,
    extract_reidentification_embeddings,
    sample_keyframe_boxes,
    track_objects_and_keypoints,
)
from caliscope.estimators.model_store import ensure_model
from caliscope.estimators.vertical import GEOCALIB_FIELDS_SPEC
from caliscope.recording.synchronized_timestamps import SynchronizedTimestamps
from caliscope.reporting import print_extrinsic_report, rich_download_progress
from caliscope.trackers.model_card import ModelCard, ReidentificationCard
from caliscope.trackers.model_download import download_and_extract_model
from caliscope.trackers.onnx_tracker import OnnxTracker
from caliscope.trackers.reidentification_encoder import ReidentificationEncoder

POSE2SIM_COMMIT = "0ffd728c1efc1ff1e485c74f6843eaa932693e65"
POSE2SIM_RAW_BASE = (
    f"https://raw.githubusercontent.com/perfanalytics/pose2sim/{POSE2SIM_COMMIT}/Pose2Sim/Demo_SinglePerson"
)
POSE2SIM_SHA256: dict[str, str] = {
    "cam01.mp4": "cf4f2816c86bea4bfbea255333d8626ff32a3ecabdab8b0fb147cea9167fde3a",
    "cam02.mp4": "94ff87cf978b8406e8aa36ab3c5362e72848994e87652f0dc7a33c315e8e0442",
    "cam03.mp4": "b8b329f832f178f27ecb78d024d5026b96c6adb36c387bfe2c0af85eab8a11ca",
    "cam04.mp4": "b5c0e7863fd70d008e7178d3c556b045b0ea5f78fcd61ca548a0b2e807e641f7",
    "Calib.qca.txt": "fd90e4bbae3278ef1dc0cdd42a34ee06bf88286f628a02c00a29407aa39e34c5",
}
DEFAULT_PORT = 4173
CAMERA_IDS = (1, 2, 3, 4)
PERSON_COLORS = ("#89b4fa", "#f38ba8", "#a6e3a1", "#f9e2af", "#cba6f7", "#94e2d5")
SOURCE_FPS = 60.0


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def download_file(url: str, dest: Path, *, expected_sha256: str | None = None) -> Path:
    """Download a file with timeout, optional SHA-256 verification, and atomic install."""
    if dest.exists() and dest.stat().st_size > 0:
        if expected_sha256 is None or _sha256_file(dest) == expected_sha256:
            return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    try:
        response = urllib.request.urlopen(url, timeout=30)  # noqa: S310 — pinned GitHub URL
    except urllib.error.HTTPError as exc:
        raise ConnectionError(f"HTTP {exc.code} downloading {dest.name} from {url}") from exc
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise ConnectionError(f"Failed to download {dest.name} from {url}: {exc}") from exc

    content_length = response.headers.get("Content-Length")
    total_bytes = int(content_length) if content_length else -1
    downloaded = 0
    try:
        with rich_download_progress(f"Downloading {dest.name}") as progress_cb, open(tmp, "wb") as fh:
            while True:
                chunk = response.read(16384)
                if not chunk:
                    break
                fh.write(chunk)
                downloaded += len(chunk)
                progress_cb(downloaded, total_bytes)
        if expected_sha256 is not None:
            actual = _sha256_file(tmp)
            if actual != expected_sha256:
                raise ValueError(
                    f"Checksum mismatch for {dest.name} (expected {expected_sha256[:12]}..., got {actual[:12]}...)"
                )
        tmp.replace(dest)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    finally:
        response.close()
    return dest


def ensure_demo_data(cache_dir: Path, demo_dir: Path | None) -> tuple[dict[int, Path], Path]:
    """Return paths to the 4 synchronized videos and Calib.qca.txt."""
    if demo_dir is not None:
        videos = {c: demo_dir / "videos" / f"cam0{c}.mp4" for c in CAMERA_IDS}
        qca = demo_dir / "calibration" / "Calib.qca.txt"
        missing = [str(p) for p in (*videos.values(), qca) if not p.exists()]
        if missing:
            raise FileNotFoundError(
                "Missing expected Pose2Sim Demo_SinglePerson files in --demo-dir:\n  " + "\n  ".join(missing)
            )
        return videos, qca

    data_root = cache_dir / "Demo_SinglePerson"
    videos = {
        c: download_file(
            f"{POSE2SIM_RAW_BASE}/videos/cam0{c}.mp4",
            data_root / "videos" / f"cam0{c}.mp4",
            expected_sha256=POSE2SIM_SHA256[f"cam0{c}.mp4"],
        )
        for c in CAMERA_IDS
    }
    qca = download_file(
        f"{POSE2SIM_RAW_BASE}/calibration/Calib.qca.txt",
        data_root / "calibration" / "Calib.qca.txt",
        expected_sha256=POSE2SIM_SHA256["Calib.qca.txt"],
    )
    return videos, qca


def copy_viewer_assets(dest_dir: Path) -> None:
    """Copy packaged Three.js viewer static files into dest_dir."""
    viewer_pkg = files("caliscope.demo").joinpath("viewer")
    with as_file(viewer_pkg) as viewer_path:
        shutil.copytree(viewer_path, dest_dir)


def _bind_viewer_server(serve_dir: Path, requested_port: int | None) -> tuple[ThreadingHTTPServer, int]:
    """Bind the loopback viewer server, falling back to a free port when none was specified."""
    handler = functools.partial(RangeHTTPRequestHandler, directory=str(serve_dir))
    if requested_port is not None:
        server = ThreadingHTTPServer(("127.0.0.1", requested_port), handler)
        return server, int(server.server_address[1])
    try:
        server = ThreadingHTTPServer(("127.0.0.1", DEFAULT_PORT), handler)
    except OSError:
        server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    return server, int(server.server_address[1])


def load_qca(path: Path, *, include_extrinsics: bool) -> CameraArray:
    """Parse Qualisys Calib.qca.txt into a Caliscope CameraArray.

    Qualisys stores camera-to-world rotation and camera center in mm, looking down -Z.
    """
    root = ElementTree.parse(path).getroot()
    flip = np.diag([1.0, -1.0, -1.0])
    cameras: dict[int, CameraData] = {}
    for cam in root.findall("cameras/camera"):
        cam_id = int(cam.attrib["serial"][-2:])
        fov, tr, k = cam.find("fov_video"), cam.find("transform"), cam.find("intrinsic")
        if fov is None or tr is None or k is None:
            continue
        width = int(float(fov.attrib["right"]) - float(fov.attrib["left"]) + 1)
        height = int(float(fov.attrib["bottom"]) - float(fov.attrib["top"]) + 1)

        def param(name: str, elem: ElementTree.Element = k) -> float:
            return float(elem.attrib[name]) / 64.0

        matrix = np.array(
            [
                [param("focalLengthU"), 0.0, param("centerPointU") - float(fov.attrib["left"])],
                [0.0, param("focalLengthV"), param("centerPointV") - float(fov.attrib["top"])],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        dist = np.array(
            [
                param("radialDistortion1"),
                param("radialDistortion2"),
                param("tangentalDistortion1"),
                param("tangentalDistortion2"),
                0.0,
            ],
            dtype=np.float64,
        )
        if include_extrinsics:
            world_to_cam = np.array(
                [[float(tr.attrib[f"r{i}{j}"]) for j in (1, 2, 3)] for i in (1, 2, 3)],
                dtype=np.float64,
            )
            centre = np.array([float(tr.attrib[a]) for a in "xyz"], dtype=np.float64) / 1000.0
            rotation = flip @ world_to_cam
            translation = -rotation @ centre
        else:
            rotation = None
            translation = None
        cameras[cam_id] = CameraData(
            cam_id=cam_id,
            size=(width, height),
            matrix=matrix,
            distortions=dist,
            rotation=rotation,
            translation=translation,
        )
    return CameraArray(cameras)


def compare_and_align_reference(est: CameraArray, ref: CameraArray) -> tuple[dict[str, float], CameraArray]:
    """Compare solved rig to Qualisys reference and align reference into solved world."""
    cam_ids = sorted(set(est.posed_cameras.keys()) & set(ref.posed_cameras.keys()))
    est_pos_list: list[np.ndarray] = []
    ref_pos_list: list[np.ndarray] = []
    for c in cam_ids:
        r_est, t_est = est.cameras[c].rotation, est.cameras[c].translation
        r_ref, t_ref = ref.cameras[c].rotation, ref.cameras[c].translation
        assert r_est is not None and t_est is not None and r_ref is not None and t_ref is not None
        est_pos_list.append(-r_est.T @ t_est)
        ref_pos_list.append(-r_ref.T @ t_ref)
    est_pos = np.array(est_pos_list)
    ref_pos = np.array(ref_pos_list)

    # Umeyama alignment: ref -> est
    mu_r, mu_e = ref_pos.mean(axis=0), est_pos.mean(axis=0)
    rc, ec = ref_pos - mu_r, est_pos - mu_e
    cov = (ec.T @ rc) / len(cam_ids)
    u, s, vt = np.linalg.svd(cov)
    d = np.diag([1.0, 1.0, np.linalg.det(u @ vt)])
    r_ref_to_est = u @ d @ vt
    var_r = float(np.sum(rc**2) / len(cam_ids))
    # scale_ref_to_est maps ref -> est; its inverse is ref / est
    scale_ref_to_est = float(np.trace(np.diag(s) @ d) / var_r)
    scale_ref_over_est = 1.0 / scale_ref_to_est

    t_rig = mu_e - (r_ref_to_est @ mu_r)
    t_sim = mu_e - scale_ref_to_est * (r_ref_to_est @ mu_r)

    rig_pos_err_cm = np.linalg.norm((ref_pos @ r_ref_to_est.T + t_rig) - est_pos, axis=1) * 100.0
    sim_pos_err_cm = (
        np.linalg.norm((scale_ref_to_est * (ref_pos @ r_ref_to_est.T) + t_sim) - est_pos, axis=1)
        * 100.0
        * scale_ref_over_est
    )

    rot_errs: list[float] = []
    aligned_cameras: dict[int, CameraData] = {}
    for c in cam_ids:
        r_est = est.cameras[c].rotation
        r_ref = ref.cameras[c].rotation
        t_ref = ref.cameras[c].translation
        assert r_est is not None and r_ref is not None and t_ref is not None
        r_aligned = r_ref @ r_ref_to_est.T
        t_aligned = t_ref - r_aligned @ t_rig
        delta = r_est @ r_aligned.T
        cos_a = float(np.clip((np.trace(delta) - 1.0) / 2.0, -1.0, 1.0))
        rot_errs.append(float(np.degrees(np.arccos(cos_a))))
        aligned_cameras[c] = CameraData(
            cam_id=c,
            size=ref.cameras[c].size,
            matrix=ref.cameras[c].matrix,
            distortions=ref.cameras[c].distortions,
            rotation=r_aligned,
            translation=t_aligned,
        )

    up_ref_in_est = r_ref_to_est @ np.array([0.0, 0.0, 1.0])
    up_err_deg = float(np.degrees(np.arccos(np.clip(abs(up_ref_in_est[2]), 0.0, 1.0))))

    stats = {
        "rotation_mean_deg": float(np.mean(rot_errs)),
        "rotation_max_deg": float(np.max(rot_errs)),
        "position_rigid_mean_cm": float(np.mean(rig_pos_err_cm)),
        "position_rigid_max_cm": float(np.max(rig_pos_err_cm)),
        "position_sim_mean_cm": float(np.mean(sim_pos_err_cm)),
        "position_sim_max_cm": float(np.max(sim_pos_err_cm)),
        "scale_ratio": scale_ref_over_est,
        "vertical_deg": up_err_deg,
    }
    return stats, CameraArray(aligned_cameras)


def serialize_rig(
    rig_id: str,
    name: str,
    color: str,
    cameras: CameraArray,
    *,
    visible: bool,
    show_labels: bool,
) -> dict[str, Any]:
    """Serialize a CameraArray into the viewer's rig schema."""
    entries = []
    for cam_id in sorted(cameras.posed_cameras.keys()):
        cam = cameras.cameras[cam_id]
        assert cam.matrix is not None and cam.rotation is not None and cam.translation is not None
        r = cam.rotation
        t = cam.translation
        centre = -r.T @ t
        entries.append(
            {
                "id": f"cam0{cam_id}",
                "image_size_px": [int(cam.size[0]), int(cam.size[1])],
                "intrinsics_px": np.asarray(cam.matrix, dtype=float).tolist(),
                "world_to_camera_rotation": np.asarray(r, dtype=float).tolist(),
                "world_to_camera_translation_m": np.asarray(t, dtype=float).tolist(),
                "camera_to_world_rotation": np.asarray(r.T, dtype=float).tolist(),
                "center_m": np.asarray(centre, dtype=float).tolist(),
                "video_url": f"./video/cam0{cam_id}.mp4",
            }
        )
    return {
        "id": rig_id,
        "name": name,
        "color": color,
        "visible": visible,
        "show_labels": show_labels,
        "frustum_depth_m": 0.45,
        "cameras": entries,
    }


def build_playback_json(
    *,
    pose_card: ModelCard,
    estimated_cameras: CameraArray,
    aligned_ref_cameras: CameraArray,
    world_points_df: Any,
    linked_boxes_df: Any,
    linked_points_df: Any,
    stats: dict[str, float],
    reproj_rmse_px: float,
    frame_step: int,
) -> dict[str, Any]:
    """Build the single-recording playback JSON consumed by examples/viewer."""
    sync_indices = sorted(int(s) for s in world_points_df["sync_index"].unique())
    if not sync_indices:
        raise CalibrationError("No 3D keypoints were triangulated; cannot build playback bundle.")
    idx_to_pos = {s: i for i, s in enumerate(sync_indices)}
    n_frames = len(sync_indices)
    effective_hz = SOURCE_FPS / frame_step
    first_sync = sync_indices[0]
    times_s = [round((s - first_sync) / SOURCE_FPS, 6) for s in sync_indices]
    video_offset_s = round(first_sync / SOURCE_FPS, 6)
    source_frames = [s + 1 for s in sync_indices]

    id_to_name = {pid: name for name, pid in pose_card.point_name_to_id.items()}
    point_ids = sorted(id_to_name.keys())
    labels = [id_to_name[pid] for pid in point_ids]
    pid_to_col = {pid: idx for idx, pid in enumerate(point_ids)}

    edges: list[list[str]] = []
    if pose_card.wireframe is not None:
        for seg in pose_card.wireframe.segments:
            if seg.point_A in pose_card.point_name_to_id and seg.point_B in pose_card.point_name_to_id:
                edges.append([seg.point_A, seg.point_B])

    # 3D person layers
    layers = []
    object_ids = sorted(int(o) for o in world_points_df["object_id"].unique())
    for obj_id in object_ids:
        positions: list[list[list[float] | None]] = [[None] * len(point_ids) for _ in range(n_frames)]
        sub = world_points_df[world_points_df["object_id"] == obj_id]
        for row in sub.itertuples(index=False):
            frame_pos = idx_to_pos.get(int(row.sync_index))
            col = pid_to_col.get(int(row.keypoint_id))
            if frame_pos is None or col is None:
                continue
            xyz = [float(row.x_coord), float(row.y_coord), float(row.z_coord)]
            if all(np.isfinite(xyz)):
                positions[frame_pos][col] = [round(v, 4) for v in xyz]
        color = PERSON_COLORS[obj_id % len(PERSON_COLORS)]
        label = f"Person {obj_id}"
        layers.append(
            {
                "id": f"person_{obj_id}",
                "name": label,
                "color": color,
                "visible": True,
                "point_radius_m": 0.022,
                "labels": labels,
                "edges": edges,
                "positions": positions,
            }
        )

    # 2D camera overlays (boxes + keypoints per camera per frame)
    pts_lookup: dict[tuple[int, int, int], list[list[float] | None]] = {}
    for row in linked_points_df.itertuples(index=False):
        key = (int(row.cam_id), int(row.sync_index), int(row.object_id))
        col = pid_to_col.get(int(row.keypoint_id))
        if col is None:
            continue
        arr = pts_lookup.setdefault(key, [None] * len(point_ids))
        arr[col] = [round(float(row.img_loc_x), 1), round(float(row.img_loc_y), 1)]

    overlay_cameras: dict[str, list[list[dict[str, Any]] | None]] = {}
    for cam_id in sorted(estimated_cameras.posed_cameras.keys()):
        frames_list: list[list[dict[str, Any]] | None] = [None] * n_frames
        cam_boxes = linked_boxes_df[linked_boxes_df["cam_id"] == cam_id]
        for sync_idx, group in cam_boxes.groupby("sync_index"):
            frame_pos = idx_to_pos.get(int(sync_idx))
            if frame_pos is None:
                continue
            tracks = []
            for row in group.itertuples(index=False):
                obj_id = int(row.object_id)
                color = PERSON_COLORS[obj_id % len(PERSON_COLORS)]
                tracks.append(
                    {
                        "id": obj_id,
                        "label": f"Person {obj_id}",
                        "color": color,
                        "box": [
                            round(float(row.box_x1), 1),
                            round(float(row.box_y1), 1),
                            round(float(row.box_x2), 1),
                            round(float(row.box_y2), 1),
                        ],
                        "points": pts_lookup.get((cam_id, int(sync_idx), obj_id), []),
                    }
                )
            frames_list[frame_pos] = tracks
        overlay_cameras[f"cam0{cam_id}"] = frames_list

    metrics = [
        {"label": "Reproj. RMSE", "value": f"{reproj_rmse_px:.2f} px"},
        {"label": "Rotation err", "value": f"{stats['rotation_mean_deg']:.2f}° (max {stats['rotation_max_deg']:.2f}°)"},
        {"label": "Pos. err (rigid)", "value": f"{stats['position_rigid_mean_cm']:.1f} cm"},
        {"label": "Pos. err (sim)", "value": f"{stats['position_sim_mean_cm']:.1f} cm"},
        {"label": "Scale (ref/est)", "value": f"{stats['scale_ratio']:.3f}"},
        {"label": "Vertical err", "value": f"{stats['vertical_deg']:.2f}°"},
    ]

    return {
        "schema_version": 1,
        "title": "Pose2Sim Demo_SinglePerson (pose-based calibration)",
        "sampling_rate_hz": effective_hz,
        "times_s": times_s,
        "video_offset_s": video_offset_s,
        "source_frames": source_frames,
        "layers": layers,
        "rigs": [
            serialize_rig(
                "caliscope",
                "Caliscope (pose-based)",
                "#89dceb",
                estimated_cameras,
                visible=True,
                show_labels=True,
            ),
            serialize_rig(
                "qualisys",
                "Qualisys (reference)",
                "#f9e2af",
                aligned_ref_cameras,
                visible=False,
                show_labels=False,
            ),
        ],
        "camera_overlays": {"cameras": overlay_cameras, "interpolate_frames": 0},
        "metrics": metrics,
    }


class RangeHTTPRequestHandler(http.server.SimpleHTTPRequestHandler):
    """Static file handler with HTTP Range support so browser <video> seeking works."""

    extensions_map = {
        **http.server.SimpleHTTPRequestHandler.extensions_map,
        ".js": "application/javascript",
        ".mjs": "application/javascript",
        ".css": "text/css",
        ".json": "application/json",
        ".mp4": "video/mp4",
    }
    _range_re = re.compile(r"bytes=(\d+)-(\d*)")

    def log_message(self, format: str, *args: Any) -> None:
        return

    def send_head(self) -> BinaryIO | None:  # type: ignore[override]
        path = self.translate_path(self.path)
        if os.path.isdir(path):
            return super().send_head()
        range_header = self.headers.get("Range")
        if not range_header or not os.path.exists(path):
            return super().send_head()
        match = self._range_re.match(range_header)
        if not match:
            return super().send_head()

        file_size = os.path.getsize(path)
        start = int(match.group(1))
        end = int(match.group(2)) if match.group(2) else file_size - 1
        if start >= file_size:
            self.send_error(416, "Requested Range Not Satisfiable")
            return None
        end = min(end, file_size - 1)
        length = end - start + 1

        f = open(path, "rb")
        f.seek(start)
        ctype = mimetypes.guess_type(path)[0] or "application/octet-stream"
        self.send_response(206)
        self.send_header("Content-Type", ctype)
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Range", f"bytes {start}-{end}/{file_size}")
        self.send_header("Content-Length", str(length))
        self.end_headers()
        self._range_remaining = length
        return f

    def end_headers(self) -> None:
        self.send_header("Cache-Control", "no-store")
        super().end_headers()

    def copyfile(self, source: Any, outputfile: Any) -> None:
        remaining = getattr(self, "_range_remaining", None)
        try:
            if remaining is None:
                super().copyfile(source, outputfile)
                return
            self._range_remaining = None
            while remaining > 0:
                chunk = source.read(min(65536, remaining))
                if not chunk:
                    break
                outputfile.write(chunk)
                remaining -= len(chunk)
        except (BrokenPipeError, ConnectionResetError):
            return


class ThreadingHTTPServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True
    allow_reuse_address = True


def serve_viewer(
    serve_dir: Path,
    requested_port: int | None,
    open_browser: bool,
    *,
    cache_dir: Path | None = None,
) -> None:
    """Serve the built viewer bundle, playback.json, and videos on loopback."""
    server, port = _bind_viewer_server(serve_dir, requested_port)
    url = f"http://127.0.0.1:{port}/"
    print(f"\nViewer running at {url}  (press Ctrl-C to stop)", flush=True)
    if not open_browser:
        print(f"  If running over SSH, forward with: ssh -L {port}:127.0.0.1:{port} <host>", flush=True)
    if cache_dir is not None:
        reopen = "caliscope demo --serve-only"
        default_cache = Path(user_cache_dir("caliscope")) / "pose2sim_demo"
        if cache_dir != default_cache:
            reopen += f" --cache-dir {cache_dir}"
        print(f"  Reopen later without reprocessing: {reopen}", flush=True)
    if open_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping viewer.")
    finally:
        server.server_close()


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="caliscope demo",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=Path(user_cache_dir("caliscope")) / "pose2sim_demo",
        help="Directory for cached videos, viewer output, and playback.json",
    )
    parser.add_argument(
        "--demo-dir",
        type=Path,
        default=None,
        help="Optional local path to Pose2Sim/Demo_SinglePerson (skips downloading videos)",
    )
    parser.add_argument("--frame-step", type=int, default=2, help="Process every Nth frame (default: 2)")
    parser.add_argument("--stature", type=float, default=1.70, help="Assumed subject stature in meters (default: 1.70)")
    parser.add_argument(
        "--vertical-frames",
        type=int,
        default=2,
        help="Frames per camera for GeoCalib vertical estimation (default: 2)",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=None,
        help=f"Localhost port for the viewer (default: {DEFAULT_PORT}, falling back to a free port)",
    )
    parser.add_argument("--no-browser", action="store_true", help="Do not automatically open the browser")
    parser.add_argument("--no-serve", action="store_true", help="Export playback.json and exit without starting server")
    parser.add_argument(
        "--serve-only",
        action="store_true",
        help="Skip processing and reopen the previously exported viewer from --cache-dir",
    )
    return parser.parse_args(argv)


def _check_port_available(port: int) -> None:
    """Raise OSError early if an explicitly requested loopback port is already in use."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind(("127.0.0.1", port))


def _validate_args(args: argparse.Namespace) -> None:
    if args.frame_step < 1:
        raise ValueError(f"--frame-step must be >= 1, got {args.frame_step}")
    if not np.isfinite(args.stature) or args.stature <= 0:
        raise ValueError(f"--stature must be positive, got {args.stature}")
    if args.vertical_frames < 1:
        raise ValueError(f"--vertical-frames must be >= 1, got {args.vertical_frames}")
    if args.port is not None and not (1 <= args.port <= 65535):
        raise ValueError(f"--port must be in 1..65535, got {args.port}")


def _run_demo(args: argparse.Namespace) -> None:
    _validate_args(args)
    serve_dir = args.cache_dir / "serve"

    if args.serve_only:
        if not (serve_dir / "playback.json").exists():
            raise FileNotFoundError(
                f"No cached playback.json found at {serve_dir}. Run 'caliscope demo' without --serve-only first."
            )
        if args.port is not None:
            _check_port_available(args.port)
        serve_viewer(serve_dir, args.port, open_browser=not args.no_browser, cache_dir=args.cache_dir)
        return

    if importlib.util.find_spec("onnxruntime") is None:
        print(
            "The pose-based demo requires pose tracking dependencies.\n"
            'Install with: pip install "caliscope[tracking]" (or "caliscope[tracking-gpu]")',
            file=sys.stderr,
        )
        sys.exit(1)

    if not args.no_serve and args.port is not None:
        _check_port_available(args.port)

    t_total = time.perf_counter()

    card_dir = Path(str(files("caliscope.trackers.model_cards")))
    pose_card = ModelCard.from_toml(card_dir / "rtmpose_l_halpe26.toml", models_dir=MODELS_DIR)
    reid_card = ReidentificationCard.from_toml(card_dir / "osnet_ain_x1_0_msmt17.toml", models_dir=MODELS_DIR)
    model_sources = [c for c in (pose_card, pose_card.detector, reid_card) if c is not None]
    missing_models = [c.name for c in model_sources if not c.onnx_exists]
    if not GEOCALIB_FIELDS_SPEC.model_path.exists():
        missing_models.append(GEOCALIB_FIELDS_SPEC.name)

    print("[1/6] Preparing Pose2Sim Demo_SinglePerson data and ONNX models...", flush=True)
    if missing_models:
        print(
            f"    first-run downloads (~260 MB models + ~4.3 MB sample video); "
            f"models cache: {MODELS_DIR}, demo cache: {args.cache_dir}",
            flush=True,
        )
    else:
        print(f"    all ONNX models cached in {MODELS_DIR}", flush=True)

    videos, qca_path = ensure_demo_data(args.cache_dir, args.demo_dir)

    ref_cameras = load_qca(qca_path, include_extrinsics=True)
    unposed_cameras = load_qca(qca_path, include_extrinsics=False)

    for card in model_sources:
        if not card.onnx_exists:
            with rich_download_progress(f"Downloading {card.name}") as dl_cb:
                download_and_extract_model(card, MODELS_DIR, progress_callback=dl_cb)
    if not GEOCALIB_FIELDS_SPEC.model_path.exists():
        with rich_download_progress(f"Downloading {GEOCALIB_FIELDS_SPEC.name}") as dl_cb:
            ensure_model(GEOCALIB_FIELDS_SPEC, progress_callback=dl_cb)

    tracker = OnnxTracker(pose_card)
    encoder = ReidentificationEncoder(reid_card)

    print(f"[2/6] Detecting, tracking, and estimating 2D pose (frame_step={args.frame_step})...", flush=True)
    t0 = time.perf_counter()
    timestamps = SynchronizedTimestamps.from_anchor_frames(videos, {c: 0 for c in videos})
    boxes, points = track_objects_and_keypoints(
        videos,
        tracker.detector,
        tracker,
        timestamps=timestamps,
        frame_step=args.frame_step,
        min_confidence=pose_card.confidence_threshold,
    )
    print(
        f"    tracked {len(boxes.df)} boxes and {len(points.df)} keypoints in {time.perf_counter() - t0:.1f}s "
        f"(tracks/cam: {boxes.df.groupby('cam_id').track_id.nunique().to_dict()})",
        flush=True,
    )

    print("[3/6] Calibrating camera extrinsics from the primary walking subject...", flush=True)
    t0 = time.perf_counter()
    subject_boxes = boxes.exclude_edge_boxes().primary_tracks()
    primary_points = points.filter_to_boxes(subject_boxes)
    run = calibrate_extrinsics(primary_points, unposed_cameras, constraints=None, refine_intrinsics=False)
    volume = run.capture_volume
    n_posed = len(volume.camera_array.posed_cameras)
    n_total = len(unposed_cameras.cameras)
    if n_posed < 2:
        raise CalibrationError(f"Only {n_posed}/{n_total} cameras were posed; at least 2 are required.")
    print(f"    calibrated {n_posed}/{n_total} cameras in {time.perf_counter() - t0:.1f}s", flush=True)

    print(
        f"[4/6] Anchoring world frame (GeoCalib vertical, assumed {args.stature:.2f} m stature, floor)...",
        flush=True,
    )
    t0 = time.perf_counter()
    vertical = estimate_vertical(videos, unposed_cameras, frames_per_camera=args.vertical_frames)
    volume = volume.oriented(up=vertical.up_per_cam)
    volume = volume.scaled(pose_card.stature_cue(meters=args.stature))
    volume = volume.grounded()
    volume = volume.centered()
    print(f"    anchored world frame in {time.perf_counter() - t0:.1f}s", flush=True)

    print_extrinsic_report(volume)
    stats, aligned_ref = compare_and_align_reference(volume.camera_array, ref_cameras)
    print("Comparison vs. Pose2Sim Qualisys reference (Calib.qca.txt):")
    print(
        f"  Rotation error:       mean {stats['rotation_mean_deg']:.2f} deg (max {stats['rotation_max_deg']:.2f} deg)"
    )
    print(
        f"  Position err (rigid): mean {stats['position_rigid_mean_cm']:.1f} cm "
        f"(max {stats['position_rigid_max_cm']:.1f} cm)  [includes assumed {args.stature:.2f} m stature scale]"
    )
    print(
        f"  Position err (sim):   mean {stats['position_sim_mean_cm']:.1f} cm "
        f"(max {stats['position_sim_max_cm']:.1f} cm)  [scale-invariant shape accuracy]"
    )
    print(f"  Scale ratio (ref/est): {stats['scale_ratio']:.4f} (using assumed {args.stature:.2f} m stature)")
    print(f"  Vertical vs Qualisys: {stats['vertical_deg']:.2f} deg", flush=True)

    print("[5/6] Associating all people across cameras and triangulating 3D pose...", flush=True)
    t0 = time.perf_counter()
    sampled = boxes.sample_for_association()
    sample_points = points.filter_to_boxes(sampled)
    reid_boxes = sample_keyframe_boxes(videos, boxes)
    embeddings = extract_reidentification_embeddings(videos, encoder, reid_boxes)
    associations = associate_tracks(sample_points, volume.camera_array, boxes, embeddings)
    linked_boxes = boxes.apply_associations(associations).exclude_edge_boxes(margin_px=0)
    linked_points = points.filter_to_boxes(linked_boxes)
    world_points = linked_points.triangulate(volume.camera_array)
    n_people = len(world_points.df["object_id"].unique())
    if n_people == 0 or len(world_points.df) == 0:
        raise CalibrationError("No 3D people were triangulated from the linked tracks.")
    print(
        f"    linked and triangulated {n_people} people ({len(world_points.df)} 3D points) "
        f"in {time.perf_counter() - t0:.1f}s",
        flush=True,
    )

    print("[6/6] Exporting synced playback bundle...", flush=True)
    reproj_rmse = float(volume.reprojection_report.overall_rmse)
    playback = build_playback_json(
        pose_card=pose_card,
        estimated_cameras=volume.camera_array,
        aligned_ref_cameras=aligned_ref,
        world_points_df=world_points.df,
        linked_boxes_df=linked_boxes.df,
        linked_points_df=linked_points.df,
        stats=stats,
        reproj_rmse_px=reproj_rmse,
        frame_step=args.frame_step,
    )

    # Build into a staging directory first so a failure never destroys the previous export.
    staging_dir = args.cache_dir / "serve.tmp"
    if staging_dir.exists():
        shutil.rmtree(staging_dir)
    copy_viewer_assets(staging_dir)
    video_serve_dir = staging_dir / "video"
    video_serve_dir.mkdir(parents=True, exist_ok=True)
    for cam_id, video_path in videos.items():
        dst = video_serve_dir / f"cam0{cam_id}.mp4"
        try:
            os.symlink(video_path.resolve(), dst)
        except OSError:
            shutil.copy2(video_path, dst)
    (staging_dir / "playback.json").write_text(json.dumps(playback), encoding="utf-8")

    backup_dir = args.cache_dir / "serve.old"
    if backup_dir.exists():
        shutil.rmtree(backup_dir)
    if serve_dir.exists():
        serve_dir.rename(backup_dir)
    staging_dir.rename(serve_dir)
    if backup_dir.exists():
        shutil.rmtree(backup_dir)

    playback_path = serve_dir / "playback.json"
    print(
        f"    wrote {playback_path} ({n_posed}/{n_total} cameras, {n_people} people, "
        f"total time: {time.perf_counter() - t_total:.1f}s)",
        flush=True,
    )

    if not args.no_serve:
        serve_viewer(serve_dir, args.port, open_browser=not args.no_browser, cache_dir=args.cache_dir)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    try:
        _run_demo(args)
    except KeyboardInterrupt:
        print("\nInterrupted.", file=sys.stderr)
        sys.exit(130)
    except (FileNotFoundError, ConnectionError, CalibrationError, ValueError, OSError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
