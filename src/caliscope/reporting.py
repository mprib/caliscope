"""Rich terminal reporting for caliscope's scripting API.

Provides progress bars for long-running operations and colored
quality reports for intrinsic/extrinsic calibration results.

This module imports Rich unconditionally. Core calibration functions
do NOT import this module -- they accept an optional ProgressCallback
protocol parameter instead.
"""

from __future__ import annotations

from collections.abc import Callable, Generator
from contextlib import contextmanager
import threading
import time

from rich.console import Console
from rich.progress import (
    BarColumn,
    DownloadColumn,
    MofNCompleteColumn,
    Progress,
    SpinnerColumn,
    TaskID,
    TextColumn,
    TimeElapsedColumn,
    TimeRemainingColumn,
    TransferSpeedColumn,
)
from rich.table import Table
from rich import box

from caliscope.core.calibrate_intrinsics import IntrinsicCalibrationOutput, IntrinsicCalibrationReport
from caliscope.core.capture_volume import CaptureVolume
from caliscope.core.point_data import ImagePoints
from caliscope.progress import ProgressCallback

__all__ = [
    "ProgressCallback",
    "RichProgressBar",
    "rich_download_progress",
    "rich_stage_spinner",
    "print_intrinsic_report",
    "print_extrinsic_report",
    "print_camera_pair_coverage",
    "print_coverage_grid",
]


# --- Progress ---


class RichProgressBar:
    """Rich progress bar implementing ProgressCallback.

    Always use as a context manager so the live display stops cleanly:

        with RichProgressBar(label="Detecting people", unit="boxes") as progress:
            boxes = track_objects(videos, detector, timestamps=ts, progress=progress)
    """

    def __init__(
        self,
        console: Console | None = None,
        *,
        label: str | None = None,
        unit: str = "pts",
    ) -> None:
        self._console = console or Console(stderr=True)
        self._label = label
        self._unit = unit
        self._disable = not self._console.is_terminal
        self._progress = Progress(
            TextColumn("[bold blue]{task.description}"),
            BarColumn(),
            MofNCompleteColumn(),
            TimeRemainingColumn(),
            console=self._console,
            disable=self._disable,
        )
        self._tasks: dict[int, TaskID] = {}
        self._total_landmarks: dict[int, int] = {}
        self._started = False
        self._label_printed = False
        self._lock = threading.Lock()

    def __enter__(self) -> RichProgressBar:
        self._print_label_if_needed()
        self._progress.start()
        self._started = True
        return self

    def __exit__(self, *exc: object) -> None:
        self._progress.stop()
        self._started = False

    def _print_label_if_needed(self) -> None:
        if self._label and not self._label_printed and not self._disable:
            self._console.print(f"[dim]{self._label}[/dim]")
            self._label_printed = True

    def _ensure_started(self) -> None:
        """Start the progress display if not already started. Must be called while lock is held."""
        if not self._started:
            self._print_label_if_needed()
            self._progress.start()
            self._started = True

    def on_info(self, message: str) -> None:
        with self._lock:
            self._ensure_started()
            if not self._disable:
                self._progress.console.print(f"  [dim]{message}[/dim]")

    def on_video_start(self, cam_id: int, total_frames: int) -> None:
        with self._lock:
            self._ensure_started()
            self._total_landmarks[cam_id] = 0
            task_id = self._progress.add_task(f"  cam {cam_id}", total=total_frames)
            self._tasks[cam_id] = task_id

    def on_frame(self, cam_id: int, frame_index: int, n_points: int) -> None:
        with self._lock:
            if cam_id in self._tasks:
                self._total_landmarks[cam_id] += n_points

                total_pts = self._total_landmarks[cam_id]
                pts_str = f"{total_pts / 1000:.1f}k" if total_pts >= 1000 else str(total_pts)
                suffix = f"  {pts_str} {self._unit}" if self._unit else ""

                self._progress.update(
                    self._tasks[cam_id],
                    completed=frame_index,
                    description=f"  cam {cam_id}{suffix}",
                )

    def on_video_complete(self, cam_id: int) -> None:
        with self._lock:
            if cam_id in self._tasks:
                task = self._progress.tasks[self._tasks[cam_id]]
                self._progress.update(self._tasks[cam_id], completed=task.total)


@contextmanager
def rich_download_progress(
    description: str,
    *,
    console: Console | None = None,
) -> Generator[Callable[[int, int], None], None, None]:
    """Context manager yielding a ``(bytes_downloaded, total_bytes)`` Rich progress callback."""
    cons = console or Console(stderr=True)
    if not cons.is_terminal:
        cons.print(f"  {description} ...")
        yield lambda _done, _total: None
        return

    with Progress(
        TextColumn("  [bold blue]{task.description}"),
        BarColumn(),
        DownloadColumn(),
        TransferSpeedColumn(),
        TimeRemainingColumn(),
        console=cons,
        transient=False,
    ) as progress:
        task_id = progress.add_task(description, total=None)

        def _update(bytes_downloaded: int, total_bytes: int) -> None:
            total = total_bytes if total_bytes > 0 else None
            progress.update(task_id, completed=bytes_downloaded, total=total)

        yield _update


@contextmanager
def rich_stage_spinner(
    initial_message: str,
    *,
    console: Console | None = None,
) -> Generator[Callable[[int, str], None], None, None]:
    """Context manager yielding a ``(pct, message)`` callback that drives a Rich spinner."""
    cons = console or Console(stderr=True)
    t0 = time.perf_counter()
    if not cons.is_terminal:
        last_msg = ""

        def _plain(_pct: int, msg: str) -> None:
            nonlocal last_msg
            if msg and msg != last_msg:
                last_msg = msg
                cons.print(f"  {msg} ...")

        yield _plain
        return

    with Progress(
        SpinnerColumn(),
        TextColumn("[bold blue]{task.description}"),
        TimeElapsedColumn(),
        console=cons,
        transient=True,
    ) as progress:
        task_id = progress.add_task(initial_message, total=None)

        def _update(_pct: int, msg: str) -> None:
            if msg:
                progress.update(task_id, description=msg)

        yield _update
        _ = t0


# --- Internal helpers ---


def _quality_badge(value: float, thresholds: list[tuple[float, str, str]]) -> str:
    """Return a Rich-markup colored badge based on value and thresholds.

    Args:
        value: The metric value to evaluate
        thresholds: List of (threshold, label, color) tuples, checked in order.
            The first threshold where value < threshold is used.
            The last entry is used as the fallback (>=).

    Example:
        _quality_badge(0.3, [(0.5, "EXCELLENT", "green"), (1.0, "GOOD", "yellow"), (float("inf"), "POOR", "red")])
        -> "[green]EXCELLENT[/green]"
    """
    for threshold, label, color in thresholds:
        if value < threshold:
            return f"[{color}]{label}[/{color}]"
    # Fallback to last entry
    _, label, color = thresholds[-1]
    return f"[{color}]{label}[/{color}]"


# --- Intrinsic Report ---

_RMSE_THRESHOLDS: list[tuple[float, str, str]] = [
    (0.5, "EXCELLENT", "green"),
    (1.0, "GOOD", "yellow"),
    (float("inf"), "POOR", "red"),
]

_COVERAGE_THRESHOLDS: list[tuple[float, str, str]] = [
    (0.60, "LOW", "red"),
    (0.80, "OK", "yellow"),
    (float("inf"), "GOOD", "green"),
]

_EDGE_COVERAGE_THRESHOLDS: list[tuple[float, str, str]] = [
    (0.50, "LOW", "red"),
    (0.75, "OK", "yellow"),
    (float("inf"), "GOOD", "green"),
]

_CORNER_COVERAGE_THRESHOLDS: list[tuple[float, str, str]] = [
    (0.25, "LOW", "red"),
    (0.50, "OK", "yellow"),
    (float("inf"), "GOOD", "green"),
]


def print_intrinsic_report(output: IntrinsicCalibrationOutput, *, console: Console | None = None) -> None:
    """Print intrinsic calibration quality report to terminal."""
    c = console or Console()
    report = output.report
    camera = output.camera

    c.print()
    c.print(f"[bold]Intrinsic Calibration — cam {camera.cam_id}[/bold]")
    c.print("─" * 40)

    # RMSE
    rmse_badge = _quality_badge(report.rmse, _RMSE_THRESHOLDS)
    c.print(f"  Reprojection RMSE:   {report.rmse:.3f} px    {rmse_badge}")
    c.print(f"  Frames used:         {report.frames_used}")
    c.print()

    # Coverage — _quality_badge thresholds check value < threshold.
    # For coverage (higher is better), thresholds are ordered so lower values
    # hit the "bad" buckets first:
    # e.g., coverage=0.88: 0.88 < 0.60? No. 0.88 < 0.80? No. 0.88 < inf? Yes -> GOOD. Correct.
    coverage_badge = _quality_badge(report.coverage_fraction, _COVERAGE_THRESHOLDS)
    edge_badge = _quality_badge(report.edge_coverage_fraction, _EDGE_COVERAGE_THRESHOLDS)
    corner_badge = _quality_badge(report.corner_coverage_fraction, _CORNER_COVERAGE_THRESHOLDS)

    c.print(f"  Coverage:            {report.coverage_fraction:.0%}          {coverage_badge}")
    c.print(f"  Edge coverage:       {report.edge_coverage_fraction:.0%}          {edge_badge}")
    c.print(f"  Corner coverage:     {report.corner_coverage_fraction:.0%}          {corner_badge}")

    if report.orientation_sufficient:
        orient_text = "[green]SUFFICIENT[/green]"
    else:
        orient_text = "[red]INSUFFICIENT[/red]"
    c.print(f"  Orientations:        {report.orientation_count}/8          {orient_text}")
    c.print()

    # Camera matrix
    if camera.matrix is not None:
        fx, fy = camera.matrix[0, 0], camera.matrix[1, 1]
        cx, cy = camera.matrix[0, 2], camera.matrix[1, 2]
        c.print("  Camera Matrix")
        c.print(f"    fx: {fx:.1f}    fy: {fy:.1f}")
        c.print(f"    cx: {cx:.1f}    cy: {cy:.1f}")
        c.print()

    # Distortion
    if camera.distortions is not None:
        coeffs = camera.distortions.ravel()
        if camera.fisheye:
            c.print("  Distortion (fisheye)")
            c.print(f"    k1: {coeffs[0]:.4f}   k2: {coeffs[1]:.4f}   k3: {coeffs[2]:.4f}   k4: {coeffs[3]:.4f}")
        else:
            c.print("  Distortion (standard)")
            c.print(f"    k1: {coeffs[0]:.4f}   k2: {coeffs[1]:.4f}   k3: {coeffs[4]:.4f}")
            c.print(f"    p1: {coeffs[2]:.4f}   p2: {coeffs[3]:.4f}")
    c.print()


# --- Extrinsic Report ---


def print_extrinsic_report(capture_volume: CaptureVolume, *, console: Console | None = None) -> None:
    """Print extrinsic calibration quality report to terminal."""
    import numpy as np

    c = console or Console()
    report = capture_volume.reprojection_report
    opt = capture_volume.optimization_status

    c.print()
    c.print("[bold]Extrinsic Calibration Report[/bold]")
    c.print("═" * 50)

    # Optimization section
    c.print()
    c.print("  [bold]Optimization[/bold]")
    if opt is not None:
        status_color = "green" if opt.converged else "red"
        status_text = "CONVERGED" if opt.converged else "NOT CONVERGED"
        c.print(f"    Status:          [{status_color}]{status_text}[/{status_color}] ({opt.termination_reason})")
        c.print(f"    Iterations:      {opt.iterations}")
        c.print(f"    Final cost:      {opt.final_cost:.6f}")
        if opt.k3_locked_cam_ids:
            cams_str = ", ".join(str(cid) for cid in sorted(opt.k3_locked_cam_ids))
            c.print(f"    Intrinsics lock: [yellow]cam {cams_str} locked (nonzero k3)[/yellow]")
        if opt.bounds_locked_cam_ids:
            cams_str = ", ".join(str(cid) for cid in sorted(opt.bounds_locked_cam_ids))
            c.print(f"    Intrinsics lock: [yellow]cam {cams_str} locked (k1/k2 outside bounds)[/yellow]")
    else:
        c.print("    Status:          [dim]not optimized[/dim]")

    # Reprojection error
    c.print()
    c.print("  [bold]Reprojection Error[/bold]")
    c.print(f"    Overall RMSE:    {report.overall_rmse:.3f} px")

    # Percentiles from raw euclidean errors
    errors = report.raw_errors["euclidean_error"].to_numpy()
    p50, p95, p975, p99 = np.percentile(errors, [50, 95, 97.5, 99])
    c.print(f"    Percentiles:     p50: {p50:.3f}  p95: {p95:.3f}  p97.5: {p975:.3f}  p99: {p99:.3f}")

    unmatched_pct = report.unmatched_rate * 100
    c.print(
        f"    Observations:    {report.n_observations_matched:,} matched / "
        f"{report.n_observations_total:,} total "
        f"({unmatched_pct:.1f}% unmatched)"
    )
    c.print(f"    3D Points:       {report.n_points:,}")

    # Per-camera breakdown table
    c.print()
    c.print("  [bold]Per-Camera Breakdown[/bold]")
    table = Table(box=box.SIMPLE_HEAD, padding=(0, 1))
    table.add_column("Camera", style="bold")
    table.add_column("Observations", justify="right")
    table.add_column("RMSE (px)", justify="right")

    for cam_id, cam_rmse in sorted(report.by_camera.items()):
        cam_obs = int((report.raw_errors["cam_id"] == cam_id).sum())
        table.add_row(f"cam {cam_id}", f"{cam_obs:,}", f"{cam_rmse:.3f}")

    c.print(table)

    # Scale accuracy (only if available)
    scale_report = capture_volume.compute_volumetric_scale_accuracy()
    if scale_report.frame_errors:
        c.print()
        c.print("  [bold]Scale Accuracy (post-alignment)[/bold]")

        # VolumetricScaleReport properties are already in mm
        pooled_rmse_mm = scale_report.pooled_rmse_mm
        median_mm = scale_report.median_rmse_mm
        worst_mm = scale_report.max_rmse_mm
        bias_mm = scale_report.mean_signed_error_mm

        c.print(f"    Pooled RMSE:     {pooled_rmse_mm:.2f} mm")
        c.print(f"    Median:          {median_mm:.2f} mm")
        c.print(f"    Worst frame:     {worst_mm:.2f} mm")

        bias_sign = "+" if bias_mm >= 0 else ""
        c.print(f"    Bias:            {bias_sign}{bias_mm:.2f} mm")
        c.print(f"    Frames sampled:  {scale_report.n_frames_sampled}")

    c.print()


# --- Camera Pair Coverage Grid ---


def print_camera_pair_coverage(
    image_points: ImagePoints,
    *,
    console: Console | None = None,
) -> None:
    """Print lower-triangle camera-pair grid showing shared time-aligned observations.

    Delegates computation to analyze_multi_camera_coverage() from the domain
    layer. This function is pure presentation -- no coverage math here.
    """
    from caliscope.core.coverage_analysis import (
        analyze_multi_camera_coverage,
        detect_structural_warnings,
        MARGINAL_OBSERVATION_THRESHOLD,
        WarningSeverity,
    )

    c = console or Console()

    report = analyze_multi_camera_coverage(image_points)
    matrix = report.pairwise_observations

    # Sorted cam_ids from the data (same order analyze_multi_camera_coverage uses internally)
    df = image_points.df
    cam_ids = sorted(df["cam_id"].unique().tolist()) if len(df) > 0 else []
    n = len(cam_ids)

    c.print()
    c.print("  [bold]Camera Pair Coverage (shared time-aligned observations)[/bold]")
    c.print()

    if n == 0:
        c.print("  [dim]No camera data.[/dim]")
        c.print()
        return

    # Column header width
    col_width = 7

    # Header row: "        cam 0   cam 1   cam 2   ..."  (skip last cam_id)
    header_indent = " " * (col_width + 2)
    header_parts = [f"{'cam ' + str(cam_ids[j]):>{col_width}}" for j in range(n - 1)]
    c.print(header_indent + "".join(header_parts))

    # Lower triangle rows: row i shows columns 0 .. i-1
    for i in range(1, n):
        row_label = f"  cam {cam_ids[i]}"
        row_label_padded = f"{row_label:<{col_width + 2}}"
        cells: list[str] = []
        for j in range(i):
            count = int(matrix[i, j])
            cell_str = f"{count:>{col_width}}"
            if count < MARGINAL_OBSERVATION_THRESHOLD:
                cells.append(f"[red]{cell_str}[/red]")
            else:
                cells.append(cell_str)
        c.print(row_label_padded + "".join(cells))

    c.print()

    # Structural warnings
    warnings = detect_structural_warnings(report, n_cameras=n)
    if not warnings:
        c.print("  All camera pairs have shared observations.")
    else:
        for warning in warnings:
            if warning.severity == WarningSeverity.CRITICAL:
                c.print(f"  [red]CRITICAL:[/red] {warning.message}")
            elif warning.severity == WarningSeverity.WARNING:
                c.print(f"  [yellow]WARNING:[/yellow] {warning.message}")
            else:
                c.print(f"  [dim]{warning.message}[/dim]")

    c.print()


# --- Coverage Grid (intrinsic, per-camera) ---


def print_coverage_grid(
    report: IntrinsicCalibrationReport,
    image_points: ImagePoints,
    cam_id: int,
    image_size: tuple[int, int],
    *,
    grid_size: int = 5,
    console: Console | None = None,
) -> None:
    """Print ASCII coverage grid showing corner distribution.

    Requires the original ImagePoints and camera metadata because
    IntrinsicCalibrationReport only stores the fraction, not the
    per-cell counts.
    """
    import numpy as np

    c = console or Console()
    width, height = image_size

    # Filter to selected frames and camera
    df = image_points.df
    mask = (df["cam_id"] == cam_id) & (df["sync_index"].isin(report.selected_frames))
    selected_df = df[mask]

    # Compute grid cell counts
    cell_width = width / grid_size
    cell_height = height / grid_size

    grid = np.zeros((grid_size, grid_size), dtype=int)
    for _, row in selected_df.iterrows():
        col_idx = min(int(row["img_loc_x"] / cell_width), grid_size - 1)
        row_idx = min(int(row["img_loc_y"] / cell_height), grid_size - 1)
        grid[row_idx, col_idx] += 1

    # Print grid as Rich table
    c.print()
    c.print(f"  Corner Distribution ({grid_size}x{grid_size} grid)")
    table = Table(box=box.HEAVY_EDGE, show_header=False, padding=(0, 0))
    for _ in range(grid_size):
        table.add_column(justify="right", width=5)

    for row in range(grid_size):
        cells = []
        for col in range(grid_size):
            count = grid[row, col]
            if count == 0:
                cells.append("[red]    0[/red]")
            else:
                cells.append(f"[green]{count:5d}[/green]")
        table.add_row(*cells)

    c.print(table)
    covered = int(np.count_nonzero(grid))
    total_cells = grid_size * grid_size
    c.print(f"  {covered} of {total_cells} cells covered ({covered / total_cells:.0%})")
    c.print()
