from __future__ import annotations

import faulthandler
import getpass
import os
import sys
import tempfile
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import argparse

# Write faulthandler trace to a per-user file that survives a segfault
# (pipe buffers don't flush on SIGSEGV). Tolerate read-only or shared-dir failures.
try:
    _uid_tag = str(os.getuid()) if hasattr(os, "getuid") else getpass.getuser()
    _faulthandler_file = open(  # noqa: SIM115
        os.path.join(tempfile.gettempdir(), f"caliscope_faulthandler_{_uid_tag}.log"), "w"
    )
    faulthandler.enable(file=_faulthandler_file, all_threads=True)
except OSError:
    pass

from caliscope import MODELS_DIR  # noqa: E402


def _build_parser() -> argparse.ArgumentParser:
    import argparse

    parser = argparse.ArgumentParser(
        prog="caliscope",
        description="Multicamera calibration for 3D motion capture.",
        epilog="Subcommands:\n  caliscope demo [options]   Run the pose-based Pose2Sim demo in a browser viewer.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--workspace", type=str, help="Path to workspace directory to open on launch")
    return parser


def CLI_parser() -> None:
    if sys.argv[1:2] == ["demo"]:
        from caliscope.demo.pose2sim import main as run_demo

        run_demo(sys.argv[2:])
        return

    if any(arg in ("-h", "--help") for arg in sys.argv[1:]):
        _build_parser().parse_args(sys.argv[1:])
        return

    # Qt env vars must be set before any Qt imports
    os.environ.setdefault("QT_API", "pyside6")

    try:
        import PySide6
    except ImportError:
        print(
            "The caliscope GUI requires additional dependencies.\nInstall with: pip install caliscope[gui]",
            file=sys.stderr,
        )
        sys.exit(1)

    # pyside6-essentials compatibility: qtpy needs PySide6.__version__ which essentials doesn't provide
    # PySide6.QtCore.__version__ exists at runtime (C++ binding) but PySide6's type stubs omit it.
    from PySide6.QtCore import __version__ as _qt_version  # type: ignore[attr-defined]

    PySide6.__version__ = _qt_version

    from caliscope.gui.main_widget import launch_main
    from caliscope.logger import setup_logging
    from caliscope.startup import initialize_app
    from caliscope.trackers import tracker_registry

    setup_logging()
    initialize_app()

    tracker_registry.scan_onnx_models(MODELS_DIR)

    parser = _build_parser()
    args, remaining = parser.parse_known_args()
    sys.argv = [sys.argv[0], *remaining]

    launch_main(workspace=args.workspace)


if __name__ == "__main__":
    CLI_parser()
