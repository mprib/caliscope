"""Container that wraps ReconstructionWidget with its presenter.

Glue layer: the Tab creates its presenter through the coordinator factory,
forwards coordinator signals to the presenter, and owns their lifecycle.

Call site responsibility (e.g., MainWidget):
    tab = ReconstructionTab(coordinator)
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

from PySide6.QtWidgets import QVBoxLayout, QWidget

from caliscope.gui.views.reconstruction_widget import ReconstructionWidget

if TYPE_CHECKING:
    from PySide6.QtGui import QCloseEvent

    from caliscope.workspace_coordinator import WorkspaceCoordinator

logger = logging.getLogger(__name__)


class ReconstructionTab(QWidget):
    """Container for ReconstructionWidget.

    Tab owns presenter lifecycle - cleanup must be called before destruction.
    """

    def __init__(
        self,
        coordinator: WorkspaceCoordinator,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._coordinator = coordinator
        self._cleaned_up = False
        self._presenter = coordinator.create_reconstruction_presenter()
        self._widget = ReconstructionWidget(self._presenter)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self._widget)

        self._connect_signals()

        logger.info("ReconstructionTab created")

    def _connect_signals(self) -> None:
        """Wire coordinator signals to this tab."""
        self._coordinator.recording_sessions_changed.connect(self._on_recording_sessions_changed)
        self._coordinator.recording_session_changed.connect(self._on_recording_session_changed)
        self._coordinator.calibration_changed.connect(self._on_calibration_changed)
        self._coordinator.camera_rotation_changed.connect(self._on_camera_rotation_changed)

    def _on_recording_sessions_changed(self) -> None:
        """Reconcile recording sessions after the session list or recordings root changes."""
        self._presenter.refresh_recording_sessions()

    def _on_recording_session_changed(self, session_name: str) -> None:
        """Recheck only the selected recording after its videos or timestamps change."""
        self._presenter.refresh_recording_session(session_name)

    def _on_calibration_changed(self) -> None:
        """Rebuild visualization against the recalibrated camera array."""
        self._presenter.refresh_camera_array(self._coordinator.camera_array)

    def _on_camera_rotation_changed(self, cam_id: int, rotation_count: int) -> None:
        """Update detection rotation without triggering a 3D scene rebuild."""
        self._presenter.update_camera_rotation(cam_id, rotation_count)

    def cleanup(self) -> None:
        """Clean up resources - call before destruction."""
        if self._cleaned_up:
            return
        self._cleaned_up = True
        try:
            self._coordinator.recording_sessions_changed.disconnect(self._on_recording_sessions_changed)
        except (RuntimeError, TypeError):
            pass
        try:
            self._coordinator.recording_session_changed.disconnect(self._on_recording_session_changed)
        except (RuntimeError, TypeError):
            pass
        try:
            self._coordinator.calibration_changed.disconnect(self._on_calibration_changed)
        except (RuntimeError, TypeError):
            pass
        try:
            self._coordinator.camera_rotation_changed.disconnect(self._on_camera_rotation_changed)
        except (RuntimeError, TypeError):
            pass
        self._widget.cleanup()
        self._presenter.cleanup()
        logger.info("ReconstructionTab cleaned up")

    def closeEvent(self, event: QCloseEvent) -> None:
        """Defensive cleanup if explicit cleanup wasn't called."""
        self.cleanup()
        super().closeEvent(event)
