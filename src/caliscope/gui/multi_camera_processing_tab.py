"""Multi-Camera Processing tab for synchronized video 2D extraction.

Glue layer that connects MultiCameraProcessingPresenter to the View and Coordinator.
Handles presenter lifecycle and signal wiring.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QVBoxLayout, QWidget

from caliscope.gui.presenters.multi_camera_processing_presenter import (
    MultiCameraProcessingPresenter,
)
from caliscope.gui.views.multi_camera_processing_widget import MultiCameraProcessingWidget
from caliscope.gui.widgets.folder_link import FolderLink

if TYPE_CHECKING:
    from PySide6.QtGui import QCloseEvent

    from caliscope.workspace_coordinator import WorkspaceCoordinator

logger = logging.getLogger(__name__)


class MultiCameraProcessingTab(QWidget):
    """Tab container for multi-camera synchronized video processing.

    Creates and manages the presenter/view pair for extracting 2D landmarks
    from synchronized multi-camera video. On completion, persists ImagePoints
    via the coordinator.

    Lifecycle:
    - Presenter created on tab construction
    - Presenter configured with extrinsic recording dir and cameras
    - On processing complete: ImagePoints persisted, next tab enabled
    - cleanup() must be called before tab is destroyed
    """

    def __init__(self, coordinator: WorkspaceCoordinator) -> None:
        super().__init__()
        self.coordinator = coordinator
        self._presenter: MultiCameraProcessingPresenter | None = None
        self._widget: MultiCameraProcessingWidget | None = None

        self._setup_ui()

    def _setup_ui(self) -> None:
        """Build the UI and create presenter/widget pair."""
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)

        self._extrinsic_folder_link = FolderLink(
            "Open extrinsic video folder",
            self.coordinator.workspace_guide.extrinsic_folder(),
            unavailable_tooltip="Videos span multiple folders (configured via File -> Configure Paths...)",
        )
        layout.addWidget(self._extrinsic_folder_link, alignment=Qt.AlignmentFlag.AlignLeft)

        # Create presenter via coordinator factory
        self._presenter = self.coordinator.create_multi_camera_presenter()

        # Configure presenter with extrinsic video source and cameras
        self._presenter.set_extrinsic_source()
        self._presenter.set_cameras(self.coordinator.camera_array.cameras)

        # Create view
        self._widget = MultiCameraProcessingWidget(self._presenter)
        layout.addWidget(self._widget)

        # Wire presenter signals to coordinator
        self._connect_signals()
        self._refresh_from_workspace()

    def _connect_signals(self) -> None:
        """Wire presenter signals to coordinator persistence."""
        if self._presenter is None:
            return

        # Rotation persistence
        self._presenter.rotation_changed.connect(self.coordinator.persist_camera_rotation)

        # Target changes invalidate the tracker - need to hot-swap it
        self.coordinator.extrinsic_target_changed.connect(self._on_extrinsic_target_changed)

        # Cameras and videos can appear or disappear after this tab is built.
        self.coordinator.status_changed.connect(self._refresh_from_workspace)

    def _refresh_from_workspace(self) -> None:
        """Follow the workspace: push the current camera set, then re-read files."""
        self._extrinsic_folder_link.set_folder(
            self.coordinator.workspace_guide.extrinsic_folder(),
            unavailable_tooltip="Videos span multiple folders (configured via File -> Configure Paths...)",
        )
        if self._presenter is None:
            return

        cameras = self.coordinator.camera_array.cameras
        if set(cameras) != set(self._presenter.cameras):
            self._presenter.set_cameras(cameras)
        else:
            self._presenter.refresh_from_workspace()

    def _on_extrinsic_target_changed(self) -> None:
        """Update tracker when extrinsic target config changes.

        Instead of destroying/recreating the presenter (expensive, causes GUI freeze),
        we hot-swap the tracker reference. Results are cleared since point IDs change.
        """
        if self._presenter is None:
            return

        new_tracker = self.coordinator.create_extrinsic_tracker()
        self._presenter.update_tracker(new_tracker)
        logger.info("Updated tracker in multi-camera presenter")

    def cleanup(self) -> None:
        """Clean up presenter resources.

        Must be called before tab is destroyed. The parent (MainWidget) is
        responsible for calling this during reload_workspace or closeEvent.
        """
        if self._presenter is not None:
            # The coordinator outlives this tab; drop its connections so they
            # never fire into a discarded presenter.
            try:
                self.coordinator.status_changed.disconnect(self._refresh_from_workspace)
            except (RuntimeError, TypeError):
                pass
            try:
                self.coordinator.extrinsic_target_changed.disconnect(self._on_extrinsic_target_changed)
            except (RuntimeError, TypeError):
                pass
            logger.info("Cleaning up multi-camera processing presenter")
            self._presenter.cleanup()
            self._presenter = None

    def closeEvent(self, event: QCloseEvent) -> None:
        """Defensive cleanup on normal close."""
        self.cleanup()
        super().closeEvent(event)
