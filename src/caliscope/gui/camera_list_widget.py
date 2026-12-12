"""Camera list widget with calibration status indicators.

Displays a list of cameras with visual feedback on their calibration state:
- Green dot + RMSE for calibrated cameras
- Hollow circle for uncalibrated cameras

Uses both icons and color for accessibility (not color-alone).
"""

import logging
from collections.abc import Collection

from PySide6.QtCore import Qt, Signal, Slot
from PySide6.QtGui import QBrush, QColor
from PySide6.QtWidgets import QListWidget, QListWidgetItem

from caliscope.cameras.camera_array import CameraArray
from caliscope.gui.theme import ThemeTokens, current_tokens, get_theme_manager

logger = logging.getLogger(__name__)

_CALIBRATED_ROLE = Qt.ItemDataRole.UserRole + 1


class CameraListWidget(QListWidget):
    """Sidebar list showing cameras with calibration status indicators.

    Emits camera_selected(cam_id) when the user selects a different camera.
    """

    camera_selected = Signal(int)  # cam_id

    def __init__(
        self,
        camera_array: CameraArray,
        visible_cam_ids: Collection[int] | None = None,
    ) -> None:
        super().__init__()
        self._camera_array = camera_array
        self._visible_cam_ids = set(visible_cam_ids) if visible_cam_ids is not None else None
        self._cam_id_to_row: dict[int, int] = {}

        # Style for comfortable row height; selection highlight follows Fusion QPalette
        self.setStyleSheet("""
            QListWidget::item {
                padding: 8px 12px;
                min-height: 24px;
            }
        """)

        self._populate_list()
        self.currentRowChanged.connect(self._on_row_changed)
        theme_manager = get_theme_manager()
        if theme_manager is not None:
            theme_manager.theme_changed.connect(self._on_theme_changed)

    def _populate_list(self) -> None:
        """Build list items from camera array."""
        self.clear()
        self._cam_id_to_row.clear()
        tokens = current_tokens()

        for cam_id, camera in sorted(self._camera_array.cameras.items()):
            if self._visible_cam_ids is not None and cam_id not in self._visible_cam_ids:
                continue
            row = self.count()
            self._cam_id_to_row[cam_id] = row
            item = QListWidgetItem()
            item.setData(Qt.ItemDataRole.UserRole, cam_id)

            is_calibrated = camera.matrix is not None and camera.distortions is not None
            item.setData(_CALIBRATED_ROLE, is_calibrated)

            if is_calibrated:
                # Calibrated: filled circle + success text + optional RMSE
                if camera.error is not None:
                    text = f"\u25cf Cam {cam_id} \u2014 {camera.error:.2f}px"
                else:
                    text = f"\u25cf Cam {cam_id}"
                item.setForeground(QBrush(QColor(tokens.success)))
            else:
                # Not calibrated: hollow circle + error text
                text = f"\u25cb Cam {cam_id}"
                item.setForeground(QBrush(QColor(tokens.error)))

            item.setText(text)
            self.addItem(item)

    @Slot(object)
    def _on_theme_changed(self, tokens: ThemeTokens) -> None:
        """Update item foreground brushes in place without rebuilding the list."""
        for row in range(self.count()):
            item = self.item(row)
            if item is None:
                continue
            is_calibrated = bool(item.data(_CALIBRATED_ROLE))
            color = tokens.success if is_calibrated else tokens.error
            item.setForeground(QBrush(QColor(color)))

    def _on_row_changed(self, row: int) -> None:
        """Handle selection change and emit camera_selected signal."""
        if row < 0:
            return  # No selection

        item = self.item(row)
        if item is not None:
            cam_id = item.data(Qt.ItemDataRole.UserRole)
            logger.info(f"Camera selected: cam_id {cam_id}")
            self.camera_selected.emit(cam_id)

    def refresh(
        self,
        camera_array: CameraArray,
        visible_cam_ids: Collection[int] | None = None,
    ) -> None:
        """Refresh the list with updated camera array data.

        Preserves current selection if possible. Blocks signals during restore
        to prevent re-triggering camera_selected (which would destroy the
        current presenter).
        """
        current_item = self.currentItem()
        current_cam_id = current_item.data(Qt.ItemDataRole.UserRole) if current_item else None

        self._camera_array = camera_array
        self._visible_cam_ids = set(visible_cam_ids) if visible_cam_ids is not None else None
        self._populate_list()

        # Restore selection with signals blocked - we're just updating the
        # visual state, not selecting a different camera
        if current_cam_id is not None and current_cam_id in self._cam_id_to_row:
            self.blockSignals(True)
            try:
                self.setCurrentRow(self._cam_id_to_row[current_cam_id])
            finally:
                self.blockSignals(False)
