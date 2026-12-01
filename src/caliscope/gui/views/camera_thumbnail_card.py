"""Thumbnail display with rotation control for a single camera.

Displays a camera's thumbnail image with a rotation button. Emits signals
for rotation requests — does not interact with presenter directly.
"""

from typing import TYPE_CHECKING

import cv2
from PySide6.QtCore import QSize, Qt, Signal, Slot
from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QSizePolicy,
    QToolButton,
    QVBoxLayout,
    QWidget,
)
from numpy.typing import NDArray

from caliscope.gui.icons import load_tinted_icon
from caliscope.gui.theme import Style, ThemeTokens, apply_style, current_tokens, get_theme_manager
from caliscope.gui.utils.frame_display import cv2_to_qlabel
from caliscope.trackers.helper import apply_rotation

if TYPE_CHECKING:
    from caliscope.packets import PointPacket


class CameraThumbnailCard(QFrame):
    """Card displaying camera thumbnail with rotation controls.

    Signals:
        rotate_requested: Emitted when user clicks rotate.
            Payload is (cam_id, direction) where direction is +1 (CW) or -1 (CCW).
    """

    rotate_requested = Signal(int, int)  # (cam_id, direction)

    THUMBNAIL_SIZE = 280  # pixels (larger for better visibility)
    ICON_SIZE = 16  # pixels for rotation button icons
    BUTTON_SIZE = 32  # pixels for rotation button clickable area

    def __init__(self, cam_id: int, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName(f"cameraCard{cam_id}")
        self._cam_id = cam_id
        self._rotation_count = 0

        self._setup_ui()
        theme_manager = get_theme_manager()
        if theme_manager is not None:
            theme_manager.theme_changed.connect(self._on_theme_changed)

    def _setup_ui(self) -> None:
        """Build the card layout."""
        self.setFrameStyle(QFrame.Shape.StyledPanel | QFrame.Shadow.Raised)
        # Prevent vertical stretching - card should be as compact as possible
        self.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Maximum)
        layout = QVBoxLayout(self)

        # Camera ID label
        self._cam_id_label = QLabel(f"Cam {self._cam_id}")
        self._cam_id_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(self._cam_id_label)

        # Thumbnail display
        self._thumbnail_label = QLabel()
        self._thumbnail_label.setObjectName("thumbnailLabel")
        self._thumbnail_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._thumbnail_label.setMinimumSize(self.THUMBNAIL_SIZE, self.THUMBNAIL_SIZE)
        apply_style(self._thumbnail_label, Style.MEDIA_SURFACE)
        layout.addWidget(self._thumbnail_label)

        # Compact rotation controls with icons
        rotation_row = QHBoxLayout()
        rotation_row.setContentsMargins(0, 8, 0, 0)
        rotation_row.addStretch()

        self._rotate_left_btn = QToolButton()
        self._rotate_left_btn.setIconSize(QSize(self.ICON_SIZE, self.ICON_SIZE))
        self._rotate_left_btn.setToolTip("Rotate counter-clockwise")
        self._rotate_left_btn.setFixedSize(self.BUTTON_SIZE, self.BUTTON_SIZE)
        apply_style(self._rotate_left_btn, Style.ROTATION_BUTTON)
        self._rotate_left_btn.clicked.connect(lambda: self._on_rotate_clicked(-1))
        rotation_row.addWidget(self._rotate_left_btn)

        rotation_row.addSpacing(8)  # Gap between buttons

        self._rotate_right_btn = QToolButton()
        self._rotate_right_btn.setIconSize(QSize(self.ICON_SIZE, self.ICON_SIZE))
        self._rotate_right_btn.setToolTip("Rotate clockwise")
        self._rotate_right_btn.setFixedSize(self.BUTTON_SIZE, self.BUTTON_SIZE)
        apply_style(self._rotate_right_btn, Style.ROTATION_BUTTON)
        self._rotate_right_btn.clicked.connect(lambda: self._on_rotate_clicked(+1))
        rotation_row.addWidget(self._rotate_right_btn)

        self._apply_icons(current_tokens())

        rotation_row.addStretch()
        layout.addLayout(rotation_row)

    def _apply_icons(self, tokens: ThemeTokens) -> None:
        """Render rotation button icons tinted for the active theme."""
        self._rotate_left_btn.setIcon(
            load_tinted_icon(
                "rotate-camera-left.svg",
                tokens.text_primary,
                size=self.ICON_SIZE,
                disabled_color=tokens.text_disabled,
            )
        )
        self._rotate_right_btn.setIcon(
            load_tinted_icon(
                "rotate-camera-right.svg",
                tokens.text_primary,
                size=self.ICON_SIZE,
                disabled_color=tokens.text_disabled,
            )
        )

    @Slot(object)
    def _on_theme_changed(self, tokens: ThemeTokens) -> None:
        """Re-tint rotation icons when theme changes."""
        self._apply_icons(tokens)

    @property
    def cam_id(self) -> int:
        """Camera cam_id for this card."""
        return self._cam_id

    # Landmark overlay styling
    LANDMARK_COLOR = (0, 0, 255)  # Red (BGR for OpenCV)
    LANDMARK_SCALE = 0.012  # Radius as fraction of frame's smaller dimension

    def set_thumbnail(
        self,
        frame: NDArray,
        rotation_count: int = 0,
        points: "PointPacket | None" = None,
    ) -> None:
        """Update the displayed thumbnail.

        Args:
            frame: BGR image from camera
            rotation_count: Current rotation (0-3) to apply for display
            points: Optional tracked landmarks to overlay as red dots
        """
        self._rotation_count = rotation_count

        # Draw landmark overlay BEFORE rotation - points are in original frame coordinates
        if points is not None:
            frame = self._draw_landmarks(frame, points)

        # Apply rotation for display (after drawing, so dots rotate with the image)
        rotated = apply_rotation(frame, rotation_count)

        # Convert to QPixmap and scale
        image = cv2_to_qlabel(rotated)
        pixmap = QPixmap.fromImage(image)
        pixmap = pixmap.scaled(
            self.THUMBNAIL_SIZE,
            self.THUMBNAIL_SIZE,
            Qt.AspectRatioMode.KeepAspectRatio,
        )
        self._thumbnail_label.setPixmap(pixmap)

    def set_missing_video(self) -> None:
        """Show that the camera's video file is absent instead of a stale frame."""
        self._thumbnail_label.clear()
        self._thumbnail_label.setText(f"No video file for cam_{self._cam_id}")

    def _draw_landmarks(self, frame: NDArray, points: "PointPacket") -> NDArray:
        """Draw tracked landmarks as red dots on frame.

        Points from trackers are in original (unrotated) image coordinates.
        This method must be called BEFORE apply_rotation() so that the dots
        rotate together with the image content.

        Radius scales with frame size so dots remain visible after thumbnail scaling.
        """
        if len(points.keypoint_id) == 0:
            return frame

        # Scale radius with frame size (use smaller dimension for consistency)
        h, w = frame.shape[:2]
        radius = max(3, int(min(h, w) * self.LANDMARK_SCALE))

        result = frame.copy()
        if result.ndim == 2:
            result = cv2.cvtColor(result, cv2.COLOR_GRAY2BGR)
        for x, y in points.img_loc:
            cv2.circle(result, (int(x), int(y)), radius, self.LANDMARK_COLOR, -1)

        return result

    def set_enabled(self, enabled: bool) -> None:
        """Enable or disable the rotation buttons."""
        self._rotate_left_btn.setEnabled(enabled)
        self._rotate_right_btn.setEnabled(enabled)

    def _on_rotate_clicked(self, direction: int) -> None:
        """Handle rotate button click.

        Args:
            direction: +1 for clockwise, -1 for counter-clockwise
        """
        self.rotate_requested.emit(self._cam_id, direction)
