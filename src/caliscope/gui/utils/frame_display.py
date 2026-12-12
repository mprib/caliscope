"""Convert OpenCV frames for display in Qt widgets."""

from typing import cast

import cv2
import numpy as np
from numpy.typing import NDArray
from PySide6.QtGui import QImage


def resize_to_square(frame: NDArray[np.uint8]) -> NDArray[np.uint8]:
    height = frame.shape[0]
    width = frame.shape[1]

    padded_size = max(height, width)

    height_pad = int((padded_size - height) / 2)
    width_pad = int((padded_size - width) / 2)
    pad_color = [0, 0, 0]
    # pad_color = [100, 100, 100]

    padded = cv2.copyMakeBorder(
        frame,
        height_pad,
        height_pad,
        width_pad,
        width_pad,
        cv2.BORDER_CONSTANT,
        value=pad_color,
    )

    return cast(NDArray[np.uint8], padded)


def cv2_to_qlabel(frame: NDArray[np.uint8]) -> QImage:
    if frame.ndim == 2:
        image = cv2.cvtColor(frame, cv2.COLOR_GRAY2RGB)
    else:
        image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    qt_frame = QImage(
        image.data,
        image.shape[1],
        image.shape[0],
        image.strides[0],  # bytes per line - required for non-contiguous arrays
        QImage.Format.Format_RGB888,
    )
    return qt_frame
