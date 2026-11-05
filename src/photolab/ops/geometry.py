from __future__ import annotations

import cv2
import numpy as np

from ..edit import Geometry


def apply_geometry(rgb: np.ndarray, geometry: Geometry) -> np.ndarray:
    if (
        geometry.crop is None
        and geometry.angle == 0
        and not geometry.flip_horizontal
        and not geometry.flip_vertical
    ):
        return rgb
    image = rgb
    if geometry.flip_horizontal:
        image = np.ascontiguousarray(image[:, ::-1])
    if geometry.flip_vertical:
        image = np.ascontiguousarray(image[::-1])
    if geometry.angle:
        height, width = image.shape[:2]
        matrix = cv2.getRotationMatrix2D(
            (width / 2.0 - 0.5, height / 2.0 - 0.5), geometry.angle, 1.0
        )
        image = cv2.warpAffine(
            image,
            matrix,
            (width, height),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )
    if geometry.crop is not None:
        height, width = image.shape[:2]
        left, top, right, bottom = geometry.crop
        x0 = max(0, min(width - 1, round(left * width)))
        x1 = max(x0 + 1, min(width, round(right * width)))
        y0 = max(0, min(height - 1, round(top * height)))
        y1 = max(y0 + 1, min(height, round(bottom * height)))
        image = image[y0:y1, x0:x1]
    return np.ascontiguousarray(image)
