"""Bounding box and overlay rendering helpers."""

import cv2
import numpy as np

from vision_app.schemas import Detection

# High-contrast BGR palette for crisp visual separation across object classes.
_PALETTE_BGR: list[tuple[int, int, int]] = [
    (82, 196, 255),   # Amber
    (129, 212, 82),   # Emerald
    (255, 165, 64),   # Sky Blue
    (178, 102, 255),  # Coral Pink
    (255, 128, 171),  # Lavender
    (92, 224, 216),   # Mint
    (71, 99, 255),    # Vermilion
    (235, 206, 135),  # Powder Blue
    (112, 255, 184),  # Neon Mint
    (255, 191, 105),  # Periwinkle
]


def color_for_class(class_id: int) -> tuple[int, int, int]:
    """Return a deterministic BGR color for a given class ID."""
    return _PALETTE_BGR[class_id % len(_PALETTE_BGR)]


def draw_detections(
    image_bgr: np.ndarray,
    detections: list[Detection],
    show_labels: bool = True,
    show_confidence: bool = True,
    thickness: int | None = None,
) -> np.ndarray:
    """Draw bounding boxes and readable labels onto a copy of ``image_bgr``."""
    canvas = image_bgr.copy()
    height, width = canvas.shape[:2]
    box_thickness = thickness or max(2, int(round(0.0025 * (height + width) / 2)))
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = max(0.45, min(0.85, box_thickness * 0.28))
    font_thickness = max(1, box_thickness - 1)

    for det in detections:
        x1 = max(0, min(width - 1, int(round(det.bbox.x1))))
        y1 = max(0, min(height - 1, int(round(det.bbox.y1))))
        x2 = max(0, min(width - 1, int(round(det.bbox.x2))))
        y2 = max(0, min(height - 1, int(round(det.bbox.y2))))
        if x2 <= x1 or y2 <= y1:
            continue

        color = color_for_class(det.class_id)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, box_thickness, lineType=cv2.LINE_AA)

        # Draw crisp corner accents for a modern HUD feel.
        corner_len = max(8, min(22, (x2 - x1) // 4, (y2 - y1) // 4))
        accent_thickness = box_thickness + 1
        for cx, cy, dx, dy in (
            (x1, y1, 1, 1),
            (x2, y1, -1, 1),
            (x1, y2, 1, -1),
            (x2, y2, -1, -1),
        ):
            cv2.line(canvas, (cx, cy), (cx + dx * corner_len, cy), color, accent_thickness)
            cv2.line(canvas, (cx, cy), (cx, cy + dy * corner_len), color, accent_thickness)

        if not show_labels:
            continue

        label = f"{det.class_name} {det.confidence:.0%}" if show_confidence else det.class_name
        (text_w, text_h), baseline = cv2.getTextSize(label, font, font_scale, font_thickness)
        pad_x, pad_y = 6, 4
        label_top = y1 - text_h - 2 * pad_y
        if label_top < 0:
            label_top = y1
        label_bottom = min(height - 1, label_top + text_h + 2 * pad_y)
        label_right = min(width - 1, x1 + text_w + 2 * pad_x)

        cv2.rectangle(canvas, (x1, label_top), (label_right, label_bottom), color, cv2.FILLED)

        # Pick dark or light text based on perceived luminance of background color.
        luminance = 0.114 * color[0] + 0.587 * color[1] + 0.299 * color[2]
        text_color = (16, 18, 24) if luminance > 135 else (248, 250, 252)
        text_y = min(height - 2, label_bottom - pad_y - baseline // 2)
        cv2.putText(
            canvas,
            label,
            (x1 + pad_x, text_y),
            font,
            font_scale,
            text_color,
            font_thickness,
            lineType=cv2.LINE_AA,
        )

    return canvas
