"""Unit tests for YOLO preprocessing, ONNX postprocessing, and drawing utilities."""

from __future__ import annotations

import numpy as np
import pytest

from vision_app.detector import create_detector, letterbox, postprocess_yolo_output
from vision_app.drawing import draw_detections
from vision_app.schemas import BoundingBox, Detection


def test_letterbox_preserves_aspect_ratio() -> None:
    img = np.zeros((320, 640, 3), dtype=np.uint8)
    padded, scale, (dw, dh) = letterbox(img, new_shape=(640, 640))

    assert padded.shape == (640, 640, 3)
    assert scale == pytest.approx(1.0)
    assert dw == pytest.approx(0.0)
    assert dh == pytest.approx(160.0)


def test_postprocess_yolo_output_filters_nms_and_classes() -> None:
    # 3 classes -> shape (1, 7, 4): [cx, cy, w, h, cls0, cls1, cls2]
    raw = np.zeros((1, 7, 4), dtype=np.float32)

    # Anchor 0: strong class 0 box at center (320, 320), size (100, 80)
    raw[0, :, 0] = [320.0, 320.0, 100.0, 80.0, 0.92, 0.05, 0.01]
    # Anchor 1: overlapping weaker class 0 box (should be suppressed by NMS)
    raw[0, :, 1] = [324.0, 322.0, 98.0, 80.0, 0.71, 0.04, 0.02]
    # Anchor 2: strong class 2 box elsewhere
    raw[0, :, 2] = [100.0, 100.0, 40.0, 40.0, 0.02, 0.03, 0.85]
    # Anchor 3: below confidence threshold
    raw[0, :, 3] = [200.0, 200.0, 50.0, 50.0, 0.10, 0.15, 0.12]

    names = {0: "circle", 1: "square", 2: "triangle"}
    dets = postprocess_yolo_output(
        raw_output=raw,
        orig_shape=(640, 640),
        scale=1.0,
        pad=(0.0, 0.0),
        class_names=names,
        conf_threshold=0.35,
        iou_threshold=0.45,
    )

    assert len(dets) == 2
    assert dets[0].class_name == "circle"
    assert dets[0].confidence == pytest.approx(0.92, abs=1e-3)
    assert dets[0].bbox.x1 == pytest.approx(270.0)
    assert dets[1].class_name == "triangle"

    filtered = postprocess_yolo_output(
        raw_output=raw,
        orig_shape=(640, 640),
        scale=1.0,
        pad=(0.0, 0.0),
        class_names=names,
        conf_threshold=0.35,
        iou_threshold=0.45,
        classes=[2],
    )
    assert len(filtered) == 1
    assert filtered[0].class_id == 2


def test_draw_detections_does_not_mutate_input() -> None:
    original = np.zeros((240, 320, 3), dtype=np.uint8)
    snapshot = original.copy()
    detections = [
        Detection(
            class_id=0,
            class_name="person",
            confidence=0.88,
            bbox=BoundingBox(x1=20, y1=30, x2=140, y2=200),
        )
    ]

    annotated = draw_detections(original, detections)
    assert np.array_equal(original, snapshot)
    assert not np.array_equal(annotated, original)


def test_create_detector_rejects_unknown_backend() -> None:
    with pytest.raises(ValueError, match="Unsupported backend"):
        create_detector("yolo11n.pt", backend="tensorrt_unknown")
