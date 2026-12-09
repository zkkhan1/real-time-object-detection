"""Unified object detection engine supporting Ultralytics (.pt/.onnx) and pure ONNX Runtime."""

from __future__ import annotations

import ast
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from vision_app.schemas import BoundingBox, Detection

COCO_80_CLASSES: dict[int, str] = {
    0: "person",
    1: "bicycle",
    2: "car",
    3: "motorcycle",
    4: "airplane",
    5: "bus",
    6: "train",
    7: "truck",
    8: "boat",
    9: "traffic light",
    10: "fire hydrant",
    11: "stop sign",
    12: "parking meter",
    13: "bench",
    14: "bird",
    15: "cat",
    16: "dog",
    17: "horse",
    18: "sheep",
    19: "cow",
    20: "elephant",
    21: "bear",
    22: "zebra",
    23: "giraffe",
    24: "backpack",
    25: "umbrella",
    26: "handbag",
    27: "tie",
    28: "suitcase",
    29: "frisbee",
    30: "skis",
    31: "snowboard",
    32: "sports ball",
    33: "kite",
    34: "baseball bat",
    35: "baseball glove",
    36: "skateboard",
    37: "surfboard",
    38: "tennis racket",
    39: "bottle",
    40: "wine glass",
    41: "cup",
    42: "fork",
    43: "knife",
    44: "spoon",
    45: "bowl",
    46: "banana",
    47: "apple",
    48: "sandwich",
    49: "orange",
    50: "broccoli",
    51: "carrot",
    52: "hot dog",
    53: "pizza",
    54: "donut",
    55: "cake",
    56: "chair",
    57: "couch",
    58: "potted plant",
    59: "bed",
    60: "dining table",
    61: "toilet",
    62: "tv",
    63: "laptop",
    64: "mouse",
    65: "remote",
    66: "keyboard",
    67: "cell phone",
    68: "microwave",
    69: "oven",
    70: "toaster",
    71: "sink",
    72: "refrigerator",
    73: "book",
    74: "clock",
    75: "vase",
    76: "scissors",
    77: "teddy bear",
    78: "hair drier",
    79: "toothbrush",
}


@dataclass(slots=True)
class DetectionResult:
    """Internal result returned by a detector backend."""

    detections: list[Detection]
    inference_ms: float
    image_width: int
    image_height: int


def letterbox(
    image_bgr: np.ndarray,
    new_shape: tuple[int, int] = (640, 640),
    color: tuple[int, int, int] = (114, 114, 114),
) -> tuple[np.ndarray, float, tuple[float, float]]:
    """Resize and pad an image while preserving aspect ratio (YOLO standard letterbox)."""
    orig_h, orig_w = image_bgr.shape[:2]
    target_h, target_w = new_shape

    scale = min(target_h / orig_h, target_w / orig_w)
    unpad_w = int(round(orig_w * scale))
    unpad_h = int(round(orig_h * scale))

    dw = (target_w - unpad_w) / 2.0
    dh = (target_h - unpad_h) / 2.0

    if (orig_w, orig_h) != (unpad_w, unpad_h):
        resized = cv2.resize(image_bgr, (unpad_w, unpad_h), interpolation=cv2.INTER_LINEAR)
    else:
        resized = image_bgr

    top = int(round(dh - 0.1))
    bottom = int(round(dh + 0.1))
    left = int(round(dw - 0.1))
    right = int(round(dw + 0.1))

    padded = cv2.copyMakeBorder(resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color)
    return padded, scale, (dw, dh)


def postprocess_yolo_output(
    raw_output: np.ndarray,
    orig_shape: tuple[int, int],
    scale: float,
    pad: tuple[float, float],
    class_names: dict[int, str],
    conf_threshold: float = 0.35,
    iou_threshold: float = 0.45,
    classes: list[int] | None = None,
) -> list[Detection]:
    """Decode raw YOLOv8/YOLO11 tensor output into filtered ``Detection`` objects."""
    preds = np.squeeze(raw_output)
    if preds.ndim != 2:
        raise ValueError(f"Expected 2D squeezed YOLO output, got shape {preds.shape}")

    # Ultralytics ONNX exports (4 + num_classes, num_anchors); transpose to (num_anchors, 4 + C).
    expected_cols = 4 + len(class_names) if class_names else None
    if (
        expected_cols is not None
        and preds.shape[0] == expected_cols
        and preds.shape[1] != expected_cols
    ):
        preds = preds.T
    elif preds.shape[0] < preds.shape[1]:
        preds = preds.T

    if preds.shape[1] <= 4:
        return []

    boxes_xywh = preds[:, :4]
    class_scores = preds[:, 4:]

    class_ids = np.argmax(class_scores, axis=1)
    scores = class_scores[np.arange(len(class_ids)), class_ids]

    mask = scores >= conf_threshold
    if classes:
        allowed = np.isin(class_ids, classes)
        mask = mask & allowed

    if not np.any(mask):
        return []

    boxes_xywh = boxes_xywh[mask]
    scores = scores[mask]
    class_ids = class_ids[mask]

    dw, dh = pad
    orig_h, orig_w = orig_shape

    # Convert center (cx, cy, w, h) in letterbox coords -> (x1, y1, x2, y2) in image coords.
    cx = (boxes_xywh[:, 0] - dw) / scale
    cy = (boxes_xywh[:, 1] - dh) / scale
    w = boxes_xywh[:, 2] / scale
    h = boxes_xywh[:, 3] / scale

    x1 = np.clip(cx - w / 2.0, 0.0, float(orig_w))
    y1 = np.clip(cy - h / 2.0, 0.0, float(orig_h))
    x2 = np.clip(cx + w / 2.0, 0.0, float(orig_w))
    y2 = np.clip(cy + h / 2.0, 0.0, float(orig_h))

    nms_boxes = np.stack([x1, y1, np.maximum(0.0, x2 - x1), np.maximum(0.0, y2 - y1)], axis=1)
    indices = cv2.dnn.NMSBoxes(
        bboxes=nms_boxes.tolist(),
        scores=scores.tolist(),
        score_threshold=conf_threshold,
        nms_threshold=iou_threshold,
    )

    if len(indices) == 0:
        return []

    flat_indices = np.array(indices).flatten().tolist()
    detections: list[Detection] = []
    for idx in flat_indices:
        cls_id = int(class_ids[idx])
        detections.append(
            Detection(
                class_id=cls_id,
                class_name=class_names.get(cls_id, f"class_{cls_id}"),
                confidence=round(float(scores[idx]), 4),
                bbox=BoundingBox(
                    x1=round(float(x1[idx]), 2),
                    y1=round(float(y1[idx]), 2),
                    x2=round(float(x2[idx]), 2),
                    y2=round(float(y2[idx]), 2),
                ),
            )
        )

    detections.sort(key=lambda d: d.confidence, reverse=True)
    return detections


class BaseDetector(ABC):
    """Abstract detector interface used by REST, WebSocket, and evaluation scripts."""

    model_name: str
    backend_name: str
    device_name: str
    class_names: dict[int, str]

    @abstractmethod
    def predict(
        self,
        image_bgr: np.ndarray,
        conf: float = 0.35,
        iou: float = 0.45,
        classes: list[int] | None = None,
    ) -> DetectionResult:
        """Run object detection on a single BGR image."""


class UltralyticsDetector(BaseDetector):
    """Detector backed by Ultralytics YOLO (.pt, .onnx, TorchScript, etc.)."""

    def __init__(self, model_path: str, imgsz: int = 640) -> None:
        from ultralytics import YOLO

        self.model_path = model_path
        self.model_name = Path(model_path).name
        self.backend_name = "ultralytics"
        self.imgsz = imgsz
        self._model = YOLO(model_path)

        # Determine active compute device cleanly without hardcoding CUDA.
        device = "cpu"
        try:
            import torch

            if torch.cuda.is_available():
                device = "cuda:0"
        except Exception:
            device = "cpu"
        self.device_name = device

        raw_names = getattr(self._model, "names", None) or COCO_80_CLASSES
        self.class_names = {int(k): str(v) for k, v in raw_names.items()}

    def predict(
        self,
        image_bgr: np.ndarray,
        conf: float = 0.35,
        iou: float = 0.45,
        classes: list[int] | None = None,
    ) -> DetectionResult:
        height, width = image_bgr.shape[:2]
        start = time.perf_counter()
        results = self._model.predict(
            source=image_bgr,
            conf=conf,
            iou=iou,
            classes=classes if classes else None,
            imgsz=self.imgsz,
            device=self.device_name if self.model_path.endswith(".pt") else None,
            verbose=False,
        )
        elapsed_ms = (time.perf_counter() - start) * 1000.0

        detections: list[Detection] = []
        if results and results[0].boxes is not None:
            boxes = results[0].boxes
            xyxy_arr = boxes.xyxy.cpu().numpy()
            conf_arr = boxes.conf.cpu().numpy()
            cls_arr = boxes.cls.cpu().numpy().astype(int)

            for xyxy, score, cls_id in zip(xyxy_arr, conf_arr, cls_arr, strict=True):
                cid = int(cls_id)
                detections.append(
                    Detection(
                        class_id=cid,
                        class_name=self.class_names.get(cid, f"class_{cid}"),
                        confidence=round(float(score), 4),
                        bbox=BoundingBox(
                            x1=round(float(xyxy[0]), 2),
                            y1=round(float(xyxy[1]), 2),
                            x2=round(float(xyxy[2]), 2),
                            y2=round(float(xyxy[3]), 2),
                        ),
                    )
                )

        detections.sort(key=lambda d: d.confidence, reverse=True)
        return DetectionResult(
            detections=detections,
            inference_ms=round(elapsed_ms, 2),
            image_width=width,
            image_height=height,
        )


class OnnxRuntimeDetector(BaseDetector):
    """Lightweight ONNX Runtime detector (no PyTorch required at serving time)."""

    def __init__(
        self,
        model_path: str,
        imgsz: int = 640,
        class_names: dict[int, str] | None = None,
    ) -> None:
        import onnxruntime as ort

        self.model_path = model_path
        self.model_name = Path(model_path).name
        self.backend_name = "onnxruntime"

        available_providers = ort.get_available_providers()
        providers = [
            p for p in ("CUDAExecutionProvider", "CPUExecutionProvider") if p in available_providers
        ] or ["CPUExecutionProvider"]
        self._session = ort.InferenceSession(model_path, providers=providers)
        active = self._session.get_providers()
        self.device_name = "cuda" if active and active[0] == "CUDAExecutionProvider" else "cpu"

        input_meta = self._session.get_inputs()[0]
        self._input_name = input_meta.name
        shape = input_meta.shape
        if (
            len(shape) == 4
            and isinstance(shape[2], int)
            and isinstance(shape[3], int)
            and shape[2] > 0
            and shape[3] > 0
        ):
            self.imgsz_h, self.imgsz_w = int(shape[2]), int(shape[3])
        else:
            self.imgsz_h = self.imgsz_w = imgsz

        self.class_names = class_names or self._extract_names_from_metadata()

    def _extract_names_from_metadata(self) -> dict[int, str]:
        meta: dict[str, Any] = self._session.get_modelmeta().custom_metadata_map or {}
        raw_names = meta.get("names")
        if raw_names:
            try:
                parsed = ast.literal_eval(raw_names)
                if isinstance(parsed, dict):
                    return {int(k): str(v) for k, v in parsed.items()}
            except (ValueError, SyntaxError):
                pass
        return dict(COCO_80_CLASSES)

    def predict(
        self,
        image_bgr: np.ndarray,
        conf: float = 0.35,
        iou: float = 0.45,
        classes: list[int] | None = None,
    ) -> DetectionResult:
        orig_h, orig_w = image_bgr.shape[:2]
        start = time.perf_counter()

        padded, scale, pad = letterbox(image_bgr, new_shape=(self.imgsz_h, self.imgsz_w))
        rgb = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB)
        blob = np.transpose(rgb, (2, 0, 1)).astype(np.float32) / 255.0
        blob = np.expand_dims(blob, axis=0)

        outputs = self._session.run(None, {self._input_name: blob})
        detections = postprocess_yolo_output(
            raw_output=outputs[0],
            orig_shape=(orig_h, orig_w),
            scale=scale,
            pad=pad,
            class_names=self.class_names,
            conf_threshold=conf,
            iou_threshold=iou,
            classes=classes,
        )
        elapsed_ms = (time.perf_counter() - start) * 1000.0

        return DetectionResult(
            detections=detections,
            inference_ms=round(elapsed_ms, 2),
            image_width=orig_w,
            image_height=orig_h,
        )


def create_detector(model_path: str, backend: str = "auto", imgsz: int = 640) -> BaseDetector:
    """Instantiate the appropriate detector backend from model path and config."""
    normalized = backend.strip().lower()
    if normalized == "onnx" or (normalized == "auto" and model_path.lower().endswith(".onnx")):
        return OnnxRuntimeDetector(model_path=model_path, imgsz=imgsz)
    if normalized in {"ultralytics", "auto"}:
        return UltralyticsDetector(model_path=model_path, imgsz=imgsz)
    raise ValueError(f"Unsupported backend '{backend}'. Choose 'auto', 'ultralytics', or 'onnx'.")
