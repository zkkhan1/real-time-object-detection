"""API and WebSocket tests using a deterministic in-memory fake detector."""

from __future__ import annotations

import base64
import tempfile
from pathlib import Path

import cv2
import numpy as np
from fastapi.testclient import TestClient

from vision_app.config import Settings
from vision_app.detector import BaseDetector, DetectionResult
from vision_app.main import create_app
from vision_app.schemas import BoundingBox, Detection


class FakeDetector(BaseDetector):
    """Lightweight test double returning predictable detections."""

    def __init__(self) -> None:
        self.model_name = "fake-yolo.pt"
        self.backend_name = "fake"
        self.device_name = "cpu"
        self.class_names = {0: "person", 1: "car", 2: "dog"}

    def predict(
        self,
        image_bgr: np.ndarray,
        conf: float = 0.35,
        iou: float = 0.45,
        classes: list[int] | None = None,
    ) -> DetectionResult:
        h, w = image_bgr.shape[:2]
        candidates = [
            Detection(
                class_id=0,
                class_name="person",
                confidence=0.91,
                bbox=BoundingBox(
                    x1=10.0, y1=10.0, x2=min(100.0, float(w)), y2=min(120.0, float(h))
                ),
            ),
            Detection(
                class_id=1,
                class_name="car",
                confidence=0.62,
                bbox=BoundingBox(
                    x1=50.0, y1=40.0, x2=min(160.0, float(w)), y2=min(150.0, float(h))
                ),
            ),
        ]
        filtered = [
            d
            for d in candidates
            if d.confidence >= conf and (not classes or d.class_id in classes)
        ]
        return DetectionResult(
            detections=filtered,
            inference_ms=4.2,
            image_width=w,
            image_height=h,
        )


def _make_client() -> TestClient:
    app = create_app(settings=Settings(), detector=FakeDetector())
    return TestClient(app)


def _make_jpeg_bytes(width: int = 200, height: int = 160) -> bytes:
    img = np.full((height, width, 3), 40, dtype=np.uint8)
    ok, buf = cv2.imencode(".jpg", img)
    assert ok
    return buf.tobytes()


def test_health_and_classes_endpoints() -> None:
    with _make_client() as client:
        health = client.get("/health")
        assert health.status_code == 200
        assert health.json()["status"] == "ok"
        assert health.json()["num_classes"] == 3

        classes = client.get("/api/classes")
        assert classes.status_code == 200
        assert classes.json()["classes"] == {"0": "person", "1": "car", "2": "dog"}

        models = client.get("/api/models")
        assert models.status_code == 200
        assert "models" in models.json()

        missing = client.post(
            "/api/models/switch",
            json={"model_path": "../../nonexistent.pt", "backend": "auto"},
        )
        assert missing.status_code == 404


def test_detect_image_endpoint_and_filtering() -> None:
    jpeg = _make_jpeg_bytes()
    with _make_client() as client:
        res = client.post(
            "/api/detect/image?conf=0.5&classes=0",
            files={"file": ("frame.jpg", jpeg, "image/jpeg")},
        )
        assert res.status_code == 200
        body = res.json()
        assert body["count"] == 1
        assert body["detections"][0]["class_name"] == "person"
        assert body["annotated_image_base64"].startswith("data:image/jpeg;base64,")

        bad = client.post(
            "/api/detect/image",
            files={"file": ("bad.jpg", b"not-an-image", "image/jpeg")},
        )
        assert bad.status_code == 400


def test_detect_video_endpoint() -> None:
    with tempfile.TemporaryDirectory() as tmp_dir:
        vid_path = Path(tmp_dir) / "sample.avi"
        writer = cv2.VideoWriter(
            str(vid_path), cv2.VideoWriter_fourcc(*"MJPG"), 10.0, (160, 120)
        )
        for _ in range(4):
            writer.write(np.zeros((120, 160, 3), dtype=np.uint8))
        writer.release()

        with _make_client() as client:
            res = client.post(
                "/api/detect/video?include_video=true",
                files={"file": ("sample.avi", vid_path.read_bytes(), "video/x-msvideo")},
            )
        assert res.status_code == 200
        body = res.json()
        assert body["frames_processed"] == 4
        assert body["total_detections"] == 8
        assert body["class_counts"] == {"person": 4, "car": 4}
        assert body["annotated_video_base64"].startswith("data:video/mp4;base64,")


def test_websocket_binary_and_json_streaming() -> None:
    jpeg = _make_jpeg_bytes()
    b64 = base64.b64encode(jpeg).decode("ascii")

    with _make_client() as client:
        with client.websocket_connect("/ws/detect") as ws:
            ws.send_json({"type": "config", "conf": 0.7, "classes": [0]})
            ack = ws.receive_json()
            assert ack["type"] == "config_ack"
            assert ack["conf"] == 0.7

            ws.send_bytes(jpeg)
            bin_resp = ws.receive_json()
            assert bin_resp["count"] == 1
            assert bin_resp["detections"][0]["class_name"] == "person"

            ws.send_json({"image": f"data:image/jpeg;base64,{b64}", "return_image": True})
            json_resp = ws.receive_json()
            assert json_resp["count"] == 1
            assert json_resp["annotated_image_base64"].startswith("data:image/jpeg;base64,")
