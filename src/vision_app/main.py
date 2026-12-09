"""FastAPI application providing REST and WebSocket real-time object detection."""

from __future__ import annotations

import base64
import json
import tempfile
from collections import Counter
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated

import cv2
import numpy as np
from fastapi import (
    FastAPI,
    File,
    HTTPException,
    Query,
    Request,
    UploadFile,
    WebSocket,
    WebSocketDisconnect,
)
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from vision_app.config import Settings, get_settings
from vision_app.detector import BaseDetector, create_detector
from vision_app.drawing import draw_detections
from vision_app.schemas import (
    ClassesResponse,
    DetectionResponse,
    HealthResponse,
    ModelInfo,
    ModelsResponse,
    SwitchModelRequest,
    VideoDetectionResponse,
)


def _decode_image_bytes(raw_bytes: bytes) -> np.ndarray:
    """Decode encoded image bytes (JPEG/PNG/WebP) into a BGR numpy array."""
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Empty image payload.")
    arr = np.frombuffer(raw_bytes, dtype=np.uint8)
    image = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if image is None:
        raise HTTPException(status_code=400, detail="Unable to decode image bytes.")
    return image


def _encode_jpeg_base64(image_bgr: np.ndarray, quality: int = 85) -> str:
    """Encode a BGR image as a data-URI base64 JPEG string."""
    ok, buf = cv2.imencode(".jpg", image_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        raise HTTPException(status_code=500, detail="Failed to encode annotated image.")
    encoded = base64.b64encode(buf.tobytes()).decode("ascii")
    return f"data:image/jpeg;base64,{encoded}"


def _parse_classes_param(classes: str | None) -> list[int] | None:
    """Parse a comma-separated list of integer class IDs."""
    if classes is None or not classes.strip():
        return None
    parsed: list[int] = []
    for part in classes.split(","):
        token = part.strip()
        if not token:
            continue
        try:
            parsed.append(int(token))
        except ValueError as exc:
            raise HTTPException(
                status_code=400,
                detail=f"Invalid class ID '{token}'. Expected comma-separated integers.",
            ) from exc
    return parsed or None


def _run_frame_detection(
    detector: BaseDetector,
    frame_bgr: np.ndarray,
    conf: float,
    iou: float,
    classes: list[int] | None,
    include_annotated: bool = True,
    show_labels: bool = True,
    show_confidence: bool = True,
) -> DetectionResponse:
    """Run inference on one frame and build a ``DetectionResponse``."""
    result = detector.predict(frame_bgr, conf=conf, iou=iou, classes=classes)
    annotated_b64: str | None = None
    if include_annotated:
        annotated = draw_detections(
            frame_bgr,
            result.detections,
            show_labels=show_labels,
            show_confidence=show_confidence,
        )
        annotated_b64 = _encode_jpeg_base64(annotated)

    return DetectionResponse(
        detections=result.detections,
        count=len(result.detections),
        inference_ms=result.inference_ms,
        image_width=result.image_width,
        image_height=result.image_height,
        model_name=detector.model_name,
        backend=detector.backend_name,
        annotated_image_base64=annotated_b64,
    )


def _discover_models(root_dir: Path) -> list[ModelInfo]:
    """Find locally available .onnx and .pt weights in the project root and runs/."""
    candidates: list[Path] = []
    for ext in ("*.onnx", "*.pt"):
        candidates.extend(sorted(root_dir.glob(ext)))
    runs_dir = root_dir / "runs"
    if runs_dir.exists():
        for ext in ("*.onnx", "*.pt"):
            candidates.extend(sorted(runs_dir.glob(f"**/weights/{ext}")))

    seen: set[str] = set()
    models: list[ModelInfo] = []
    for path in candidates:
        rel = path.relative_to(root_dir).as_posix()
        if rel in seen:
            continue
        seen.add(rel)
        backend = "onnxruntime" if path.suffix.lower() == ".onnx" else "ultralytics"
        models.append(ModelInfo(path=rel, name=path.name, backend=backend))
    return models


def _get_detector(request: Request) -> BaseDetector:
    """Retrieve or lazily initialize the active detector from app state."""
    detector = getattr(request.app.state, "detector", None)
    if detector is None:
        settings: Settings = request.app.state.settings
        detector = create_detector(
            model_path=settings.model_path,
            backend=settings.backend,
            imgsz=settings.image_size,
        )
        request.app.state.detector = detector
    return detector


def create_app(
    settings: Settings | None = None,
    detector: BaseDetector | None = None,
) -> FastAPI:
    """Application factory for VisionPulse."""
    cfg = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        if getattr(app.state, "detector", None) is None:
            app.state.detector = create_detector(
                model_path=cfg.model_path,
                backend=cfg.backend,
                imgsz=cfg.image_size,
            )
        yield

    app = FastAPI(
        title=cfg.app_title,
        version="0.1.0",
        description=(
            "Real-time YOLO object detection API with WebSocket streaming and ONNX support."
        ),
        lifespan=lifespan,
    )
    app.state.settings = cfg
    app.state.detector = detector

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    if cfg.static_dir.exists():
        app.mount("/static", StaticFiles(directory=str(cfg.static_dir)), name="static")

    @app.get("/", include_in_schema=False)
    async def index() -> FileResponse:
        index_path = cfg.static_dir / "index.html"
        if not index_path.exists():
            raise HTTPException(status_code=404, detail="Frontend assets not found.")
        return FileResponse(index_path)

    @app.get("/health", response_model=HealthResponse, tags=["System"])
    async def health(request: Request) -> HealthResponse:
        det = _get_detector(request)
        return HealthResponse(
            status="ok",
            model_path=request.app.state.settings.model_path,
            backend=det.backend_name,
            device=det.device_name,
            num_classes=len(det.class_names),
        )

    @app.get("/api/classes", response_model=ClassesResponse, tags=["Inference"])
    async def list_classes(request: Request) -> ClassesResponse:
        det = _get_detector(request)
        return ClassesResponse(
            classes=det.class_names,
            model_path=request.app.state.settings.model_path,
            backend=det.backend_name,
        )

    @app.get("/api/models", response_model=ModelsResponse, tags=["System"])
    async def list_models(request: Request) -> ModelsResponse:
        root_dir = Path.cwd()
        return ModelsResponse(
            active_model=request.app.state.settings.model_path,
            models=_discover_models(root_dir),
        )

    @app.post("/api/models/switch", response_model=HealthResponse, tags=["System"])
    async def switch_model(request: Request, body: SwitchModelRequest) -> HealthResponse:
        root_dir = Path.cwd().resolve()
        candidate = (root_dir / body.model_path).resolve()
        if not candidate.is_relative_to(root_dir) or not candidate.is_file():
            raise HTTPException(
                status_code=404,
                detail=f"Model file not found in workspace: {body.model_path}",
            )
        new_detector = create_detector(
            model_path=str(candidate),
            backend=body.backend,
            imgsz=request.app.state.settings.image_size,
        )
        request.app.state.detector = new_detector
        request.app.state.settings = request.app.state.settings.model_copy(
            update={"model_path": body.model_path, "backend": body.backend}
        )
        return HealthResponse(
            status="ok",
            model_path=body.model_path,
            backend=new_detector.backend_name,
            device=new_detector.device_name,
            num_classes=len(new_detector.class_names),
        )

    @app.post("/api/detect/image", response_model=DetectionResponse, tags=["Inference"])
    async def detect_image(
        request: Request,
        file: Annotated[UploadFile, File(...)],
        conf: Annotated[float, Query(ge=0.01, le=1.0)] = cfg.default_confidence,
        iou: Annotated[float, Query(ge=0.05, le=1.0)] = cfg.default_iou,
        classes: Annotated[str | None, Query(description="Comma-separated class IDs")] = None,
        include_annotated: Annotated[bool, Query()] = True,
        show_labels: Annotated[bool, Query()] = True,
        show_confidence: Annotated[bool, Query()] = True,
    ) -> DetectionResponse:
        raw_bytes = await file.read()
        frame = _decode_image_bytes(raw_bytes)
        det = _get_detector(request)
        parsed_classes = _parse_classes_param(classes)
        return _run_frame_detection(
            detector=det,
            frame_bgr=frame,
            conf=conf,
            iou=iou,
            classes=parsed_classes,
            include_annotated=include_annotated,
            show_labels=show_labels,
            show_confidence=show_confidence,
        )

    @app.post("/api/detect/video", response_model=VideoDetectionResponse, tags=["Inference"])
    async def detect_video(
        request: Request,
        file: Annotated[UploadFile, File(...)],
        conf: Annotated[float, Query(ge=0.01, le=1.0)] = cfg.default_confidence,
        iou: Annotated[float, Query(ge=0.05, le=1.0)] = cfg.default_iou,
        classes: Annotated[str | None, Query(description="Comma-separated class IDs")] = None,
        frame_stride: Annotated[int, Query(ge=1, le=15)] = 1,
        include_video: Annotated[bool, Query()] = False,
    ) -> VideoDetectionResponse:
        raw_bytes = await file.read()
        if not raw_bytes:
            raise HTTPException(status_code=400, detail="Empty video payload.")

        det = _get_detector(request)
        parsed_classes = _parse_classes_param(classes)
        suffix = Path(file.filename or "upload.mp4").suffix or ".mp4"

        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            in_path = tmp_path / f"input{suffix}"
            out_path = tmp_path / "annotated.mp4"
            in_path.write_bytes(raw_bytes)

            cap = cv2.VideoCapture(str(in_path))
            if not cap.isOpened():
                raise HTTPException(status_code=400, detail="Unable to open uploaded video.")

            fps = cap.get(cv2.CAP_PROP_FPS) or 24.0
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

            writer = None
            if include_video and width > 0 and height > 0:
                fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                writer = cv2.VideoWriter(
                    str(out_path), fourcc, max(1.0, fps / frame_stride), (width, height)
                )

            frames_processed = 0
            total_detections = 0
            total_ms = 0.0
            class_counts: Counter[str] = Counter()
            frame_idx = 0

            try:
                while frames_processed < cfg.max_video_frames:
                    ok, frame = cap.read()
                    if not ok:
                        break
                    if frame_idx % frame_stride != 0:
                        frame_idx += 1
                        continue
                    frame_idx += 1

                    res = det.predict(frame, conf=conf, iou=iou, classes=parsed_classes)
                    frames_processed += 1
                    total_detections += len(res.detections)
                    total_ms += res.inference_ms
                    for item in res.detections:
                        class_counts[item.class_name] += 1

                    if writer is not None:
                        annotated = draw_detections(frame, res.detections)
                        writer.write(annotated)
            finally:
                cap.release()
                if writer is not None:
                    writer.release()

            if frames_processed == 0:
                raise HTTPException(status_code=400, detail="No readable video frames found.")

            video_b64: str | None = None
            if include_video and out_path.exists():
                encoded_vid = base64.b64encode(out_path.read_bytes()).decode("ascii")
                video_b64 = f"data:video/mp4;base64,{encoded_vid}"

        avg_ms = round(total_ms / frames_processed, 2)
        return VideoDetectionResponse(
            frames_processed=frames_processed,
            total_detections=total_detections,
            avg_inference_ms=avg_ms,
            fps=round(1000.0 / avg_ms, 1) if avg_ms > 0 else 0.0,
            class_counts=dict(class_counts.most_common()),
            model_name=det.model_name,
            backend=det.backend_name,
            annotated_video_base64=video_b64,
        )

    @app.websocket("/ws/detect")
    async def ws_detect(websocket: WebSocket) -> None:
        await websocket.accept()
        det = getattr(websocket.app.state, "detector", None)
        if det is None:
            det = create_detector(
                model_path=cfg.model_path,
                backend=cfg.backend,
                imgsz=cfg.image_size,
            )
            websocket.app.state.detector = det

        state: dict[str, object] = {
            "conf": cfg.default_confidence,
            "iou": cfg.default_iou,
            "classes": None,
            "return_image": False,
            "show_labels": True,
            "show_confidence": True,
        }

        try:
            while True:
                message = await websocket.receive()
                if message.get("type") == "websocket.disconnect":
                    break

                frame: np.ndarray | None = None
                if message.get("bytes") is not None:
                    arr = np.frombuffer(message["bytes"], dtype=np.uint8)
                    frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                elif message.get("text") is not None:
                    try:
                        payload = json.loads(message["text"])
                    except json.JSONDecodeError:
                        await websocket.send_json({"error": "Invalid JSON message."})
                        continue

                    if "conf" in payload:
                        state["conf"] = float(max(0.01, min(1.0, float(payload["conf"]))))
                    if "iou" in payload:
                        state["iou"] = float(max(0.05, min(1.0, float(payload["iou"]))))
                    if "classes" in payload:
                        raw_cls = payload["classes"]
                        state["classes"] = [int(c) for c in raw_cls] if raw_cls else None
                    if "return_image" in payload:
                        state["return_image"] = bool(payload["return_image"])
                    if "show_labels" in payload:
                        state["show_labels"] = bool(payload["show_labels"])
                    if "show_confidence" in payload:
                        state["show_confidence"] = bool(payload["show_confidence"])

                    if payload.get("type") == "config":
                        await websocket.send_json({"type": "config_ack", **state})
                        continue

                    image_b64 = payload.get("image")
                    if isinstance(image_b64, str) and image_b64:
                        encoded_part = image_b64.split(",", 1)[-1]
                        try:
                            raw = base64.b64decode(encoded_part)
                            arr = np.frombuffer(raw, dtype=np.uint8)
                            frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                        except Exception:
                            frame = None

                if frame is None:
                    await websocket.send_json({"error": "Could not decode frame."})
                    continue

                active_det = getattr(websocket.app.state, "detector", None) or det
                resp = _run_frame_detection(
                    detector=active_det,
                    frame_bgr=frame,
                    conf=float(state["conf"]),
                    iou=float(state["iou"]),
                    classes=state["classes"],  # type: ignore[arg-type]
                    include_annotated=bool(state["return_image"]),
                    show_labels=bool(state["show_labels"]),
                    show_confidence=bool(state["show_confidence"]),
                )
                await websocket.send_json(resp.model_dump())
        except WebSocketDisconnect:
            return

    return app


app = create_app()


def run() -> None:
    """CLI entrypoint to launch Uvicorn."""
    import uvicorn

    cfg = get_settings()
    uvicorn.run("vision_app.main:app", host=cfg.host, port=cfg.port, reload=False)


if __name__ == "__main__":
    run()
