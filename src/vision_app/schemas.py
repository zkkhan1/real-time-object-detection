"""Pydantic schemas for REST and WebSocket API payloads."""

from pydantic import BaseModel, Field


class BoundingBox(BaseModel):
    """Axis-aligned pixel bounding box in (x1, y1, x2, y2) format."""

    x1: float
    y1: float
    x2: float
    y2: float


class Detection(BaseModel):
    """Single object detection result."""

    class_id: int
    class_name: str
    confidence: float = Field(ge=0.0, le=1.0)
    bbox: BoundingBox


class DetectionResponse(BaseModel):
    """Response returned by image and frame detection endpoints."""

    detections: list[Detection]
    count: int
    inference_ms: float
    image_width: int
    image_height: int
    model_name: str
    backend: str
    annotated_image_base64: str | None = None


class VideoDetectionResponse(BaseModel):
    """Summary response returned after processing an uploaded video."""

    frames_processed: int
    total_detections: int
    avg_inference_ms: float
    fps: float
    class_counts: dict[str, int]
    model_name: str
    backend: str
    annotated_video_base64: str | None = None


class HealthResponse(BaseModel):
    """Service health and active model metadata."""

    status: str
    model_path: str
    backend: str
    device: str
    num_classes: int


class ClassesResponse(BaseModel):
    """Supported class IDs and names for the active model."""

    classes: dict[int, str]
    model_path: str
    backend: str


class ModelInfo(BaseModel):
    """Metadata for a locally available model file."""

    path: str
    name: str
    backend: str


class ModelsResponse(BaseModel):
    """Available models and the currently active model path."""

    active_model: str
    models: list[ModelInfo]


class SwitchModelRequest(BaseModel):
    """Request payload to switch the active detection model."""

    model_path: str
    backend: str = "auto"
