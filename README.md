# VisionPulse — Real-Time YOLO Object Detection Studio

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.115%2B-009688?logo=fastapi&logoColor=white)
![YOLO](https://img.shields.io/badge/YOLO-PyTorch%20%26%20ONNX-FF6F00)
![Docker](https://img.shields.io/badge/Docker-Ready-2496ED?logo=docker&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green)

An end-to-end **real-time object detection** product built to ship beyond a Jupyter notebook. VisionPulse pairs a **YOLO training & ONNX export pipeline** with a **FastAPI + WebSocket streaming backend** and a sleek **interactive web studio** for live webcam feeds, video streams, and image inspection.

---

## Why This Project?

Computer vision powers real-world systems across **robotics, retail analytics, and physical security**. Instead of stopping at static notebook inference, VisionPulse demonstrates the full ML engineering lifecycle:

1. **Train / Fine-Tune**: Reproducible CLI pipeline to fine-tune YOLO models on custom datasets.
2. **Optimize & Export**: Export PyTorch `.pt` weights to **ONNX** with graph verification and CPU/GPU benchmarking.
3. **Serve in Real Time**: Low-latency **WebSocket** binary frame streaming with backpressure control + REST endpoints for image and video analysis.
4. **Ship as a Product**: Interactive browser UI with live confidence/IoU controls, class filtering, telemetry (FPS & latency), snapshot downloads, Docker support, and automated tests.

---

## System Architecture

```mermaid
flowchart LR
    UI["Browser Studio (Webcam / Video / Image)"] -->|"Binary JPEG frames via WebSocket (/ws/detect)"| API["FastAPI Backend"]
    UI -->|"Multipart upload via REST (/api/detect/*)"| API
    API --> DET{"Detector Engine"}
    DET -->|"PyTorch (.pt)"| ULT["Ultralytics YOLO"]
    DET -->|"Zero-PyTorch (.onnx)"| ORT["ONNX Runtime (CPU / CUDA)"]
    ULT --> RES["JSON Bounding Boxes + Telemetry"]
    ORT --> RES
    RES -->|"Vector Canvas Overlay + Live Counts"| UI

    DATA["Custom Dataset (YOLO YAML)"] --> TRAIN["scripts/train.py"]
    TRAIN -->|"best.pt"| EXPORT["scripts/export_onnx.py"]
    EXPORT -->|"best.onnx"| ORT
```

---

## Key Features

- **3 Live Inspection Modes**:
  - **Live Webcam**: Browser camera capture (`getUserMedia`) streamed over WebSockets with crisp vector `<canvas>` bounding boxes and corner brackets.
  - **Video Stream**: Upload any `.mp4`, `.webm`, or `.mov` file and run real-time frame-by-frame detection.
  - **Image Inspector**: Single-frame REST inspection with live threshold tuning.
- **Dual Inference Backends**:
  - `ultralytics`: Runs `.pt` or `.onnx` checkpoints via Ultralytics YOLO.
  - `onnxruntime`: Pure `onnxruntime` + `numpy` + OpenCV inference (no PyTorch dependency required at serving time).
- **Interactive Controls**: Live **Model Switcher** (switch between **Open Images V7 — 601 classes including `Pen`** and **COCO-80** or your own trained weights), **Confidence** & **NMS IoU** sliders, label/confidence toggles, searchable **class filter** + quick presets (`All`, `Pen`, `Desk`, `Person`, `Vehicles`, `Tech`), and **1-click PNG snapshot export**.
- **Full Training, Open-Vocabulary & Benchmarking CLI**:
  - `scripts/build_custom_vocabulary.py` — Bakes custom open-vocabulary classes (e.g. `pen`, `marker`, `glasses`, `headphones`, `watch`) into a YOLO-World model and exports to ONNX (zero CLIP needed at runtime).
  - `scripts/prepare_sample_dataset.py` — Generates a synthetic YOLO dataset (circles, squares, triangles) to test training offline in seconds.
  - `scripts/train.py` — Fine-tune YOLO on any custom dataset YAML.
  - `scripts/export_onnx.py` — Export `.pt` weights to `.onnx` and verify ONNX Runtime inference.
  - `scripts/evaluate.py` — Validate mAP on a dataset and benchmark mean/p95 latency and FPS.

---

## Quick Start (Local Python)

### 1. Clone & Create Virtual Environment

```bash
git clone https://github.com/zkkhan1/real-time-object-detection.git
cd real-time-object-detection

python -m venv .venv
# Windows (PowerShell):
.venv\Scripts\Activate.ps1
# macOS / Linux:
source .venv/bin/activate
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

*(Optional for development & tests)*:
```bash
pip install -r requirements-dev.txt
```

### 3. Run the Web App

```bash
# Set PYTHONPATH=src (or install editable: pip install -e .)
# Windows PowerShell:
$env:PYTHONPATH = "src"
uvicorn vision_app.main:app --host 0.0.0.0 --port 8000

# macOS / Linux:
PYTHONPATH=src uvicorn vision_app.main:app --host 0.0.0.0 --port 8000
```

Open **http://localhost:8000** in your browser. By default, VisionPulse can run `yolo11n.pt` (COCO-80), `yolov8n-oiv7.pt` (601 Open Images V7 classes), or a custom YOLO-World model built with `scripts/build_custom_vocabulary.py` (COCO-80 + `pen`, `marker`, `glasses`, `headphones`, `watch`)—and you can hot-swap models directly from the top bar.

---

## Quick Start (Docker)

```bash
docker compose up --build
```

Then visit **http://localhost:8000**.

To deploy a custom ONNX model inside Docker:

```bash
VISION_MODEL_PATH=/app/runs/train/visionpulse/weights/best.onnx VISION_BACKEND=onnx docker compose up --build
```

---

## Custom Training, ONNX Export & Deployment

### Step 1: Prepare a Dataset
Bring your own YOLO-formatted dataset (e.g., from Roboflow or CVAT) and update `configs/custom_dataset.yaml`, **or** generate the built-in synthetic shapes dataset to test the full pipeline right away:

```bash
python scripts/prepare_sample_dataset.py
```

### Step 2: Train / Fine-Tune

```bash
python scripts/train.py \
  --model yolo11n.pt \
  --data configs/custom_dataset.yaml \
  --epochs 10 \
  --imgsz 320 \
  --export-onnx
```

### Step 3: Export & Verify ONNX

```bash
python scripts/export_onnx.py \
  --weights runs/train/visionpulse/weights/best.pt \
  --imgsz 320
```

### Step 4: Benchmark Latency & FPS

```bash
python scripts/evaluate.py \
  --model runs/train/visionpulse/weights/best.onnx \
  --backend onnx \
  --imgsz 320 \
  --runs 30
```

### Step 5: Serve Your Custom Model

```bash
# Windows PowerShell:
$env:PYTHONPATH = "src"
$env:VISION_MODEL_PATH = "runs/train/visionpulse/weights/best.onnx"
$env:VISION_BACKEND = "onnx"
uvicorn vision_app.main:app --host 0.0.0.0 --port 8000
```

---

## API Reference

| Method / Protocol | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/` | Serves the interactive VisionPulse web app |
| `GET` | `/health` | Returns service status, active model path, backend, compute device, and class count |
| `GET` | `/api/classes` | Lists class IDs and labels supported by the active model |
| `GET` | `/api/models` | Lists `.pt` and `.onnx` models discovered in the workspace and `runs/` |
| `POST` | `/api/models/switch` | Hot-swaps the active detection model at runtime |
| `POST` | `/api/detect/image` | Detects objects in an uploaded image (`file`), supporting `conf`, `iou`, and `classes` query params |
| `POST` | `/api/detect/video` | Processes an uploaded video file and returns frame metrics, class counts, and optional annotated MP4 |
| `WS` | `/ws/detect` | Streams binary JPEG frames or JSON base64 payloads and returns live detection coordinates & latency |

Interactive OpenAPI documentation is available at **http://localhost:8000/docs** when the server is running.

---

## Project Structure

```text
real-time-object-detection/
├── configs/
│   └── custom_dataset.yaml          # YOLO dataset configuration template
├── scripts/
│   ├── build_custom_vocabulary.py   # Bake custom YOLO-World classes (e.g. pen) & export ONNX
│   ├── prepare_sample_dataset.py    # Synthetic YOLO dataset generator
│   ├── train.py                     # Fine-tuning CLI
│   ├── export_onnx.py               # .pt -> .onnx exporter & graph verifier
│   └── evaluate.py                  # mAP validation & latency/FPS benchmark
├── src/
│   └── vision_app/
│       ├── config.py                # Environment-driven Pydantic settings
│       ├── detector.py              # Ultralytics & pure ONNX Runtime detectors
│       ├── drawing.py               # Bounding-box & label renderer
│       ├── main.py                  # FastAPI REST + WebSocket server
│       ├── schemas.py               # API payload schemas
│       └── static/                  # Interactive HTML/CSS/JS frontend
├── tests/
│   ├── test_api.py                  # REST & WebSocket integration tests
│   ├── test_detector.py             # Letterbox, NMS, and drawing unit tests
│   └── test_training_pipeline.py    # Dataset & config validation tests
├── Dockerfile
├── docker-compose.yml
├── pyproject.toml
├── requirements.txt
└── requirements-dev.txt
```

---

## Running Tests

```bash
pytest
```

Linting with Ruff:

```bash
ruff check src tests scripts
```

---

## License

MIT License — see [LICENSE](LICENSE) for details.
