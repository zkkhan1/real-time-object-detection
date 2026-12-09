"""Evaluate accuracy (mAP) on a dataset and/or benchmark inference latency (FPS)."""

from __future__ import annotations

import argparse
import statistics
from pathlib import Path

import numpy as np
from ultralytics import YOLO

from vision_app.detector import create_detector


def benchmark_model(model_path: str, backend: str, imgsz: int, runs: int, warmup: int) -> None:
    """Measure average latency and throughput using a synthetic frame."""
    detector = create_detector(model_path=model_path, backend=backend, imgsz=imgsz)
    frame = np.random.randint(0, 255, size=(imgsz, imgsz, 3), dtype=np.uint8)

    for _ in range(warmup):
        detector.predict(frame)

    latencies = [detector.predict(frame).inference_ms for _ in range(runs)]
    mean_ms = statistics.mean(latencies)
    p95_ms = sorted(latencies)[max(0, int(0.95 * len(latencies)) - 1)]
    fps = 1000.0 / mean_ms if mean_ms > 0 else 0.0

    print(
        f"[Benchmark] model={detector.model_name} backend={detector.backend_name} "
        f"device={detector.device_name} | mean={mean_ms:.2f} ms | p95={p95_ms:.2f} ms | "
        f"throughput={fps:.1f} FPS"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate or benchmark a YOLO model.")
    parser.add_argument(
        "--model", type=str, default="yolo11n.pt", help="Path to .pt or .onnx model."
    )
    parser.add_argument(
        "--backend", type=str, default="auto", choices=["auto", "ultralytics", "onnx"]
    )
    parser.add_argument(
        "--data", type=Path, default=None, help="Optional dataset YAML for mAP eval."
    )
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--runs", type=int, default=30, help="Benchmark iterations.")
    parser.add_argument("--warmup", type=int, default=5, help="Warmup iterations.")
    args = parser.parse_args()

    if args.data is not None:
        if not args.data.exists():
            raise FileNotFoundError(f"Dataset YAML not found: {args.data}")
        metrics = YOLO(args.model).val(data=str(args.data.resolve()), imgsz=args.imgsz)
        print(
            f"[Validation] mAP50={metrics.box.map50:.4f} | mAP50-95={metrics.box.map:.4f}"
        )

    benchmark_model(
        model_path=args.model,
        backend=args.backend,
        imgsz=args.imgsz,
        runs=args.runs,
        warmup=args.warmup,
    )


if __name__ == "__main__":
    main()
