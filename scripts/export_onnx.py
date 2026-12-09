"""Export a PyTorch YOLO checkpoint (.pt) to ONNX and verify inference."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import onnx
from ultralytics import YOLO

from vision_app.detector import OnnxRuntimeDetector


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export YOLO .pt weights to ONNX format.")
    parser.add_argument("--weights", type=str, default="yolo11n.pt", help="Path to .pt weights.")
    parser.add_argument("--imgsz", type=int, default=640, help="Static input image size.")
    parser.add_argument("--opset", type=int, default=17, help="ONNX opset version.")
    parser.add_argument("--dynamic", action="store_true", help="Enable dynamic input dimensions.")
    parser.add_argument("--no-verify", action="store_true", help="Skip ONNX graph & runtime check.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    print(f"[VisionPulse] Exporting '{args.weights}' to ONNX (imgsz={args.imgsz})...")
    model = YOLO(args.weights)
    exported = Path(
        model.export(
            format="onnx",
            imgsz=args.imgsz,
            opset=args.opset,
            dynamic=args.dynamic,
            simplify=True,
        )
    )
    print(f"[VisionPulse] Exported ONNX model: {exported}")

    if not args.no_verify:
        onnx_model = onnx.load(str(exported))
        onnx.checker.check_model(onnx_model)
        detector = OnnxRuntimeDetector(str(exported), imgsz=args.imgsz)
        dummy = np.zeros((args.imgsz, args.imgsz, 3), dtype=np.uint8)
        result = detector.predict(dummy)
        print(
            f"[VisionPulse] Verified ONNX Runtime inference on '{detector.device_name}' "
            f"in {result.inference_ms:.2f} ms ({len(detector.class_names)} classes)."
        )


if __name__ == "__main__":
    main()
