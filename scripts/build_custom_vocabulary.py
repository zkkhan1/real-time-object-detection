"""Bake custom object classes (e.g. pen, glasses, watch) into YOLO-World and export ONNX."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import onnx
from ultralytics import YOLOWorld

from vision_app.detector import COCO_80_CLASSES, OnnxRuntimeDetector

DEFAULT_EXTRA_CLASSES = ["pen", "marker", "glasses", "headphones", "watch"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Bake custom open-vocabulary classes into a YOLO-World model and export ONNX."
    )
    parser.add_argument(
        "--model",
        type=str,
        default="yolov8s-worldv2.pt",
        help="Base YOLO-World checkpoint (e.g. yolov8s-worldv2.pt).",
    )
    parser.add_argument(
        "--extra-classes",
        type=str,
        default=",".join(DEFAULT_EXTRA_CLASSES),
        help="Comma-separated extra class names to append to COCO-80.",
    )
    parser.add_argument(
        "--only-classes",
        type=str,
        default="",
        help="Optional comma-separated exact class list (replaces COCO-80 + extra).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("yolo-world-pen.pt"),
        help="Output .pt checkpoint path with baked class embeddings.",
    )
    parser.add_argument("--imgsz", type=int, default=640, help="ONNX export image size.")
    parser.add_argument("--no-onnx", action="store_true", help="Skip exporting to ONNX.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.only_classes.strip():
        classes = [c.strip() for c in args.only_classes.split(",") if c.strip()]
    else:
        base = list(COCO_80_CLASSES.values())
        extras = [c.strip() for c in args.extra_classes.split(",") if c.strip()]
        classes = base + [c for c in extras if c not in base]

    print(f"[VisionPulse] Loading YOLO-World '{args.model}' with {len(classes)} classes...")
    model = YOLOWorld(args.model)
    model.set_classes(classes)

    # Ultralytics YOLOWorld.set_classes sets model.names as a list; normalize to dict for export.
    model.model.names = {i: name for i, name in enumerate(classes)}
    model.save(str(args.output))
    print(f"[VisionPulse] Saved baked checkpoint: {args.output}")

    if not args.no_onnx:
        baked = YOLOWorld(str(args.output))
        exported = Path(baked.export(format="onnx", imgsz=args.imgsz, opset=17, simplify=True))
        onnx_model = onnx.load(str(exported))
        onnx.checker.check_model(onnx_model)
        detector = OnnxRuntimeDetector(str(exported), imgsz=args.imgsz)
        dummy = np.zeros((args.imgsz, args.imgsz, 3), dtype=np.uint8)
        res = detector.predict(dummy)
        print(
            f"[VisionPulse] Exported & verified '{exported}' on '{detector.device_name}' "
            f"in {res.inference_ms:.2f} ms ({len(detector.class_names)} classes)."
        )


if __name__ == "__main__":
    main()
