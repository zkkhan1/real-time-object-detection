"""Train or fine-tune a YOLO object detection model on a custom dataset."""

from __future__ import annotations

import argparse
from pathlib import Path

from ultralytics import YOLO


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fine-tune a YOLO model on a custom dataset.")
    parser.add_argument(
        "--model",
        type=str,
        default="yolo11n.pt",
        help="Base checkpoint or architecture YAML (e.g. yolo11n.pt, yolov8n.pt).",
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=Path("configs/custom_dataset.yaml"),
        help="Path to YOLO dataset YAML file.",
    )
    parser.add_argument("--epochs", type=int, default=25, help="Number of training epochs.")
    parser.add_argument("--imgsz", type=int, default=640, help="Training image resolution.")
    parser.add_argument("--batch", type=int, default=16, help="Batch size.")
    parser.add_argument("--lr0", type=float, default=0.01, help="Initial learning rate.")
    parser.add_argument("--device", type=str, default="", help="Device: '', 'cpu', or '0'.")
    parser.add_argument("--project", type=str, default="runs/train", help="Output runs directory.")
    parser.add_argument("--name", type=str, default="visionpulse", help="Run experiment name.")
    parser.add_argument(
        "--export-onnx",
        action="store_true",
        help="Automatically export best.pt to ONNX after training completes.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.data.exists():
        raise FileNotFoundError(f"Dataset YAML not found: {args.data}")

    print(f"[VisionPulse] Loading base model: {args.model}")
    model = YOLO(args.model)

    train_kwargs = {
        "data": str(args.data.resolve()),
        "epochs": args.epochs,
        "imgsz": args.imgsz,
        "batch": args.batch,
        "lr0": args.lr0,
        "project": args.project,
        "name": args.name,
        "exist_ok": True,
    }
    if args.device:
        train_kwargs["device"] = args.device

    print(f"[VisionPulse] Starting training on {args.data} for {args.epochs} epoch(s)...")
    results = model.train(**train_kwargs)

    save_dir = Path(getattr(results, "save_dir", Path(args.project) / args.name))
    best_pt = save_dir / "weights" / "best.pt"
    print(f"[VisionPulse] Training complete. Best weights: {best_pt}")

    if args.export_onnx and best_pt.exists():
        print("[VisionPulse] Exporting best weights to ONNX...")
        exported_path = YOLO(str(best_pt)).export(format="onnx", imgsz=args.imgsz, simplify=True)
        print(f"[VisionPulse] ONNX model saved to: {exported_path}")


if __name__ == "__main__":
    main()
