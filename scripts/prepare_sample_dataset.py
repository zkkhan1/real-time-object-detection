"""Generate a tiny synthetic YOLO-format dataset for quick training verification."""

from __future__ import annotations

import argparse
import random
from pathlib import Path

import cv2
import numpy as np


def _draw_shape(
    canvas: np.ndarray,
    shape_id: int,
    rng: random.Random,
    img_size: int,
) -> tuple[int, float, float, float, float] | None:
    """Draw a random geometric shape and return its YOLO label (cls, cx, cy, w, h)."""
    margin = max(24, img_size // 10)
    size = rng.randint(img_size // 10, img_size // 4)
    cx = rng.randint(margin + size // 2, img_size - margin - size // 2)
    cy = rng.randint(margin + size // 2, img_size - margin - size // 2)
    color = (rng.randint(70, 255), rng.randint(70, 255), rng.randint(70, 255))

    half = size // 2
    if shape_id == 0:  # circle
        cv2.circle(canvas, (cx, cy), half, color, -1, lineType=cv2.LINE_AA)
        bw, bh = half * 2, half * 2
    elif shape_id == 1:  # square
        cv2.rectangle(canvas, (cx - half, cy - half), (cx + half, cy + half), color, -1)
        bw, bh = half * 2, half * 2
    else:  # triangle
        pts = np.array(
            [
                [cx, cy - half],
                [cx - half, cy + half],
                [cx + half, cy + half],
            ],
            dtype=np.int32,
        )
        cv2.fillPoly(canvas, [pts], color, lineType=cv2.LINE_AA)
        bw, bh = half * 2, half * 2

    return (
        shape_id,
        round(cx / img_size, 6),
        round(cy / img_size, 6),
        round(bw / img_size, 6),
        round(bh / img_size, 6),
    )


def generate_dataset(
    output_dir: Path,
    train_count: int = 40,
    val_count: int = 12,
    img_size: int = 320,
    seed: int = 42,
) -> Path:
    """Create a synthetic YOLO dataset under ``output_dir``."""
    rng = random.Random(seed)
    splits = {"train": train_count, "val": val_count}

    for split, count in splits.items():
        img_dir = output_dir / "images" / split
        lbl_dir = output_dir / "labels" / split
        img_dir.mkdir(parents=True, exist_ok=True)
        lbl_dir.mkdir(parents=True, exist_ok=True)

        for idx in range(count):
            bg_val = rng.randint(18, 45)
            img = np.full((img_size, img_size, 3), bg_val, dtype=np.uint8)
            labels: list[str] = []

            for _ in range(rng.randint(2, 4)):
                shape_id = rng.randint(0, 2)
                lbl = _draw_shape(img, shape_id, rng, img_size)
                if lbl is not None:
                    cls_id, cx, cy, bw, bh = lbl
                    labels.append(f"{cls_id} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")

            cv2.imwrite(str(img_dir / f"sample_{idx:04d}.jpg"), img)
            label_text = "\n".join(labels) + "\n"
            (lbl_dir / f"sample_{idx:04d}.txt").write_text(label_text, encoding="utf-8")

    return output_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate a synthetic YOLO dataset for testing.")
    parser.add_argument("--output", type=Path, default=Path("datasets/shapes_sample"))
    parser.add_argument("--train-count", type=int, default=40)
    parser.add_argument("--val-count", type=int, default=12)
    parser.add_argument("--imgsz", type=int, default=320)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    out = generate_dataset(
        output_dir=args.output,
        train_count=args.train_count,
        val_count=args.val_count,
        img_size=args.imgsz,
        seed=args.seed,
    )
    print(f"Generated synthetic YOLO dataset at: {out.resolve()}")


if __name__ == "__main__":
    main()
