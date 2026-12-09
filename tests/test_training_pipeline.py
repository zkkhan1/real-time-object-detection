"""Tests for synthetic YOLO dataset generation and config validation."""

from __future__ import annotations

from pathlib import Path

import yaml

from scripts.prepare_sample_dataset import generate_dataset


def test_custom_dataset_yaml_is_valid() -> None:
    cfg_path = Path("configs/custom_dataset.yaml")
    data = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    assert data["train"] == "images/train"
    assert data["val"] == "images/val"
    assert set(data["names"].values()) == {"circle", "square", "triangle"}


def test_generate_sample_dataset_creates_yolo_labels(tmp_path: Path) -> None:
    out = generate_dataset(output_dir=tmp_path, train_count=4, val_count=2, img_size=160, seed=7)

    train_imgs = list((out / "images" / "train").glob("*.jpg"))
    val_lbls = list((out / "labels" / "val").glob("*.txt"))
    assert len(train_imgs) == 4
    assert len(val_lbls) == 2

    lines = val_lbls[0].read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) >= 2
    parts = lines[0].split()
    assert len(parts) == 5
    cls_id = int(parts[0])
    coords = [float(x) for x in parts[1:]]
    assert cls_id in {0, 1, 2}
    assert all(0.0 <= c <= 1.0 for c in coords)
