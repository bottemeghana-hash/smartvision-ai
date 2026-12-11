"""Dataset preparation and validation utility for SmartVision AI custom YOLO training.

Supports two workflows:
1. Validate an already-split YOLO dataset under `custom_training/dataset/`:
   python prepare_dataset.py --mode validate

2. Split a raw folder (containing `images/` and `labels/`) into 80/10/10 train/val/test:
   python prepare_dataset.py --mode split --source path/to/raw_dataset
"""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
import random
import shutil

CLASS_NAMES = ["pen", "pencil", "keys", "calculator", "comb", "glasses"]
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
DEFAULT_DATASET_DIR = Path(__file__).resolve().parent / "dataset"


def validate_label_file(label_path: Path, num_classes: int = len(CLASS_NAMES)) -> list[int]:
    """Validate YOLO label format `<class_id> <xc> <yc> <w> <h>` and return class IDs."""
    class_ids: list[int] = []
    content = label_path.read_text(encoding="utf-8").strip()
    if not content:
        return class_ids

    for line_no, raw_line in enumerate(content.splitlines(), start=1):
        parts = raw_line.strip().split()
        if len(parts) != 5:
            raise ValueError(
                f"{label_path.name}:{line_no} expected 5 columns, got {len(parts)}"
            )
        cls_id = int(parts[0])
        if not 0 <= cls_id < num_classes:
            raise ValueError(
                f"{label_path.name}:{line_no} invalid class_id {cls_id} (expected 0..{num_classes - 1})"
            )
        coords = [float(v) for v in parts[1:]]
        if any(not 0.0 <= v <= 1.0 for v in coords):
            raise ValueError(
                f"{label_path.name}:{line_no} coordinates must be normalized in [0, 1]: {coords}"
            )
        if coords[2] <= 0.0 or coords[3] <= 0.0:
            raise ValueError(
                f"{label_path.name}:{line_no} width and height must be > 0"
            )
        class_ids.append(cls_id)

    return class_ids


def write_data_yaml(dataset_dir: Path) -> Path:
    """Create or update dataset/data.yaml for the 6 custom classes."""
    yaml_path = dataset_dir / "data.yaml"
    lines = [
        "# SmartVision AI Custom 6-Class YOLO Dataset Configuration",
        "path: .",
        "train: images/train",
        "val: images/val",
        "test: images/test",
        "",
        f"nc: {len(CLASS_NAMES)}",
        "names:",
    ]
    for idx, name in enumerate(CLASS_NAMES):
        lines.append(f"  {idx}: {name}")
    yaml_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return yaml_path


def validate_dataset(dataset_dir: Path) -> dict:
    """Inspect train/val/test splits, verify labels, and print class distribution."""
    summary: dict[str, dict] = {}
    for split in ("train", "val", "test"):
        img_dir = dataset_dir / "images" / split
        lbl_dir = dataset_dir / "labels" / split
        images = [
            p for p in img_dir.iterdir()
            if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
        ] if img_dir.exists() else []

        missing_labels = []
        class_counts: Counter[str] = Counter()
        for img_path in images:
            lbl_path = lbl_dir / f"{img_path.stem}.txt"
            if not lbl_path.exists():
                missing_labels.append(img_path.name)
                continue
            for cls_id in validate_label_file(lbl_path):
                class_counts[CLASS_NAMES[cls_id]] += 1

        summary[split] = {
            "images": len(images),
            "missing_labels": missing_labels,
            "instances": dict(class_counts),
        }
        print(
            f"[{split:5s}] images={len(images)} | missing_labels={len(missing_labels)} | instances={dict(class_counts)}"
        )
    return summary


def split_raw_dataset(
    source_dir: Path,
    dataset_dir: Path,
    *,
    train_ratio: float = 0.8,
    val_ratio: float = 0.1,
    seed: int = 42,
) -> None:
    """Split a raw `<source>/images` + `<source>/labels` dataset into train/val/test."""
    raw_images_dir = source_dir / "images"
    raw_labels_dir = source_dir / "labels"
    if not raw_images_dir.is_dir() or not raw_labels_dir.is_dir():
        raise FileNotFoundError(
            f"Expected both '{raw_images_dir}' and '{raw_labels_dir}' directories."
        )

    pairs: list[tuple[Path, Path]] = []
    for img_path in sorted(raw_images_dir.iterdir()):
        if not img_path.is_file() or img_path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        lbl_path = raw_labels_dir / f"{img_path.stem}.txt"
        if not lbl_path.exists():
            print(f"Skipping {img_path.name}: missing label {lbl_path.name}")
            continue
        validate_label_file(lbl_path)
        pairs.append((img_path, lbl_path))

    if not pairs:
        raise ValueError("No valid image-label pairs found in source directory.")

    rng = random.Random(seed)
    rng.shuffle(pairs)

    n_total = len(pairs)
    n_train = max(1, int(n_total * train_ratio))
    n_val = max(1, int(n_total * val_ratio)) if n_total >= 3 else 0
    if n_train + n_val > n_total:
        n_val = max(0, n_total - n_train)

    splits = {
        "train": pairs[:n_train],
        "val": pairs[n_train : n_train + n_val],
        "test": pairs[n_train + n_val :],
    }

    for split_name, items in splits.items():
        img_dest = dataset_dir / "images" / split_name
        lbl_dest = dataset_dir / "labels" / split_name
        img_dest.mkdir(parents=True, exist_ok=True)
        lbl_dest.mkdir(parents=True, exist_ok=True)
        for img_src, lbl_src in items:
            shutil.copy2(img_src, img_dest / img_src.name)
            shutil.copy2(lbl_src, lbl_dest / lbl_src.name)

    yaml_path = write_data_yaml(dataset_dir)
    print(f"Dataset split complete ({n_total} pairs) -> {yaml_path}")
    validate_dataset(dataset_dir)


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare and validate custom YOLO dataset.")
    parser.add_argument(
        "--mode",
        choices=["validate", "split"],
        default="validate",
        help="Validate existing dataset or split a raw dataset.",
    )
    parser.add_argument(
        "--source",
        type=Path,
        default=None,
        help="Source directory containing images/ and labels/ (required for --mode split).",
    )
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=DEFAULT_DATASET_DIR,
        help="Target YOLO dataset directory.",
    )
    parser.add_argument("--train-ratio", type=float, default=0.8)
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.mode == "split":
        if args.source is None:
            parser.error("--source is required when --mode split is selected.")
        split_raw_dataset(
            args.source,
            args.dataset_dir,
            train_ratio=args.train_ratio,
            val_ratio=args.val_ratio,
            seed=args.seed,
        )
    else:
        write_data_yaml(args.dataset_dir)
        validate_dataset(args.dataset_dir)


if __name__ == "__main__":
    main()
