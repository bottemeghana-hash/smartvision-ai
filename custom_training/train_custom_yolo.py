"""Train a custom 6-class YOLO model (pen, pencil, keys, calculator, comb, glasses) for SmartVision AI.

Works both locally and on Google Colab GPU. Example:
    python train_custom_yolo.py --model yolov8n.pt --imgsz 640 --epochs 60 --batch 16
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import shutil

SCRIPT_DIR = Path(__file__).resolve().parent
os.environ.setdefault("YOLO_CONFIG_DIR", str(SCRIPT_DIR.parent / "backend" / ".ultralytics"))

import torch
from ultralytics import YOLO

DEFAULT_DATA_YAML = SCRIPT_DIR / "dataset" / "data.yaml"
DEFAULT_EXPORT_PATH = SCRIPT_DIR.parent / "backend" / "models" / "best.pt"


def resolve_device(requested: str) -> str:
    """Pick CUDA device 0 if available when set to 'auto', else CPU."""
    if requested != "auto":
        return requested
    return "0" if torch.cuda.is_available() else "cpu"


def train_model(
    *,
    data_yaml: Path,
    model_weights: str,
    imgsz: int,
    epochs: int,
    batch: int,
    device: str,
    project_dir: Path,
    run_name: str,
    export_path: Path,
) -> Path:
    """Run Ultralytics YOLO training and copy the resulting best.pt weights."""
    if not data_yaml.exists():
        raise FileNotFoundError(f"Dataset config not found: {data_yaml}")

    chosen_device = resolve_device(device)
    print(
        f"Starting training | model={model_weights} | imgsz={imgsz} | "
        f"epochs={epochs} | batch={batch} | device={chosen_device}"
    )

    model = YOLO(model_weights)
    results = model.train(
        data=str(data_yaml.resolve()),
        imgsz=imgsz,
        epochs=epochs,
        batch=batch,
        device=chosen_device,
        project=str(project_dir),
        name=run_name,
        exist_ok=True,
        patience=20,
    )

    save_dir = Path(getattr(results, "save_dir", project_dir / run_name))
    trained_best = save_dir / "weights" / "best.pt"
    if not trained_best.exists():
        raise FileNotFoundError(f"Expected trained weights not found at {trained_best}")

    export_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(trained_best, export_path)
    print(f"Training complete! Copied best.pt -> {export_path}")
    return export_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train custom 4-class YOLO detector (pen, pencil, keys, calculator)."
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=DEFAULT_DATA_YAML,
        help="Path to YOLO data.yaml",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="yolov8n.pt",
        choices=["yolov8n.pt", "yolov8s.pt", "yolov8m.pt", "yolo11n.pt", "yolo11s.pt"],
        help="Pretrained YOLO base weights",
    )
    parser.add_argument("--imgsz", type=int, default=640, help="Training image size")
    parser.add_argument("--epochs", type=int, default=60, help="Number of epochs")
    parser.add_argument("--batch", type=int, default=16, help="Batch size")
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="Compute device ('auto', 'cpu', or '0')",
    )
    parser.add_argument(
        "--project",
        type=Path,
        default=SCRIPT_DIR / "runs",
        help="Directory to save YOLO training runs",
    )
    parser.add_argument("--name", type=str, default="smartvision_4class")
    parser.add_argument(
        "--export",
        type=Path,
        default=DEFAULT_EXPORT_PATH,
        help="Destination path to copy best.pt",
    )
    args = parser.parse_args()

    train_model(
        data_yaml=args.data,
        model_weights=args.model,
        imgsz=args.imgsz,
        epochs=args.epochs,
        batch=args.batch,
        device=args.device,
        project_dir=args.project,
        run_name=args.name,
        export_path=args.export,
    )


if __name__ == "__main__":
    main()
