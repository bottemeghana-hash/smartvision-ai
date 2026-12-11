# Custom 6-Class YOLO Training (`pen`, `pencil`, `keys`, `calculator`, `comb`, `glasses`)

SmartVision AI uses a **Hybrid Detection Architecture**:
- **General Model (`yolov8n.pt` / `yolov8s-worldv2.pt`):** Detects everyday objects out of the box.
- **Custom Model (`backend/models/best.pt`):** Dedicated 6-class YOLO detector trained specifically for `pen`, `pencil`, `keys`, `calculator`, `comb`, and `glasses`.

## 1. Dataset Structure

```text
custom_training/dataset/
├── data.yaml
├── images/
│   ├── train/
│   ├── val/
│   └── test/
└── labels/
    ├── train/
    ├── val/
    └── test/
```

Each `.txt` label file must use YOLO format (`class_id x_center y_center width height`, normalized `0.0–1.0`):
- `0`: `pen`
- `1`: `pencil`
- `2`: `keys`
- `3`: `calculator`
- `4`: `comb`
- `5`: `glasses`

## 2. Prepare & Validate Dataset

```powershell
# Split a raw folder containing images/ and labels/ into 80/10/10 train/val/test
python prepare_dataset.py --mode split --source path\to\raw_dataset

# Or validate an already-split dataset
python prepare_dataset.py --mode validate
```

## 3. Train Locally or on Google Colab

**Google Colab (Recommended — Free T4 GPU):**
Upload `SmartVision_Custom_Training_Colab.ipynb` to Google Colab, upload your zipped `dataset/`, run all cells, and place the downloaded `best.pt` into `backend/models/best.pt`.

**Local CLI:**
```powershell
..\backend\.venv\Scripts\python.exe train_custom_yolo.py --model yolov8n.pt --imgsz 640 --epochs 60 --batch 16
```

Once `backend/models/best.pt` exists, restart the FastAPI backend—SmartVision AI automatically activates **Hybrid Mode**!
