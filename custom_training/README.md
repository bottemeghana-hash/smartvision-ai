# Custom 4-Class YOLO Training (`pen`, `pencil`, `keys`, `calculator`)

SmartVision AI uses a **Hybrid Detection Architecture**:
- **General Model (`yolov8s-worldv2.pt`):** Detects everyday objects via open-vocabulary text prompts.
- **Custom Model (`backend/models/best.pt`):** Dedicated 4-class YOLO detector trained specifically for `pen`, `pencil`, `keys`, and `calculator`.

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
