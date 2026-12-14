# SmartVision AI — Real-Time Hybrid Object Detection Dashboard

An end-to-end AI computer vision web application for **real-time object detection** using **YOLOv8**, **YOLO-World (Open-Vocabulary Detection)**, **FastAPI**, **OpenCV**, **React + Vite**, and optional **Google Gemini** multimodal scene explanations—engineered to run smoothly on CPU-only laptops (8 GB RAM).

---

## Key Features

- **Live Webcam Object Detection:** Streams webcam frames (`5–10 FPS` configurable pacing) via `getUserMedia()` with synchronized `<canvas>` bounding-box overlays, class labels, and confidence percentages.
- **Start & Stop Camera Controls:** Clean camera startup with permission/hardware error handling (`NotAllowedError`, `NotFoundError`, `NotReadableError`) and full resource cleanup on stop.
- **1-Click Model Switcher:**
  - **YOLOv8n (`yolov8n.pt`) + Desk Filter:** Fast detection across 80 COCO classes (`person`, `cell phone`, `laptop`, `bottle`, `cup`, `book`, `chair`, etc.) with an optional live **Desk Filter** toggle to suppress out-of-context classes (`refrigerator`, `toothbrush`, vehicles, wildlife) during webcam sessions.
  - **YOLO-World (`yolov8s-worldv2.pt`):** Open-vocabulary detection via CLIP text prompts with **42 configurable everyday classes** (auto-tuning to a focused 10-class preset at `25%` confidence when switched on, plus custom prompt input in the UI).
- **Hybrid Detection Pipeline & Duplicate Suppression:** Supports running a custom-trained 6-class YOLO model (`pen`, `pencil`, `keys`, `calculator`, `comb`, `glasses`) alongside general YOLO with IoU-based conflict resolution (`merge_hybrid_detections()`).
- **Image Upload & Annotation:** Upload any photo (`POST /detect-image`) to inspect server-rendered bounding boxes, object counts, and latency metrics.
- **Optional Gemini AI Identification & Explanation:** Click **Identify Snapshot (Gemini)** during live webcam detection or **AI Image Explanation** on uploaded images (`POST /explain-image`) to get an accurate natural-language identification powered by Google Gemini—keeping live webcam streaming 100% local.
- **Live Analytics & Debug Telemetry:** Total Objects Detected KPI, Object Categories counter, Detection Results panel, Raw Prediction Debug panel (`Accepted` vs. `Filtered`), Detection History, and backend RAM/CPU telemetry.

---

## Architecture

```mermaid
flowchart LR
    U["User Browser (React + Vite :5173)"] -->|"Webcam JPEG (5-10 FPS) / Image Upload"| API["FastAPI Backend (:8000)"]
    U -->|"POST /classes or /model"| API
    API -->|"Inference (torch.inference_mode, CPU)"| DET["ObjectDetector"]
    DET -->|"Open-Vocab / Fast COCO"| YW["YOLOWorld / YOLOv8n"]
    DET -->|"Optional Specialized 6-Class"| CUST["Custom YOLO (best.pt)"]
    YW --> MERGE["IoU Hybrid Merge & Dedup"]
    CUST --> MERGE
    MERGE -->|"Boxes, Counts, Debug Scores"| API
    API -->|"Optional Upload Only"| GEM["Google Gemini API"]
    API -->|"JSON + Annotated JPEG"| U
```

### Project Structure

```text
smartvision-ai/
├── backend/
│   ├── app/
│   │   ├── __init__.py
│   │   ├── main.py                  # FastAPI app, CORS, startup/shutdown lifecycle
│   │   ├── routes.py                # /health, /detect, /detect-image, /classes, /model, /detection-history, /explain-image
│   │   ├── detector.py              # Hybrid YOLO-World / YOLOv8n engine, IoU dedup, OpenCV annotation
│   │   ├── classes_config.py        # Configurable class loader
│   │   ├── everyday_classes.json    # Categorized open-vocabulary text prompts
│   │   └── gemini_service.py        # Optional Google Gemini image explanation service
│   ├── models/                      # Place optional custom-trained best.pt here
│   ├── requirements.txt
│   └── .env.example
├── custom_training/
│   ├── dataset/
│   │   ├── data.yaml                # 6-class YOLO dataset config (pen, pencil, keys, calculator, comb, glasses)
│   │   ├── images/{train,val,test}/
│   │   └── labels/{train,val,test}/
│   ├── prepare_dataset.py           # Dataset validation & 80/10/10 train/val/test splitter
│   ├── train_custom_yolo.py         # Configurable YOLO training script
│   ├── SmartVision_Custom_Training_Colab.ipynb  # Google Colab T4 GPU notebook
│   └── README.md
├── frontend/
│   ├── src/
│   │   ├── components/              # Header, CameraStage, StatsCards, ClassSelectorPanel, DebugPanel, HistoryPanel
│   │   ├── pages/Dashboard.jsx
│   │   ├── services/api.js
│   │   ├── utils/colors.js
│   │   ├── App.jsx
│   │   └── main.jsx
│   ├── index.html
│   ├── vite.config.js
│   └── package.json
├── docs/screenshots/                # Dashboard and sample detection screenshots
├── .gitignore
└── README.md
```

---

## Technologies Used

- **Backend:** Python 3.12, FastAPI, Uvicorn, OpenCV, NumPy, Pillow, Pydantic, `psutil`, `python-dotenv`
- **AI / Computer Vision:** Ultralytics (`YOLOv8n` & `YOLOWorld v2`), PyTorch (CPU), OpenAI CLIP (`ViT-B/32`), Google GenAI SDK (`google-genai`)
- **Frontend:** React 18, Vite 6, Lucide React, HTML5 `<video>` / `<canvas>`, CSS3

---

## Installation Instructions

### Prerequisites
- Python **3.10–3.12** (tested on Python `3.12.10`)
- Node.js **18+** and npm (tested on Node `v22.15.1`)
- Git

### 1. Clone the Repository
```bash
git clone <your-github-repo-url>
cd smartvision-ai
```

### 2. Backend Setup (Python Virtual Environment)
```powershell
cd backend
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# Install CPU-only PyTorch first (recommended for laptops without NVIDIA GPU)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu

# Install backend dependencies
pip install -r requirements.txt
```

### 3. Configure Environment Variables (Optional Gemini Key)
```powershell
copy .env.example .env
```
Edit `backend/.env` and optionally add your key from [Google AI Studio](https://aistudio.google.com/):
```env
GEMINI_API_KEY=your_gemini_api_key_here
GEMINI_MODEL=gemini-3.5-flash-lite
YOLO_MODEL=yolov8n.pt
CONFIDENCE_THRESHOLD=0.40
YOLO_IMGSZ=416
```
> **Security Note:** Never commit `backend/.env` or API keys to GitHub. `.gitignore` already excludes `.env` files.

### 4. Frontend Setup
```powershell
cd ..\frontend
npm install
```

---

## How to Run

Open two terminals:

**Terminal 1 — FastAPI Backend (`http://127.0.0.1:8000`):**
```powershell
cd backend
.\.venv\Scripts\uvicorn app.main:app --host 127.0.0.1 --port 8000
```
*Interactive API docs are available at `http://127.0.0.1:8000/docs`.*

**Terminal 2 — React + Vite Frontend (`http://127.0.0.1:5173`):**
```powershell
cd frontend
npm run dev
```

Open **`http://127.0.0.1:5173/`** in Chrome or Edge.

---

## Model Information & CPU Benchmarks

| Model | Type | Classes | CPU Latency (`imgsz=416`) | Best Use Case |
| :--- | :--- | :---: | :---: | :--- |
| `yolov8n.pt` | Closed-set COCO | 80 | ~40–90 ms | Fast, low-false-positive webcam detection (`person`, `cell phone`, `laptop`, `bottle`, `cup`) |
| `yolov8s-worldv2.pt` | Open-vocabulary (CLIP) | 42 configurable | `~87–228 ms` (10 focused) | Custom everyday text prompts (`glasses`, `comb`, `bottle`, etc.) selectable live in the dashboard |
| `models/best.pt` *(optional)* | Custom fine-tuned YOLO | 6 (`pen`, `pencil`, `keys`, `calculator`, `comb`, `glasses`) | ~40–80 ms | Hybrid merge alongside YOLO via [Google Colab Notebook](custom_training/SmartVision_Custom_Training_Colab.ipynb) |

- **8 GB Laptop Optimization:** Uses `torch.inference_mode()`, `gc.collect()` after CLIP text encoding (`~572–576 MB` steady-state RSS RAM), `imgsz=416` default, and `5–10 FPS` (`8 FPS` default) webcam frame pacing.

---

## Screenshots

### SmartVision AI Dashboard (Image Detection, Counts & History)
![SmartVision AI Dashboard](docs/screenshots/dashboard_demo.png)

### Annotated Street Detection Sample (`bus: 1`, `person: 3`)
![Annotated Street Detection Output](docs/screenshots/detection_sample.jpg)

---

## Future Improvements

- Train and deploy the custom 6-class `best.pt` weights (`pen`, `pencil`, `keys`, `calculator`, `comb`, `glasses`) via `custom_training/SmartVision_Custom_Training_Colab.ipynb` to activate full Hybrid Mode.
- Export models to **ONNX Runtime** / **OpenVINO** for even faster Intel/AMD CPU inference.
- Persist detection history in **SQLite** or **PostgreSQL** instead of in-memory storage.
- Add WebSocket streaming for sub-frame overhead reduction during high-FPS detection.
