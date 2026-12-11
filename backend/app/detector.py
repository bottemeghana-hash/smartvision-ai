"""Hybrid YOLO-World + Custom YOLO object detection engine, annotation, and history."""

from __future__ import annotations

import base64
from collections import Counter, deque
from datetime import datetime, timezone
import gc
from io import BytesIO
import os
from pathlib import Path
import threading
import time
from typing import Any
from uuid import uuid4

# Keep Ultralytics settings inside the backend directory so restricted/sandboxed
# environments do not fail trying to read AppData/Roaming/Ultralytics.
_BACKEND_ROOT = Path(__file__).resolve().parent.parent
os.environ.setdefault("YOLO_CONFIG_DIR", str(_BACKEND_ROOT / ".ultralytics"))

import cv2
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError
import psutil
import torch
from ultralytics import YOLO, YOLOWorld

from app.classes_config import get_default_classes

DEFAULT_MODEL_NAME = "yolov8n.pt"
DEFAULT_CUSTOM_MODEL_NAME = "models/best.pt"
DEFAULT_CONFIDENCE = 0.40
DEFAULT_IMGSZ = 416
DEBUG_CONFIDENCE_FLOOR = 0.10
MAX_DEBUG_PREDICTIONS = 5
MAX_HISTORY_ITEMS = 100
DEDUP_IOU_THRESHOLD = 0.65
HYBRID_CONFLICT_IOU = 0.55

# Labels where general YOLO models frequently collide with our 6 specialized classes
GENERAL_AMBIGUOUS_LABELS = frozenset(
    {
        "scissors",
        "banana",
        "keyboard",
        "pen",
        "pencil",
        "keys",
        "calculator",
        "comb",
        "glasses",
        "phone",
        "toothbrush",
    }
)

# Large appliances, vehicles, wildlife, and bathroom items that frequently cause
# false positives (e.g. comb -> refrigerator/toothbrush) on a desk webcam view
NON_DESK_COCO_LABELS = frozenset(
    {
        "airplane",
        "bus",
        "train",
        "truck",
        "boat",
        "traffic light",
        "fire hydrant",
        "stop sign",
        "parking meter",
        "bench",
        "bird",
        "cat",
        "dog",
        "horse",
        "sheep",
        "cow",
        "elephant",
        "bear",
        "zebra",
        "giraffe",
        "skis",
        "snowboard",
        "surfboard",
        "skateboard",
        "kite",
        "microwave",
        "oven",
        "toaster",
        "sink",
        "refrigerator",
        "toilet",
        "toothbrush",
        "hair drier",
    }
)

# High-contrast BGR colors for bounding boxes
BOX_PALETTE_BGR: tuple[tuple[int, int, int], ...] = (
    (255, 178, 56),   # Electric cyan-blue
    (129, 212, 80),   # Emerald green
    (98, 120, 255),   # Coral red-orange
    (246, 130, 180),  # Violet-pink
    (64, 215, 255),   # Amber gold
    (60, 180, 255),   # Warm tangerine
    (168, 114, 255),  # Rose magenta
    (132, 232, 180),  # Mint green
)


def _resolve_model_path(model_name: str, *, allow_nested_relative: bool = False) -> str:
    """Resolve model paths consistently relative to backend root."""
    path = Path(model_name)
    if path.is_absolute():
        return model_name
    if allow_nested_relative or len(path.parts) == 1:
        return str(_BACKEND_ROOT / path)
    return model_name


def _color_for_label(label: str, class_id: int) -> tuple[int, int, int]:
    """Return a deterministic BGR color based on label text."""
    digest = sum((idx + 1) * ord(ch) for idx, ch in enumerate(label)) if label else class_id
    return BOX_PALETTE_BGR[digest % len(BOX_PALETTE_BGR)]


def _normalize_names(raw_names: Any) -> dict[int, str]:
    """Normalize Ultralytics model.names (dict or list) into {int: str}."""
    if isinstance(raw_names, dict):
        return {int(k): str(v) for k, v in raw_names.items()}
    if isinstance(raw_names, (list, tuple)):
        return {idx: str(name) for idx, name in enumerate(raw_names)}
    return {}


def _compute_iou(box_a: list[float], box_b: list[float]) -> float:
    """Compute Intersection over Union between two [x1, y1, x2, y2] boxes."""
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)
    inter_w = max(0.0, inter_x2 - inter_x1)
    inter_h = max(0.0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h
    if inter_area <= 0.0:
        return 0.0
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter_area
    return inter_area / union if union > 0.0 else 0.0


def merge_hybrid_detections(
    general_boxes: list[dict[str, Any]],
    custom_boxes: list[dict[str, Any]],
    *,
    conflict_iou: float = HYBRID_CONFLICT_IOU,
    dedup_iou: float = DEDUP_IOU_THRESHOLD,
) -> list[dict[str, Any]]:
    """Combine YOLO-World and custom YOLO predictions without duplicate overlaps.

    When a specialized custom-yolo box overlaps a yolo-world box:
    - Prefer custom-yolo if its confidence is at least (general_conf - 0.15) or if
      yolo-world predicted a known ambiguous class (e.g. scissors/banana/keyboard).
    - Otherwise keep the higher-confidence box and suppress overlapping duplicates.
    """
    sorted_general = sorted(general_boxes, key=lambda b: b["confidence"], reverse=True)
    sorted_custom = sorted(custom_boxes, key=lambda b: b["confidence"], reverse=True)
    suppressed_general: set[int] = set()
    kept_custom: list[dict[str, Any]] = []

    for c_box in sorted_custom:
        if any(_compute_iou(c_box["bbox"], kept["bbox"]) >= dedup_iou for kept in kept_custom):
            continue

        custom_blocked = False
        for g_idx, g_box in enumerate(sorted_general):
            if g_idx in suppressed_general:
                continue
            iou = _compute_iou(c_box["bbox"], g_box["bbox"])
            if iou < conflict_iou:
                continue

            is_ambiguous = g_box["label"].lower() in GENERAL_AMBIGUOUS_LABELS
            if is_ambiguous or c_box["confidence"] >= g_box["confidence"] - 0.15:
                suppressed_general.add(g_idx)
            else:
                custom_blocked = True
                break

        if not custom_blocked:
            kept_custom.append(c_box)

    merged: list[dict[str, Any]] = list(kept_custom)
    for g_idx, g_box in enumerate(sorted_general):
        if g_idx in suppressed_general:
            continue
        if any(_compute_iou(g_box["bbox"], kept["bbox"]) >= dedup_iou for kept in merged):
            continue
        merged.append(g_box)

    merged.sort(key=lambda b: b["confidence"], reverse=True)
    for idx, box in enumerate(merged):
        box["id"] = idx
    return merged


class ObjectDetector:
    """Thread-safe hybrid detector combining YOLO-World and an optional custom YOLO model."""

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL_NAME,
        custom_model_name: str = DEFAULT_CUSTOM_MODEL_NAME,
        enable_custom_model: bool = True,
        confidence_threshold: float = DEFAULT_CONFIDENCE,
        imgsz: int = DEFAULT_IMGSZ,
        max_history: int = MAX_HISTORY_ITEMS,
    ) -> None:
        self.model_name = model_name
        self.model_path = _resolve_model_path(model_name, allow_nested_relative=True)
        self.is_open_vocabulary = "world" in model_name.lower()

        self.enable_custom_model = enable_custom_model
        self.custom_model_name = custom_model_name
        self.custom_model_path = _resolve_model_path(
            custom_model_name, allow_nested_relative=True
        )
        self.custom_model: YOLO | None = None
        self.custom_loaded = False
        self.custom_load_error: str | None = None
        self.custom_class_names: dict[int, str] = {}

        self.confidence_threshold = confidence_threshold
        self.imgsz = imgsz
        self.model: YOLO | YOLOWorld | None = None
        self.categories, default_classes = get_default_classes()
        self.all_configured_classes: list[str] = list(default_classes)
        self.active_classes: list[str] = list(default_classes)
        self.class_names: dict[int, str] = {}
        self.is_loaded = False
        self.load_error: str | None = None
        self._history: deque[dict[str, Any]] = deque(maxlen=max_history)
        self._lock = threading.Lock()
        self._inference_lock = threading.Lock()
        self._process = psutil.Process()

    def get_memory_rss_mb(self) -> float:
        """Return current backend process resident memory in MB."""
        return round(self._process.memory_info().rss / 1048576.0, 1)

    def load_model(self) -> None:
        """Load YOLO-World once on CPU with inference_mode to minimize RAM."""
        with self._lock:
            # Cap CPU threads so Windows UI and browser remain responsive on 8 GB laptops
            cpu_count = os.cpu_count() or 4
            torch.set_num_threads(min(4, cpu_count))

            if not self.is_loaded or self.model is None:
                try:
                    if self.is_open_vocabulary:
                        model: YOLO | YOLOWorld = YOLOWorld(self.model_path)
                        with torch.inference_mode():
                            model.set_classes(self.active_classes)
                        gc.collect()
                    else:
                        model = YOLO(self.model_path)

                    dummy = np.zeros((64, 64, 3), dtype=np.uint8)
                    with torch.inference_mode():
                        model.predict(
                            source=dummy,
                            conf=self.confidence_threshold,
                            imgsz=min(self.imgsz, 320),
                            device="cpu",
                            verbose=False,
                        )
                    self.model = model
                    self.class_names = _normalize_names(getattr(model, "names", {}))
                    self.is_loaded = True
                    self.load_error = None
                except Exception as exc:
                    self.is_loaded = False
                    self.load_error = str(exc)
                    raise

            # Load optional custom 6-class weights only when enabled and present on disk
            custom_path = Path(self.custom_model_path)
            if self.enable_custom_model and custom_path.is_file() and not self.custom_loaded:
                try:
                    custom_model = YOLO(str(custom_path))
                    dummy = np.zeros((64, 64, 3), dtype=np.uint8)
                    with torch.inference_mode():
                        custom_model.predict(
                            source=dummy,
                            conf=self.confidence_threshold,
                            imgsz=min(self.imgsz, 320),
                            device="cpu",
                            verbose=False,
                        )
                    self.custom_model = custom_model
                    self.custom_class_names = _normalize_names(
                        getattr(custom_model, "names", {})
                    )
                    self.custom_loaded = True
                    self.custom_load_error = None
                except Exception as exc:
                    self.custom_model = None
                    self.custom_loaded = False
                    self.custom_load_error = str(exc)

    def unload_models(self) -> None:
        """Release loaded AI models and reclaim memory cleanly on shutdown."""
        with self._lock, self._inference_lock:
            self.model = None
            self.custom_model = None
            self.is_loaded = False
            self.custom_loaded = False
            self.class_names = {}
            self.custom_class_names = {}
            gc.collect()

    def switch_model(self, model_name: str) -> None:
        """Unload current model to keep RAM low and load the requested model."""
        allowed = {"yolov8n.pt", "yolov8s-worldv2.pt"}
        chosen = model_name.strip()
        if chosen not in allowed:
            raise ValueError(f"Unsupported model '{chosen}'. Choose from {sorted(allowed)}.")
        if chosen == self.model_name and self.is_loaded:
            return

        self.unload_models()
        self.model_name = chosen
        self.model_path = _resolve_model_path(chosen, allow_nested_relative=True)
        self.is_open_vocabulary = "world" in chosen.lower()
        self.load_model()

    def set_classes(self, classes: list[str]) -> list[str]:
        """Update active open-vocabulary text prompts cleanly without reloading weights."""
        cleaned: list[str] = []
        seen: set[str] = set()
        for item in classes:
            label = str(item).strip()
            if label and label.lower() not in seen:
                seen.add(label.lower())
                cleaned.append(label)

        if not cleaned:
            raise ValueError("At least one object class must be selected.")
        if len(cleaned) > 120:
            raise ValueError("Maximum of 120 active classes is supported at once.")

        if not self.is_loaded or self.model is None:
            self.active_classes = cleaned
            self.load_model()
            return list(self.active_classes)

        if not self.is_open_vocabulary:
            raise ValueError(
                f"Model '{self.model_name}' is a fixed-class model and does not support dynamic text prompts."
            )

        with self._inference_lock:
            if cleaned != self.active_classes:
                assert isinstance(self.model, YOLOWorld)
                with torch.inference_mode():
                    self.model.set_classes(cleaned)
                gc.collect()
                self.active_classes = cleaned
                self.class_names = _normalize_names(getattr(self.model, "names", cleaned))

        return list(self.active_classes)

    @staticmethod
    def decode_image(image_bytes: bytes) -> np.ndarray:
        """Decode raw image bytes (JPEG, PNG, WebP, etc.) into a BGR NumPy array."""
        if not image_bytes:
            raise ValueError("Uploaded image file is empty.")

        np_buffer = np.frombuffer(image_bytes, dtype=np.uint8)
        image_bgr = cv2.imdecode(np_buffer, cv2.IMREAD_COLOR)
        if image_bgr is not None and image_bgr.size > 0:
            return image_bgr

        try:
            with Image.open(BytesIO(image_bytes)) as pil_img:
                pil_img = ImageOps.exif_transpose(pil_img).convert("RGB")
                rgb_array = np.asarray(pil_img, dtype=np.uint8)
                return cv2.cvtColor(rgb_array, cv2.COLOR_RGB2BGR)
        except (UnidentifiedImageError, OSError, ValueError, ImportError) as exc:
            raise ValueError("Invalid or unsupported image file.") from exc

    @staticmethod
    def encode_image_base64(image_bgr: np.ndarray, quality: int = 85) -> str:
        """Encode a BGR image as a JPEG base64 data URL."""
        ok, encoded = cv2.imencode(
            ".jpg",
            image_bgr,
            [int(cv2.IMWRITE_JPEG_QUALITY), quality],
        )
        if not ok:
            raise RuntimeError("Failed to encode annotated image.")
        b64_str = base64.b64encode(encoded.tobytes()).decode("ascii")
        return f"data:image/jpeg;base64,{b64_str}"

    @staticmethod
    def draw_detections(
        image_bgr: np.ndarray,
        detections: list[dict[str, Any]],
    ) -> np.ndarray:
        """Draw bounding boxes and confidence labels onto a copy of the image."""
        annotated = image_bgr.copy()
        height, width = annotated.shape[:2]
        scale_base = max(0.5, min(height, width) / 720.0)
        thickness = max(2, int(round(2.5 * scale_base)))
        font_scale = max(0.5, 0.65 * scale_base)
        font_thickness = max(1, int(round(1.8 * scale_base)))

        for det in detections:
            x1, y1, x2, y2 = (int(round(v)) for v in det["bbox"])
            color = _color_for_label(det["label"], det["class_id"])
            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, thickness)

            caption = f"{det['label']} {det['confidence_pct']:.1f}%"
            (text_w, text_h), baseline = cv2.getTextSize(
                caption,
                cv2.FONT_HERSHEY_SIMPLEX,
                font_scale,
                font_thickness,
            )

            pad_x = 6
            pad_y = 4
            pill_w = text_w + pad_x * 2
            pill_h = text_h + baseline + pad_y * 2
            pill_top = max(0, y1 - pill_h)
            pill_bottom = pill_top + pill_h
            pill_left = max(0, min(x1, width - pill_w))
            pill_right = min(width, pill_left + pill_w)

            cv2.rectangle(
                annotated,
                (pill_left, pill_top),
                (pill_right, pill_bottom),
                color,
                -1,
            )

            luminance = 0.114 * color[0] + 0.587 * color[1] + 0.299 * color[2]
            text_color = (15, 23, 42) if luminance > 150 else (255, 255, 255)
            cv2.putText(
                annotated,
                caption,
                (pill_left + pad_x, pill_bottom - baseline - pad_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                font_scale,
                text_color,
                font_thickness,
                cv2.LINE_AA,
            )

        return annotated

    @staticmethod
    def _extract_predictions(
        results: Any,
        *,
        class_names: dict[int, str],
        source_model: str,
        conf_threshold: float,
        width: int,
        height: int,
        blocked_labels: frozenset[str] = frozenset(),
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        """Parse Ultralytics prediction boxes into accepted and raw debug lists."""
        accepted_list: list[dict[str, Any]] = []
        raw_debug_list: list[dict[str, Any]] = []

        if not results or results[0].boxes is None:
            return accepted_list, raw_debug_list

        boxes = results[0].boxes
        xyxy_list = boxes.xyxy.cpu().tolist()
        conf_list = boxes.conf.cpu().tolist()
        cls_list = boxes.cls.cpu().tolist()

        raw_items = sorted(
            zip(xyxy_list, conf_list, cls_list),
            key=lambda item: item[1],
            reverse=True,
        )

        for raw_idx, (coords, score_raw, cls_raw) in enumerate(raw_items):
            score = float(score_raw)
            cls_id = int(cls_raw)
            label = class_names.get(cls_id, f"class_{cls_id}")
            x1, y1, x2, y2 = (float(c) for c in coords)
            accepted = (score >= conf_threshold) and (label not in blocked_labels)

            payload = {
                "id": raw_idx,
                "class_id": cls_id,
                "label": label,
                "source_model": source_model,
                "confidence": round(score, 4),
                "confidence_pct": round(score * 100.0, 1),
                "bbox": [round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)],
                "bbox_norm": [
                    round(x1 / width, 4),
                    round(y1 / height, 4),
                    round(x2 / width, 4),
                    round(y2 / height, 4),
                ],
            }
            raw_debug_list.append({**payload, "accepted": accepted})
            if accepted:
                accepted_list.append(payload)

        return accepted_list, raw_debug_list

    def detect_frame(
        self,
        image_bgr: np.ndarray,
        confidence: float | None = None,
        imgsz: int | None = None,
        include_annotated: bool = False,
        source: str = "webcam",
        filename: str | None = None,
        record_history: bool = False,
        desk_mode: bool = False,
    ) -> dict[str, Any]:
        """Run hybrid YOLO-World + custom YOLO inference and return merged results."""
        if not self.is_loaded or self.model is None:
            raise RuntimeError(
                self.load_error or "Object detection model is not loaded yet."
            )

        conf = self.confidence_threshold if confidence is None else float(confidence)
        if not 0.05 <= conf <= 0.99:
            raise ValueError("Confidence threshold must be between 0.05 and 0.99.")

        target_imgsz = self.imgsz if imgsz is None else int(imgsz)
        if not 160 <= target_imgsz <= 1280:
            raise ValueError("Image size (imgsz) must be between 160 and 1280.")

        height, width = image_bgr.shape[:2]
        predict_conf = min(conf, DEBUG_CONFIDENCE_FLOOR)
        start_time = time.perf_counter()

        models_used = [self.model_name]
        with self._inference_lock, torch.inference_mode():
            general_results = self.model.predict(
                source=image_bgr,
                conf=predict_conf,
                imgsz=target_imgsz,
                device="cpu",
                verbose=False,
            )
            custom_results = None
            if self.custom_loaded and self.custom_model is not None:
                models_used.append(Path(self.custom_model_path).name)
                custom_results = self.custom_model.predict(
                    source=image_bgr,
                    conf=predict_conf,
                    imgsz=target_imgsz,
                    device="cpu",
                    verbose=False,
                )

        inference_ms = round((time.perf_counter() - start_time) * 1000.0, 2)
        estimated_fps = round(1000.0 / inference_ms, 2) if inference_ms > 0 else 0.0

        general_blocked = (
            NON_DESK_COCO_LABELS
            if (desk_mode and not self.is_open_vocabulary)
            else frozenset()
        )
        general_accepted, general_debug = self._extract_predictions(
            general_results,
            class_names=self.class_names,
            source_model="yolo-world",
            conf_threshold=conf,
            width=width,
            height=height,
            blocked_labels=general_blocked,
        )
        custom_accepted, custom_debug = self._extract_predictions(
            custom_results,
            class_names=self.custom_class_names,
            source_model="custom-yolo",
            conf_threshold=conf,
            width=width,
            height=height,
        )

        detections = merge_hybrid_detections(general_accepted, custom_accepted)
        combined_debug = sorted(
            custom_debug + general_debug,
            key=lambda item: item["confidence"],
            reverse=True,
        )[:MAX_DEBUG_PREDICTIONS]

        no_confident_detection = len(detections) == 0
        counter = Counter(det["label"] for det in detections)
        counts = dict(sorted(counter.items(), key=lambda item: (-item[1], item[0])))
        timestamp = datetime.now(timezone.utc).isoformat()

        annotated_image: str | None = None
        if include_annotated:
            annotated_bgr = self.draw_detections(image_bgr, detections)
            annotated_image = self.encode_image_base64(annotated_bgr)

        if record_history and (source != "webcam" or len(detections) > 0):
            self._append_history(
                timestamp=timestamp,
                source=source,
                filename=filename,
                total_objects=len(detections),
                counts=counts,
                detections=detections,
                inference_time_ms=inference_ms,
            )

        return {
            "model_name": " + ".join(models_used),
            "models_used": models_used,
            "detections": detections,
            "debug_predictions": combined_debug,
            "total_objects": len(detections),
            "counts": counts,
            "no_confident_detection": no_confident_detection,
            "inference_time_ms": inference_ms,
            "estimated_fps": estimated_fps,
            "imgsz": target_imgsz,
            "image_width": width,
            "image_height": height,
            "confidence_threshold": conf,
            "active_classes_count": len(self.class_names) + len(self.custom_class_names),
            "timestamp": timestamp,
            "filename": filename,
            "annotated_image": annotated_image,
        }

    def _append_history(
        self,
        *,
        timestamp: str,
        source: str,
        filename: str | None,
        total_objects: int,
        counts: dict[str, int],
        detections: list[dict[str, Any]],
        inference_time_ms: float,
    ) -> None:
        """Store a compact detection summary in the thread-safe history deque."""
        entry = {
            "id": str(uuid4())[:8],
            "timestamp": timestamp,
            "source": source,
            "filename": filename,
            "total_objects": total_objects,
            "counts": counts,
            "top_objects": [
                {"label": det["label"], "confidence_pct": det["confidence_pct"]}
                for det in detections[:5]
            ],
            "inference_time_ms": inference_time_ms,
        }
        with self._lock:
            self._history.appendleft(entry)

    def get_history(self, limit: int = 20) -> list[dict[str, Any]]:
        """Return the most recent detection history entries."""
        with self._lock:
            return list(self._history)[:limit]

    def history_count(self) -> int:
        """Return the number of entries currently stored in detection history."""
        with self._lock:
            return len(self._history)

    def clear_history(self) -> int:
        """Clear stored detection history and return how many items were removed."""
        with self._lock:
            count = len(self._history)
            self._history.clear()
            return count


_detector_instance: ObjectDetector | None = None
_detector_init_lock = threading.Lock()


def configure_detector(
    model_name: str = DEFAULT_MODEL_NAME,
    custom_model_name: str = DEFAULT_CUSTOM_MODEL_NAME,
    enable_custom_model: bool = True,
    confidence_threshold: float = DEFAULT_CONFIDENCE,
    imgsz: int = DEFAULT_IMGSZ,
) -> ObjectDetector:
    """Create or return the singleton ObjectDetector instance."""
    global _detector_instance
    with _detector_init_lock:
        if _detector_instance is None:
            _detector_instance = ObjectDetector(
                model_name=model_name,
                custom_model_name=custom_model_name,
                enable_custom_model=enable_custom_model,
                confidence_threshold=confidence_threshold,
                imgsz=imgsz,
            )
        return _detector_instance


def get_detector() -> ObjectDetector:
    """Return the active ObjectDetector singleton, initializing defaults if needed."""
    return configure_detector()
