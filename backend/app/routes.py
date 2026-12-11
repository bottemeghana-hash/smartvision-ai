"""FastAPI routes and request/response schemas for SmartVision AI."""

from __future__ import annotations

import json
from typing import Optional

from fastapi import APIRouter, File, Form, HTTPException, Query, UploadFile, status
from pydantic import BaseModel, Field

from app.detector import get_detector
from app.gemini_service import explain_image_with_gemini, is_gemini_configured

MAX_UPLOAD_BYTES = 10 * 1024 * 1024  # 10 MB

router = APIRouter()


class HealthResponse(BaseModel):
    """Service health and loaded model metadata."""

    status: str
    model_loaded: bool
    model_name: str
    is_open_vocabulary: bool
    hybrid_enabled: bool
    custom_model_loaded: bool
    custom_model_name: Optional[str] = None
    custom_classes: list[str] = Field(default_factory=list)
    custom_load_error: Optional[str] = None
    device: str
    confidence_threshold: float
    imgsz: int
    supported_classes_count: int
    supported_classes: list[str]
    total_history_items: int
    memory_rss_mb: float
    gemini_configured: bool
    error: Optional[str] = None


class ClassesConfigResponse(BaseModel):
    """Categorized and active open-vocabulary object classes."""

    model_name: str
    is_open_vocabulary: bool
    categories: dict[str, list[str]]
    all_classes: list[str]
    active_classes: list[str]


class UpdateClassesRequest(BaseModel):
    """Payload to update active YOLO-World detection classes."""

    classes: list[str] = Field(..., min_length=1, max_length=120)


class SwitchModelRequest(BaseModel):
    """Payload to switch active primary detection model."""

    model_name: str = Field(..., min_length=1)


class ExplainResponse(BaseModel):
    """Optional Gemini AI scene explanation response."""

    model: str
    explanation: str
    summary_counts: dict[str, int]


class DetectionBox(BaseModel):
    """Single detected object with pixel and normalized bounding boxes."""

    id: int
    class_id: int
    label: str
    source_model: str = "yolo-world"
    confidence: float = Field(..., ge=0.0, le=1.0)
    confidence_pct: float = Field(..., ge=0.0, le=100.0)
    bbox: list[float] = Field(..., min_length=4, max_length=4)
    bbox_norm: list[float] = Field(..., min_length=4, max_length=4)


class DebugPrediction(DetectionBox):
    """Raw model prediction (including sub-threshold candidates) for debugging."""

    accepted: bool


class DetectionResponse(BaseModel):
    """Structured object detection response for webcam frames and uploaded images."""

    model_name: str
    models_used: list[str] = Field(default_factory=list)
    detections: list[DetectionBox]
    debug_predictions: list[DebugPrediction]
    total_objects: int
    counts: dict[str, int]
    no_confident_detection: bool
    inference_time_ms: float
    estimated_fps: float
    imgsz: int
    image_width: int
    image_height: int
    confidence_threshold: float
    active_classes_count: int
    timestamp: str
    filename: Optional[str] = None
    annotated_image: Optional[str] = None


class TopObjectSummary(BaseModel):
    """Compact object label and confidence stored inside history entries."""

    label: str
    confidence_pct: float


class HistoryEntry(BaseModel):
    """Single detection event stored in recent history."""

    id: str
    timestamp: str
    source: str
    filename: Optional[str] = None
    total_objects: int
    counts: dict[str, int]
    top_objects: list[TopObjectSummary]
    inference_time_ms: float


class HistoryResponse(BaseModel):
    """List of recent detection events."""

    items: list[HistoryEntry]
    total: int


class ClearHistoryResponse(BaseModel):
    """Result after clearing detection history."""

    cleared: int


def _read_and_validate_image(file: UploadFile) -> bytes:
    """Validate uploaded file content type, size, and read raw bytes."""
    content_type = (file.content_type or "").lower()
    if content_type and not (
        content_type.startswith("image/") or content_type == "application/octet-stream"
    ):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unsupported media type '{content_type}'. Please upload an image file.",
        )

    raw_bytes = file.file.read(MAX_UPLOAD_BYTES + 1)
    if not raw_bytes:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded image file is empty.",
        )
    if len(raw_bytes) > MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail="Image exceeds the 10 MB size limit.",
        )
    return raw_bytes


def _run_detection_from_upload(
    *,
    file: UploadFile,
    confidence: Optional[float],
    imgsz: Optional[int],
    include_annotated: bool,
    source: str,
    record_history: bool,
    desk_mode: bool = False,
) -> dict:
    """Shared handler for decoding an uploaded image/frame and running YOLO."""
    detector = get_detector()
    if not detector.is_loaded:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=detector.load_error or "Model is still initializing.",
        )

    raw_bytes = _read_and_validate_image(file)

    try:
        image_bgr = detector.decode_image(raw_bytes)
        return detector.detect_frame(
            image_bgr=image_bgr,
            confidence=confidence,
            imgsz=imgsz,
            include_annotated=include_annotated,
            source=source,
            filename=file.filename,
            record_history=record_history,
            desk_mode=desk_mode,
        )
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Object detection failed: {exc}",
        ) from exc


@router.get("/health", response_model=HealthResponse, tags=["System"])
def health_check() -> HealthResponse:
    """Return backend health status and loaded model details."""
    detector = get_detector()
    status_label = (
        "healthy"
        if detector.is_loaded
        else ("error" if detector.load_error else "initializing")
    )
    active_list = list(detector.class_names.values()) or list(detector.active_classes)
    return HealthResponse(
        status=status_label,
        model_loaded=detector.is_loaded,
        model_name=detector.model_name,
        is_open_vocabulary=detector.is_open_vocabulary,
        hybrid_enabled=detector.is_loaded and detector.custom_loaded,
        custom_model_loaded=detector.custom_loaded,
        custom_model_name=detector.custom_model_name if detector.custom_loaded else None,
        custom_classes=list(detector.custom_class_names.values()),
        custom_load_error=detector.custom_load_error,
        device="cpu",
        confidence_threshold=detector.confidence_threshold,
        imgsz=detector.imgsz,
        supported_classes_count=len(active_list),
        supported_classes=active_list,
        total_history_items=detector.history_count(),
        memory_rss_mb=detector.get_memory_rss_mb(),
        gemini_configured=is_gemini_configured(),
        error=detector.load_error,
    )


@router.post("/model", response_model=HealthResponse, tags=["System"])
def switch_active_model(payload: SwitchModelRequest) -> HealthResponse:
    """Switch between fast COCO YOLOv8n and open-vocabulary YOLO-World."""
    detector = get_detector()
    try:
        detector.switch_model(payload.model_name)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to switch model: {exc}",
        ) from exc
    return health_check()


@router.get("/classes", response_model=ClassesConfigResponse, tags=["Classes"])
def get_classes_config() -> ClassesConfigResponse:
    """Return configurable everyday object categories and active classes."""
    detector = get_detector()
    active_list = list(detector.class_names.values()) or list(detector.active_classes)
    return ClassesConfigResponse(
        model_name=detector.model_name,
        is_open_vocabulary=detector.is_open_vocabulary,
        categories=detector.categories,
        all_classes=detector.all_configured_classes,
        active_classes=active_list,
    )


@router.post("/classes", response_model=ClassesConfigResponse, tags=["Classes"])
def update_active_classes(payload: UpdateClassesRequest) -> ClassesConfigResponse:
    """Update the active open-vocabulary text classes used by YOLO-World."""
    detector = get_detector()
    try:
        updated = detector.set_classes(payload.classes)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to update classes: {exc}",
        ) from exc

    return ClassesConfigResponse(
        model_name=detector.model_name,
        is_open_vocabulary=detector.is_open_vocabulary,
        categories=detector.categories,
        all_classes=detector.all_configured_classes,
        active_classes=updated,
    )


@router.post("/detect", response_model=DetectionResponse, tags=["Detection"])
def detect_realtime_frame(
    file: UploadFile = File(..., description="Video frame image (JPEG/PNG/WebP)."),
    confidence: Optional[float] = Query(
        default=None,
        ge=0.05,
        le=0.99,
        description="Optional confidence threshold override (0.05 to 0.99).",
    ),
    imgsz: Optional[int] = Query(
        default=None,
        ge=160,
        le=1280,
        description="Optional inference image size (e.g. 320, 480, 640).",
    ),
    include_annotated: bool = Query(
        default=False,
        description="Set true to include a base64 JPEG with drawn bounding boxes.",
    ),
    record_history: bool = Query(
        default=False,
        description="Set true to append this detection frame to history.",
    ),
    desk_mode: bool = Query(
        default=True,
        description="Suppress non-desk COCO classes (e.g. refrigerator, toothbrush, vehicles) for indoor webcam views.",
    ),
) -> dict:
    """Detect objects in a live webcam frame with low latency."""
    return _run_detection_from_upload(
        file=file,
        confidence=confidence,
        imgsz=imgsz,
        include_annotated=include_annotated,
        source="webcam",
        record_history=record_history,
        desk_mode=desk_mode,
    )


@router.post("/detect-image", response_model=DetectionResponse, tags=["Detection"])
def detect_uploaded_image(
    file: UploadFile = File(..., description="Image file to analyze."),
    confidence: Optional[float] = Query(
        default=None,
        ge=0.05,
        le=0.99,
        description="Optional confidence threshold override (0.05 to 0.99).",
    ),
    imgsz: Optional[int] = Query(
        default=None,
        ge=160,
        le=1280,
        description="Optional inference image size (e.g. 320, 480, 640).",
    ),
    desk_mode: bool = Query(
        default=False,
        description="Suppress non-desk COCO classes when analyzing indoor desk photos.",
    ),
) -> dict:
    """Detect objects in an uploaded image, return annotated JPEG, and record history."""
    return _run_detection_from_upload(
        file=file,
        confidence=confidence,
        imgsz=imgsz,
        include_annotated=True,
        source="image_upload",
        record_history=True,
        desk_mode=desk_mode,
    )


@router.get("/detection-history", response_model=HistoryResponse, tags=["History"])
def get_detection_history(
    limit: int = Query(default=20, ge=1, le=100, description="Max history items to return."),
) -> HistoryResponse:
    """Fetch recent object detection events."""
    detector = get_detector()
    items = detector.get_history(limit=limit)
    return HistoryResponse(items=items, total=detector.history_count())


@router.delete("/detection-history", response_model=ClearHistoryResponse, tags=["History"])
def clear_detection_history() -> ClearHistoryResponse:
    """Clear all stored detection history items."""
    detector = get_detector()
    cleared = detector.clear_history()
    return ClearHistoryResponse(cleared=cleared)


@router.post("/explain-image", response_model=ExplainResponse, tags=["AI Explanation"])
def explain_uploaded_image(
    file: UploadFile = File(..., description="Uploaded image to explain with Gemini."),
    confidence: Optional[float] = Query(default=None, ge=0.05, le=0.99),
    counts_json: Optional[str] = Form(default=None),
) -> ExplainResponse:
    """Generate an optional natural-language image explanation using Google Gemini."""
    if not is_gemini_configured():
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=(
                "Gemini API key is not configured. Copy backend/.env.example to "
                "backend/.env and set GEMINI_API_KEY from Google AI Studio."
            ),
        )

    detector = get_detector()
    raw_bytes = _read_and_validate_image(file)

    try:
        image_bgr = detector.decode_image(raw_bytes)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    parsed_counts: dict[str, int] | None = None
    if counts_json:
        try:
            loaded = json.loads(counts_json)
            if isinstance(loaded, dict):
                parsed_counts = {str(k): int(v) for k, v in loaded.items()}
        except (ValueError, TypeError):
            parsed_counts = None

    detections = None
    if parsed_counts is None:
        det_result = detector.detect_frame(
            image_bgr=image_bgr,
            confidence=confidence,
            include_annotated=False,
            source="gemini_explain",
            filename=file.filename,
            record_history=False,
        )
        detections = det_result["detections"]
        parsed_counts = det_result["counts"]

    try:
        result = explain_image_with_gemini(
            image_bytes=raw_bytes,
            mime_type=file.content_type or "image/jpeg",
            detections=detections,
            counts=parsed_counts,
        )
    except RuntimeError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"Gemini API request failed: {exc}",
        ) from exc

    return ExplainResponse(
        model=result["model"],
        explanation=result["explanation"],
        summary_counts=parsed_counts,
    )
