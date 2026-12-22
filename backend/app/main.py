"""FastAPI application entry point for SmartVision AI."""

from __future__ import annotations

from contextlib import asynccontextmanager
import logging
import os
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.detector import (
    DEFAULT_CONFIDENCE,
    DEFAULT_CUSTOM_MODEL_NAME,
    DEFAULT_IMGSZ,
    DEFAULT_MODEL_NAME,
    configure_detector,
)
from app.routes import router

BACKEND_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BACKEND_DIR / ".env")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("smartvision")


def _parse_allowed_origins() -> list[str]:
    raw = os.getenv("ALLOWED_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173")
    return [origin.strip() for origin in raw.split(",") if origin.strip()]


def _parse_confidence() -> float:
    raw = os.getenv("CONFIDENCE_THRESHOLD", str(DEFAULT_CONFIDENCE))
    try:
        value = float(raw)
        return min(0.99, max(0.05, value))
    except ValueError:
        return DEFAULT_CONFIDENCE


def _parse_imgsz() -> int:
    raw = os.getenv("YOLO_IMGSZ", str(DEFAULT_IMGSZ))
    try:
        value = int(raw)
        return min(1280, max(160, value))
    except ValueError:
        return DEFAULT_IMGSZ


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Preload models once at startup and release resources on shutdown."""
    model_name = os.getenv("YOLO_MODEL", DEFAULT_MODEL_NAME)
    custom_model_name = os.getenv("CUSTOM_YOLO_MODEL", DEFAULT_CUSTOM_MODEL_NAME)
    enable_custom = os.getenv("ENABLE_CUSTOM_MODEL", "true").strip().lower() not in {"0", "false", "no"}
    confidence = _parse_confidence()
    imgsz = _parse_imgsz()
    detector = configure_detector(
        model_name=model_name,
        custom_model_name=custom_model_name,
        enable_custom_model=enable_custom,
        confidence_threshold=confidence,
        imgsz=imgsz,
    )
    logger.info(
        "Loading model '%s' (open_vocabulary=%s, imgsz=%d) on CPU...",
        model_name,
        detector.is_open_vocabulary,
        imgsz,
    )
    try:
        detector.load_model()
        logger.info(
            "Model '%s' ready (%d active classes, RSS=%.1f MB). Hybrid custom loaded=%s.",
            model_name,
            len(detector.class_names),
            detector.get_memory_rss_mb(),
            detector.custom_loaded,
        )
    except Exception as exc:
        logger.exception("Failed to load model '%s': %s", model_name, exc)

    try:
        yield
    finally:
        logger.info("Releasing loaded AI model resources...")
        detector.unload_models()


app = FastAPI(
    title="SmartVision AI API",
    description="Real-time open-vocabulary YOLO-World object detection backend with FastAPI and OpenCV.",
    version="2.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=_parse_allowed_origins(),
    allow_origin_regex=os.getenv(
        "ALLOWED_ORIGIN_REGEX",
        r"^https://([a-zA-Z0-9-]+\.)*vercel\.app$",
    ),
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
    allow_private_network=True,
)

app.include_router(router)


@app.get("/", tags=["System"])
def root() -> dict[str, str]:
    """Basic root endpoint with helpful links."""
    return {
        "name": "SmartVision AI API",
        "health": "/health",
        "classes": "/classes",
        "docs": "/docs",
    }
