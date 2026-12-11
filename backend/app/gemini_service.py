"""Optional Google Gemini AI image explanation service."""

from __future__ import annotations

import os
from typing import Any

from google import genai
from google.genai import types

DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"
_PLACEHOLDER_KEYS = {"", "your_gemini_api_key_here", "replace_me"}


def is_gemini_configured() -> bool:
    """Return True when a non-placeholder GEMINI_API_KEY is present."""
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    return api_key not in _PLACEHOLDER_KEYS


def explain_image_with_gemini(
    *,
    image_bytes: bytes,
    mime_type: str,
    detections: list[dict[str, Any]] | None = None,
    counts: dict[str, int] | None = None,
) -> dict[str, str]:
    """Send an uploaded image and YOLO detection summary to Gemini for explanation."""
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if api_key in _PLACEHOLDER_KEYS:
        raise RuntimeError(
            "GEMINI_API_KEY is not configured. Add your Google AI Studio key to backend/.env."
        )

    model_name = os.getenv("GEMINI_MODEL", DEFAULT_GEMINI_MODEL).strip() or DEFAULT_GEMINI_MODEL
    counts_text = (
        ", ".join(f"{count} {label}" for label, count in counts.items())
        if counts
        else "no objects above confidence threshold"
    )
    det_count = len(detections) if detections else 0

    prompt = (
        "You are an AI vision assistant for SmartVision AI. "
        "Analyze this image clearly and concisely for the user.\n"
        f"YOLO object detector found {det_count} object(s): {counts_text}.\n"
        "Provide:\n"
        "1. Direct identification of the main foreground object(s) clearly by name "
        "(especially everyday items like pen, pencil, comb, glasses/spectacles, keys, phone, or calculator).\n"
        "2. A concise 1-2 sentence plain-English summary of the scene and key context.\n"
        "3. Correct or clarify if YOLO missed an item or misclassified something."
    )

    client = genai.Client(api_key=api_key)
    response = client.models.generate_content(
        model=model_name,
        contents=[
            types.Part.from_bytes(
                data=image_bytes,
                mime_type=mime_type or "image/jpeg",
            ),
            prompt,
        ],
    )
    explanation = (response.text or "").strip()
    if not explanation:
        raise RuntimeError("Gemini returned an empty explanation.")

    return {
        "model": model_name,
        "explanation": explanation,
    }
