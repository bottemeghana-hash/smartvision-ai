"""Configurable everyday object class definitions for YOLO-World."""

from __future__ import annotations

import json
from pathlib import Path

CONFIG_PATH = Path(__file__).resolve().parent / "everyday_classes.json"


def load_class_categories(config_path: Path = CONFIG_PATH) -> dict[str, list[str]]:
    """Load categorized object class prompts from JSON config."""
    data = json.loads(config_path.read_text(encoding="utf-8"))
    raw_categories = data.get("categories", {})
    cleaned: dict[str, list[str]] = {}
    for category, items in raw_categories.items():
        unique_items = []
        for item in items:
            label = str(item).strip()
            if label and label not in unique_items:
                unique_items.append(label)
        if unique_items:
            cleaned[str(category).strip()] = unique_items
    return cleaned


def flatten_classes(categories: dict[str, list[str]]) -> list[str]:
    """Flatten categorized classes into an ordered, deduplicated list."""
    seen: set[str] = set()
    ordered: list[str] = []
    for items in categories.values():
        for label in items:
            normalized = label.strip()
            if normalized and normalized.lower() not in seen:
                seen.add(normalized.lower())
                ordered.append(normalized)
    return ordered


def get_default_classes() -> tuple[dict[str, list[str]], list[str]]:
    """Return (categories_dict, flat_class_list) from the default config file."""
    categories = load_class_categories()
    return categories, flatten_classes(categories)
