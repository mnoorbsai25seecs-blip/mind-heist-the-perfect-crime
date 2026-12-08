"""Portable JSON save/load and settings persistence."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from mindheist.config import DEFAULT_SETTINGS, SAVES_DIR, SETTINGS_FILE


def load_settings(path: Path | None = None) -> dict[str, Any]:
    target = path or SETTINGS_FILE
    if not target.exists():
        return dict(DEFAULT_SETTINGS)
    try:
        with target.open("r", encoding="utf-8") as f:
            data = json.load(f)
        merged = dict(DEFAULT_SETTINGS)
        merged.update(data)
        return merged
    except (OSError, json.JSONDecodeError):
        return dict(DEFAULT_SETTINGS)


def save_settings(settings: dict[str, Any], path: Path | None = None) -> None:
    target = path or SETTINGS_FILE
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8") as f:
        json.dump(settings, f, indent=2)


def save_session_snapshot(snapshot: dict[str, Any], slot_name: str = "autosave.json", saves_dir: Path | None = None) -> Path:
    target_dir = saves_dir or SAVES_DIR
    target_dir.mkdir(parents=True, exist_ok=True)
    target = target_dir / slot_name
    with target.open("w", encoding="utf-8") as f:
        json.dump(snapshot, f, indent=2)
    return target


def load_session_snapshot(slot_name: str = "autosave.json", saves_dir: Path | None = None) -> dict[str, Any] | None:
    target_dir = saves_dir or SAVES_DIR
    target = target_dir / slot_name
    if not target.exists():
        return None
    try:
        with target.open("r", encoding="utf-8") as f:
            return json.load(f)
    except (OSError, json.JSONDecodeError):
        return None
