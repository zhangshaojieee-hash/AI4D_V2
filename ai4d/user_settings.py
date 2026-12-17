from __future__ import annotations

import json
from pathlib import Path
from typing import Any


USER_SETTINGS_PATH = Path(__file__).resolve().parent.parent / "config" / "user_settings.json"


def read_user_settings(path: Path | None = None) -> dict[str, Any]:
    settings_path = path or USER_SETTINGS_PATH
    try:
        value = json.loads(settings_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return value if isinstance(value, dict) else {}
