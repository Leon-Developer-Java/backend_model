import json
import os
from pathlib import Path


def read_settings():
    path = Path(os.environ.get("MULTI_NOWCAST_SETTINGS") or Path(__file__).with_name("settings.json"))
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def model_paths(model, settings=None):
    settings = read_settings() if settings is None else settings
    configured = settings.get("models", {}).get(model, {})
    paths = {}
    for key in ("python", "code", "weights", "data"):
        value = configured.get(key)
        if not isinstance(value, str) or not Path(value).is_absolute():
            raise ValueError(f"settings.json requires an absolute {key} path for {model}")
        paths[key] = Path(value)
    return paths
