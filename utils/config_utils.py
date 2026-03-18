from __future__ import annotations

from pathlib import Path
import runpy


def _merge_dicts(base, override):
    merged = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _merge_dicts(merged[key], value)
        else:
            merged[key] = value
    return merged


def _load_python_config(config_path):
    namespace = runpy.run_path(str(config_path))
    return {
        key: value
        for key, value in namespace.items()
        if not key.startswith("__") and key != "_base_"
    }, namespace.get("_base_")


def load_config(config_path):
    path = Path(config_path).resolve()
    config, base_entry = _load_python_config(path)

    if base_entry is None:
        return config

    base_paths = base_entry if isinstance(base_entry, (list, tuple)) else [base_entry]
    merged = {}
    for base_path in base_paths:
        merged = _merge_dicts(merged, load_config(path.parent / base_path))

    return _merge_dicts(merged, config)
