"""Convert raw environment strings into typed values."""

from typing import Any


def coerce(raw: str, target: type) -> Any:
    """Convert `raw` to `target` (bool, int, float, list or str)."""
    if target is bool:
        return bool(raw)
    if target is int:
        return int(raw)
    if target is float:
        return float(raw)
    if target is list:
        return [part.strip() for part in raw.split(",") if part.strip()]
    return raw
