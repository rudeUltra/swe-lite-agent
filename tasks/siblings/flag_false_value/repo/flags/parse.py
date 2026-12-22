"""Parse feature-flag strings like "beta=true,max_items=20,regions=eu|us"."""

from typing import Any

DEFAULTS: dict[str, Any] = {
    "beta": False,
    "dark_mode": False,
    "max_items": 10,
    "regions": ["eu"],
}


def _convert(raw: str, default: Any) -> Any:
    """Convert `raw` to the type of the flag's default value."""
    if isinstance(default, bool):
        return bool(raw)
    if isinstance(default, int):
        return int(raw)
    if isinstance(default, list):
        return [part for part in raw.split("|") if part]
    return raw


def parse_flags(spec: str, defaults: dict[str, Any] | None = None) -> dict[str, Any]:
    """Apply comma-separated `name=value` pairs on top of the defaults."""
    defaults = DEFAULTS if defaults is None else defaults
    flags = dict(defaults)
    for pair in filter(None, (p.strip() for p in spec.split(","))):
        name, sep, raw = pair.partition("=")
        name = name.strip()
        if not sep:
            raise ValueError(f"expected name=value, got {pair!r}")
        if name not in defaults:
            raise KeyError(f"unknown flag: {name!r}")
        flags[name] = _convert(raw.strip(), defaults[name])
    return flags
