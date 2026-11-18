"""Parse human-friendly durations such as '90', '5m' or '1.5h' into seconds."""

import re

from durations.units import UNITS

_PATTERN = re.compile(r"^(\d+(?:\.\d+)?)([dhms]?)$")


def parse_duration(text: str) -> float:
    """Return the duration in seconds. A bare number means seconds."""
    match = _PATTERN.match(text.strip().lower())
    if not match:
        raise ValueError(f"invalid duration: {text!r}")
    value, unit = match.groups()
    return float(value) * UNITS[unit or "s"]
