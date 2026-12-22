"""Parse repeat intervals such as '12', '3d' or '1.5w' into seconds."""

import re

from schedule.units import UNITS

_PATTERN = re.compile(r"^(\d+(?:\.\d+)?)([wdh]?)$")


def parse_interval(text: str) -> float:
    """Return the interval in seconds. A bare number means hours."""
    match = _PATTERN.match(text.strip().lower())
    if not match:
        raise ValueError(f"invalid interval: {text!r}")
    value, unit = match.groups()
    return float(value) * UNITS[unit or "h"]
