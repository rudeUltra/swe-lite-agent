"""Format a number of seconds as a compact duration string."""

from durations.units import UNITS


def format_duration(seconds: int) -> str:
    """5400 -> '1h30m'. Zero formats as '0s'."""
    if seconds < 0:
        raise ValueError("seconds must be non-negative")
    parts = []
    remaining = int(seconds)
    for unit, size in UNITS.items():
        count, remaining = divmod(remaining, size)
        if count:
            parts.append(f"{count}{unit}")
    return "".join(parts) or "0s"
