"""Format seconds as a compact interval such as '1w2d3h'."""

from schedule.units import UNITS


def format_interval(seconds: float) -> str:
    """Largest units first, zero parts left out. Must be a whole number of hours."""
    if seconds < 0 or seconds % UNITS["h"]:
        raise ValueError(f"not a whole number of hours: {seconds}")
    remaining = int(seconds)
    parts = []
    for unit, size in UNITS.items():
        count, remaining = divmod(remaining, size)
        if count:
            parts.append(f"{count}{unit}")
    return "".join(parts) or "0h"
