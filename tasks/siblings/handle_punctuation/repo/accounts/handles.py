"""Build public @handles from display names."""

MAX_LENGTH = 30


def make_handle(display_name: str, max_length: int = MAX_LENGTH) -> str:
    """Lowercase handle for a display name, e.g. "Ada Lovelace" -> "ada_lovelace"."""
    handle = "_".join(display_name.lower().split())
    return handle[:max_length]
