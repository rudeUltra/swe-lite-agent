"""Heading capitalisation."""

SMALL_WORDS = frozenset({"a", "an", "and", "of", "the", "to", "in", "on"})


def title_case(text: str) -> str:
    """Capitalise each word except small words (unless they come first)."""
    words = text.lower().split()
    return " ".join(
        w if i > 0 and w in SMALL_WORDS else w.capitalize() for i, w in enumerate(words)
    )
