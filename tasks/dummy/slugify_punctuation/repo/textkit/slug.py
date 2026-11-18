"""URL slug generation."""


def slugify(text: str, sep: str = "-") -> str:
    """Turn arbitrary text into a URL-safe slug.

    >>> slugify("Hello World")
    'hello-world'
    """
    words = text.lower().split()
    return sep.join(words)
