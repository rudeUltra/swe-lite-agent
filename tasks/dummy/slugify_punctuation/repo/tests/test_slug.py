from textkit import slugify


def test_basic():
    assert slugify("Hello World") == "hello-world"


def test_custom_separator():
    assert slugify("Hello World", sep="_") == "hello_world"


def test_extra_whitespace():
    assert slugify("  many   spaces  ") == "many-spaces"


def test_digits_kept():
    assert slugify("Python 3 rocks") == "python-3-rocks"
