from textkit import slugify


def test_punctuation_removed():
    assert slugify("Hello, World!") == "hello-world"


def test_separator_runs_collapse():
    assert slugify("foo - bar") == "foo-bar"
    assert slugify("a & b", sep="_") == "a_b"


def test_leading_trailing_punctuation():
    assert slugify("...wait...") == "wait"
