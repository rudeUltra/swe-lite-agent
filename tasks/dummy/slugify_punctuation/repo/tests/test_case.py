from textkit import title_case


def test_title_case():
    assert title_case("hello world") == "Hello World"


def test_title_case_small_words():
    assert title_case("the lord of the rings") == "The Lord of the Rings"
