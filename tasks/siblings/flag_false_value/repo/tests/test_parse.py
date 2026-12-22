import pytest

from flags import DEFAULTS, parse_flags


def test_empty_spec_gives_defaults():
    assert parse_flags("") == DEFAULTS


def test_int_and_list_values():
    flags = parse_flags("max_items=25, regions=eu|us")
    assert flags["max_items"] == 25
    assert flags["regions"] == ["eu", "us"]


def test_true_enables():
    assert parse_flags("beta=true")["beta"] is True


def test_unknown_flag():
    with pytest.raises(KeyError):
        parse_flags("turbo=1")


def test_missing_equals():
    with pytest.raises(ValueError):
        parse_flags("beta")
