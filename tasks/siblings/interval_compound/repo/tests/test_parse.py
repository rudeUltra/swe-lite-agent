import pytest

from schedule import parse_interval

H = 3600


def test_bare_number_is_hours():
    assert parse_interval("12") == 12 * H


def test_single_units():
    assert parse_interval("3d") == 72 * H
    assert parse_interval("1.5w") == 252 * H


def test_whitespace_and_case():
    assert parse_interval(" 2H ") == 2 * H


def test_invalid():
    for bad in ["", "abc", "1x", "d"]:
        with pytest.raises(ValueError):
            parse_interval(bad)
