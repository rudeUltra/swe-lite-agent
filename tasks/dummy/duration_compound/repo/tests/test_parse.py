import pytest

from durations import parse_duration


def test_bare_number_is_seconds():
    assert parse_duration("90") == 90
    assert parse_duration("0") == 0


def test_single_units():
    assert parse_duration("45s") == 45
    assert parse_duration("5m") == 300
    assert parse_duration("2h") == 7200
    assert parse_duration("1d") == 86400


def test_decimal_value():
    assert parse_duration("1.5h") == 5400
    assert parse_duration("2.5") == 2.5


def test_whitespace_and_case():
    assert parse_duration(" 5M ") == 300


def test_invalid_inputs():
    for bad in ["", "   ", "abc", "-5m", "5x", "m", "1h 30m", "h1"]:
        with pytest.raises(ValueError):
            parse_duration(bad)
