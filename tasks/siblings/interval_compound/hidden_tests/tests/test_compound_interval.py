import pytest

from schedule import format_interval, parse_interval

H = 3600


def test_compound_intervals():
    assert parse_interval("2d12h") == 60 * H
    assert parse_interval("1w2d3h") == 7 * 24 * H + 51 * H
    assert parse_interval(" 1W2D ") == 9 * 24 * H


def test_round_trip_with_format():
    for seconds in [H, 30 * H, 777600, 788400, 3 * 7 * 24 * H]:
        assert parse_interval(format_interval(seconds)) == seconds


def test_invalid_compounds():
    for bad in ["3h1d", "1d1d", "1d2", "1d x", "w1d"]:
        with pytest.raises(ValueError):
            parse_interval(bad)
