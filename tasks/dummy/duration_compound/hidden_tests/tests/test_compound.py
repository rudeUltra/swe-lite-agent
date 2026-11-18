import pytest

from durations import format_duration, parse_duration


def test_compound_durations():
    assert parse_duration("1h30m") == 5400
    assert parse_duration("2m30s") == 150
    assert parse_duration("1d2h3m4s") == 93784
    assert parse_duration(" 1H30M ") == 5400
    for seconds in [61, 3601, 5400, 93784]:
        assert parse_duration(format_duration(seconds)) == seconds


def test_compound_with_decimal():
    assert parse_duration("1h0.5m") == 3630


def test_units_out_of_order_rejected():
    for bad in ["30m1h", "1s1m", "4s3m2h1d"]:
        with pytest.raises(ValueError):
            parse_duration(bad)


def test_repeated_unit_rejected():
    for bad in ["1h1h", "5m5m"]:
        with pytest.raises(ValueError):
            parse_duration(bad)
