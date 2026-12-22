import pytest

from flags import parse_flags


def test_false_disables():
    flags = parse_flags("beta=false,dark_mode=0", {"beta": True, "dark_mode": True})
    assert flags == {"beta": False, "dark_mode": False}


def test_bool_spellings():
    for raw, expected in [("TRUE", True), ("Yes", True), ("on", True), ("1", True),
                          ("False", False), ("NO", False), ("off", False)]:
        assert parse_flags(f"beta={raw}")["beta"] is expected, raw


def test_invalid_bool_raises():
    with pytest.raises(ValueError):
        parse_flags("beta=maybe")
