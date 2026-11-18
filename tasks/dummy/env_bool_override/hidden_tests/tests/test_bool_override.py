import pytest

from settings import load_settings


def test_false_values():
    for raw in ["false", "0", "no", "off", "OFF", "False"]:
        assert load_settings({"debug": True}, {"APP_DEBUG": raw})["debug"] is False, raw


def test_true_values():
    for raw in ["true", "1", "yes", "on", "Yes", "TRUE"]:
        assert load_settings({"debug": False}, {"APP_DEBUG": raw})["debug"] is True, raw


def test_invalid_bool_rejected():
    with pytest.raises(ValueError):
        load_settings({"debug": False}, {"APP_DEBUG": "maybe"})
