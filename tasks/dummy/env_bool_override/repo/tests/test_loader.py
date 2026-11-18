from settings import load_settings

DEFAULTS = {
    "debug": False,
    "workers": 4,
    "ratio": 0.5,
    "name": "svc",
    "hosts": ["localhost"],
}


def test_no_override_keeps_default():
    assert load_settings(DEFAULTS, {}) == DEFAULTS


def test_int_override():
    assert load_settings(DEFAULTS, {"APP_WORKERS": "8"})["workers"] == 8


def test_float_override():
    assert load_settings(DEFAULTS, {"APP_RATIO": "0.25"})["ratio"] == 0.25


def test_str_override():
    assert load_settings(DEFAULTS, {"APP_NAME": "api"})["name"] == "api"


def test_list_override():
    result = load_settings(DEFAULTS, {"APP_HOSTS": "a.example, b.example,"})
    assert result["hosts"] == ["a.example", "b.example"]


def test_bool_true_override():
    assert load_settings(DEFAULTS, {"APP_DEBUG": "true"})["debug"] is True


def test_unprefixed_env_ignored():
    assert load_settings(DEFAULTS, {"WORKERS": "8", "APP_UNKNOWN": "x"}) == DEFAULTS
