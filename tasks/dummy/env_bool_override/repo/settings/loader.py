"""Load settings from defaults, overridden by environment variables."""

from collections.abc import Mapping
from typing import Any

from settings.coerce import coerce

PREFIX = "APP_"


def load_settings(defaults: Mapping[str, Any], environ: Mapping[str, str]) -> dict[str, Any]:
    """Return `defaults` with APP_<NAME> environment variables applied.

    Each override is converted to the type of the corresponding default value.
    Environment variables without a matching default are ignored.
    """
    settings = dict(defaults)
    for key, default in defaults.items():
        raw = environ.get(PREFIX + key.upper())
        if raw is not None:
            settings[key] = coerce(raw, type(default))
    return settings
