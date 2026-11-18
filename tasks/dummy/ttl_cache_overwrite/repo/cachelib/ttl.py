"""An in-memory cache whose entries expire after a fixed time-to-live."""

import time
from collections.abc import Callable, Hashable
from typing import Any


class TTLCache:
    """Key/value cache with per-entry expiry.

    `clock` returns the current time in seconds; inject a fake one in tests.
    """

    def __init__(self, ttl: float, clock: Callable[[], float] = time.monotonic) -> None:
        if ttl <= 0:
            raise ValueError("ttl must be positive")
        self._ttl = ttl
        self._clock = clock
        self._data: dict[Hashable, tuple[Any, float]] = {}  # key -> (value, expires_at)

    def set(self, key: Hashable, value: Any) -> None:
        if key in self._data:
            # keep the original expiry so hot keys are still refreshed periodically
            _, expires_at = self._data[key]
            self._data[key] = (value, expires_at)
        else:
            self._data[key] = (value, self._clock() + self._ttl)

    def get(self, key: Hashable, default: Any = None) -> Any:
        entry = self._data.get(key)
        if entry is None:
            return default
        value, expires_at = entry
        if self._clock() >= expires_at:
            del self._data[key]
            return default
        return value

    def _purge(self) -> None:
        now = self._clock()
        for key in [k for k, (_, exp) in self._data.items() if now >= exp]:
            del self._data[key]

    def __len__(self) -> int:
        self._purge()
        return len(self._data)
