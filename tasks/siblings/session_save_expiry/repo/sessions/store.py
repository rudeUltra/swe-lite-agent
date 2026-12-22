"""In-memory session store: sessions expire `lifetime_s` after they are saved."""

import time
from collections.abc import Callable
from typing import Any


class SessionStore:
    def __init__(
        self, lifetime_s: float, clock: Callable[[], float] = time.monotonic
    ) -> None:
        if lifetime_s <= 0:
            raise ValueError("lifetime_s must be positive")
        self._lifetime = lifetime_s
        self._clock = clock
        # sid -> (data, expires_at)
        self._sessions: dict[str, tuple[dict[str, Any], float]] = {}

    def save(self, sid: str, data: dict[str, Any]) -> None:
        if sid in self._sessions:
            # reuse the deadline so that long-lived sessions still expire eventually
            _, expires_at = self._sessions[sid]
            self._sessions[sid] = (dict(data), expires_at)
        else:
            self._sessions[sid] = (dict(data), self._clock() + self._lifetime)

    def load(self, sid: str) -> dict[str, Any] | None:
        entry = self._sessions.get(sid)
        if entry is None:
            return None
        data, expires_at = entry
        if self._clock() >= expires_at:
            del self._sessions[sid]
            return None
        return dict(data)

    def delete(self, sid: str) -> None:
        self._sessions.pop(sid, None)
