"""Bounded output capture: the sandbox's hard safety cap on command output.

This is NOT the smart, LLM-facing truncation (that lives in agent/truncate.py). Its only
job is to keep host memory bounded no matter how much a command prints, while preserving
the start and the end of the output (errors and summaries usually sit at the end).
"""

from collections import deque


class CappedBuffer:
    """Keeps the first `limit // 2` and last `limit - limit // 2` bytes of a stream."""

    def __init__(self, limit: int) -> None:
        if limit < 2:
            raise ValueError("limit must be >= 2")
        self._head_limit = limit // 2
        self._head = bytearray()
        self._tail: deque[int] = deque(maxlen=limit - self._head_limit)
        self.total_bytes = 0

    def write(self, chunk: bytes) -> None:
        self.total_bytes += len(chunk)
        room = self._head_limit - len(self._head)
        if room > 0:
            self._head += chunk[:room]
            chunk = chunk[room:]
        self._tail.extend(chunk)

    @property
    def kept_bytes(self) -> int:
        return len(self._head) + len(self._tail)

    @property
    def truncated(self) -> bool:
        return self.total_bytes > self.kept_bytes

    def text(self) -> str:
        head = self._head.decode(errors="replace")
        tail = bytes(self._tail).decode(errors="replace")
        if not self.truncated:
            return head + tail
        cut = self.total_bytes - self.kept_bytes
        return f"{head}\n\n[... {cut} bytes truncated by sandbox ...]\n\n{tail}"
