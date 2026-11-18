"""Rate limiter and retry-delay logic (fake clock, no API calls)."""

import asyncio

import pytest

from agent.llm import MAX_BACKOFF_S, RateLimiter, retry_delay_s


class FakeTime:
    def __init__(self) -> None:
        self.now = 0.0
        self.sleeps: list[float] = []

    def clock(self) -> float:
        return self.now

    async def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds


def test_rate_limiter_allows_burst_then_waits_for_window() -> None:
    t = FakeTime()
    limiter = RateLimiter(3, clock=t.clock, sleep=t.sleep)

    async def go() -> list[float]:
        waits = []
        for _ in range(3):
            waits.append(await limiter.acquire())
            t.now += 1  # one request per second
        waits.append(await limiter.acquire())  # 4th inside the same minute
        return waits

    waits = asyncio.run(go())
    assert waits[:3] == [0.0, 0.0, 0.0]
    assert waits[3] == pytest.approx(57.05)  # until the first request leaves the window
    assert t.now == pytest.approx(60.05)


def test_rate_limiter_no_wait_when_requests_are_spread_out() -> None:
    t = FakeTime()
    limiter = RateLimiter(2, clock=t.clock, sleep=t.sleep)

    async def go() -> None:
        for _ in range(6):
            await limiter.acquire()
            t.now += 31

    asyncio.run(go())
    assert t.sleeps == []


def test_retry_delay_uses_provider_hint() -> None:
    err = Exception('... "retryDelay": "37s" ...')
    assert retry_delay_s(err, attempt=0) == 38.0
    assert retry_delay_s(Exception('"retryDelay": "500s"'), attempt=0) == MAX_BACKOFF_S


def test_retry_delay_backs_off_exponentially_without_hint() -> None:
    delays = [retry_delay_s(Exception("503 overloaded"), attempt=a) for a in range(6)]
    assert 5 <= delays[0] < 6
    assert 10 <= delays[1] < 11
    assert 20 <= delays[2] < 21
    assert delays[-1] == MAX_BACKOFF_S
