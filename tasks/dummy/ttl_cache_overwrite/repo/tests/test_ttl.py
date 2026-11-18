import pytest

from cachelib import TTLCache


def test_get_before_expiry(clock):
    cache = TTLCache(ttl=10, clock=clock)
    cache.set("a", 1)
    clock.now = 9.9
    assert cache.get("a") == 1


def test_get_after_expiry(clock):
    cache = TTLCache(ttl=10, clock=clock)
    cache.set("a", 1)
    clock.now = 10
    assert cache.get("a") is None


def test_missing_key_default(clock):
    cache = TTLCache(ttl=10, clock=clock)
    assert cache.get("nope", "fallback") == "fallback"


def test_overwrite_updates_value(clock):
    cache = TTLCache(ttl=10, clock=clock)
    cache.set("a", 1)
    cache.set("a", 2)
    assert cache.get("a") == 2


def test_len_ignores_expired(clock):
    cache = TTLCache(ttl=10, clock=clock)
    cache.set("a", 1)
    clock.now = 5
    cache.set("b", 2)
    clock.now = 12
    assert len(cache) == 1


def test_invalid_ttl():
    with pytest.raises(ValueError):
        TTLCache(ttl=0)
