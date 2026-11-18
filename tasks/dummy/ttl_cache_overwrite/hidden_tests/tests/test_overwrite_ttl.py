from cachelib import TTLCache


def test_overwrite_resets_ttl(clock):
    cache = TTLCache(ttl=10, clock=clock)
    cache.set("token", "old")
    clock.now = 8
    cache.set("token", "new")
    clock.now = 12
    assert cache.get("token") == "new"


def test_overwritten_value_expires_after_new_ttl(clock):
    cache = TTLCache(ttl=10, clock=clock)
    cache.set("token", "old")
    clock.now = 8
    cache.set("token", "new")
    clock.now = 17.9
    assert len(cache) == 1
    clock.now = 18
    assert cache.get("token") is None
    assert len(cache) == 0
