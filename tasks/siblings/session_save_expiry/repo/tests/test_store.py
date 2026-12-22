import pytest

from sessions import SessionStore


def test_save_and_load(clock):
    store = SessionStore(10, clock=clock)
    store.save("abc", {"user": 1})
    assert store.load("abc") == {"user": 1}
    assert store.load("missing") is None


def test_session_expires(clock):
    store = SessionStore(10, clock=clock)
    store.save("abc", {"user": 1})
    clock.now = 9.9
    assert store.load("abc") == {"user": 1}
    clock.now = 10
    assert store.load("abc") is None


def test_delete(clock):
    store = SessionStore(10, clock=clock)
    store.save("abc", {"user": 1})
    store.delete("abc")
    store.delete("abc")
    assert store.load("abc") is None


def test_invalid_lifetime():
    with pytest.raises(ValueError):
        SessionStore(0)
