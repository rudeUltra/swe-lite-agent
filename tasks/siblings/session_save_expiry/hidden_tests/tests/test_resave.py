from sessions import SessionStore


def test_save_again_extends_lifetime(clock):
    store = SessionStore(10, clock=clock)
    store.save("abc", {"user": 1})
    clock.now = 8
    store.save("abc", {"user": 2})
    clock.now = 12
    assert store.load("abc") == {"user": 2}


def test_resaved_session_still_expires(clock):
    store = SessionStore(10, clock=clock)
    store.save("abc", {"user": 1})
    clock.now = 8
    store.save("abc", {"user": 1})
    clock.now = 18
    assert store.load("abc") is None
