Saving an existing session doesn't extend its lifetime

Users get logged out while they are active. Every request saves the session again, but
a re-saved session keeps the deadline from when it was first created:

```python
store = SessionStore(lifetime_s=10)
store.save("abc", {"user": 1})     # t = 0
# ... 8 seconds later ...
store.save("abc", {"user": 1})     # t = 8, should stay valid until t = 18
# ... at t = 12 ...
store.load("abc")                  # -> None, expected {"user": 1}
```

Every `save` should give the session a full lifetime starting from the time of the call.
