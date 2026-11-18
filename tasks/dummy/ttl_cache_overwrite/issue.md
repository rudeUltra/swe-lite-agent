TTLCache: overwriting a key does not reset its expiry

When I `set` a key that is already in the cache, the new value inherits the old entry's
expiry time instead of getting a fresh TTL. A value written a moment ago can therefore
disappear almost immediately:

```python
cache = TTLCache(ttl=10)
cache.set("token", "old")      # t = 0
# ... 8 seconds later ...
cache.set("token", "new")      # t = 8, should live until t = 18
# ... at t = 12 ...
cache.get("token")             # -> None, expected "new"
```

Every `set` should store the value with a full TTL starting from the time of the call.
