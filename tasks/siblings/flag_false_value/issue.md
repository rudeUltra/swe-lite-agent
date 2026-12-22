beta=false still enables the beta flag

Feature flags are passed as a string like `"beta=true,max_items=20"`. Turning a flag
off doesn't work:

```python
>>> from flags import parse_flags
>>> parse_flags("beta=false")["beta"]
True
```

Boolean flags should accept the usual spellings, case-insensitively: `true`/`1`/`yes`/
`on` mean True and `false`/`0`/`no`/`off` mean False. Anything else (e.g. `beta=maybe`)
should raise a `ValueError` instead of quietly enabling the flag.
