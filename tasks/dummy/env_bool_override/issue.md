APP_DEBUG=false still turns debug mode on

Our service reads its configuration with `load_settings`. Setting a boolean option to
false through the environment has no effect, so it stays enabled:

```python
>>> from settings import load_settings
>>> load_settings({"debug": False}, {"APP_DEBUG": "false"})
{'debug': True}
```

Boolean overrides should understand the usual spellings, case-insensitively:
`true`/`1`/`yes`/`on` mean True and `false`/`0`/`no`/`off` mean False. Any other value
(e.g. `APP_DEBUG=maybe`) should raise a `ValueError` rather than being silently
treated as True.
