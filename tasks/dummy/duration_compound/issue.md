parse_duration doesn't accept compound durations like "1h30m"

`parse_duration` handles single-unit values, but anything combining units is rejected:

```python
>>> from durations import parse_duration
>>> parse_duration("1h30m")
ValueError: invalid duration: '1h30m'
```

This is awkward because `format_duration(5400)` itself produces `"1h30m"`, so the two
functions don't round-trip.

Please support compound durations made of several `<number><unit>` parts, e.g. `"2m30s"`
or `"1d2h3m4s"`. Units must go from largest to smallest and each unit may appear at most
once (`"30m1h"` and `"1h1h"` are invalid). Everything that works today — bare numbers
meaning seconds, decimals like `"1.5h"`, surrounding whitespace, upper-case units — must
keep working, and invalid input must still raise `ValueError`.
