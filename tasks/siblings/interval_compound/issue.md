parse_interval rejects compound intervals like "1w2d"

Job schedules accept repeat intervals such as `"12"` (hours), `"3d"` or `"1.5w"`, but
anything combining units fails:

```python
>>> from schedule import parse_interval
>>> parse_interval("1w2d")
ValueError: invalid interval: '1w2d'
```

`format_interval` produces exactly this form (`format_interval(777600)` is `"1w2d"`), so
a saved schedule can't be read back. Please accept several `<number><unit>` parts such
as `"2d12h"` or `"1w2d3h"`. Units must go from largest to smallest and each unit may
appear at most once (`"3h1d"` and `"1d1d"` are invalid). Everything that works today —
bare numbers meaning hours, decimals like `"1.5w"`, surrounding whitespace, upper-case
units — must keep working, and invalid input must still raise `ValueError`.
