Last page of results is missing when the item count isn't a multiple of per_page

With 25 items and 10 per page, `paginate` reports only 2 pages, and asking for page 3
raises, so items 21–25 can never be reached:

```python
>>> from pager import paginate
>>> paginate(list(range(25)), page=2, per_page=10).total_pages
2
>>> paginate(list(range(25)), page=3, per_page=10)
ValueError: page 3 out of range 1..2
```

Expected: 3 pages, with the last page holding the remaining 5 items. `has_next` should
also be correct on every page.
