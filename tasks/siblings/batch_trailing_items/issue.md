split_into_batches silently drops the last items

We use `split_into_batches` to send records to the bulk API in groups. When the number
of records isn't a multiple of the batch size, the leftover records are never sent:

```python
>>> from batching import split_into_batches, batch_count
>>> split_into_batches(list(range(7)), 3)
[[0, 1, 2], [3, 4, 5]]
>>> batch_count(7, 3)
2
```

Expected `[[0, 1, 2], [3, 4, 5], [6]]` and 3 batches: every item must end up in exactly
one batch, with only the last batch allowed to be smaller.
