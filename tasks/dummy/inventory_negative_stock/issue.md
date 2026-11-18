Stock can go negative; InsufficientStock is never raised

`Inventory.remove` happily removes more units than are in stock:

```python
>>> inv = Inventory()
>>> inv.add("apple", 3)
>>> inv.remove("apple", 5)
>>> inv.quantity("apple")
-2
```

We already define `InsufficientStock` in `inventory/errors.py` for exactly this case, but
nothing raises it. Removing more than is available should raise `InsufficientStock` (with
`sku`, `requested` and `available` set) and leave the stock unchanged.

The same problem affects `fulfill()`: if one line of an order can't be satisfied, the lines
before it have already been removed. Fulfilling an order should be all-or-nothing — if any
line fails, no stock should change. Unknown SKUs should still raise `UnknownSKU` as today.
