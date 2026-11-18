import pytest

from inventory import Inventory, UnknownSKU, fulfill


def test_fulfill_happy_path():
    inv = Inventory()
    inv.add("apple", 5)
    inv.add("pear", 2)
    fulfill(inv, {"apple": 3, "pear": 2})
    assert inv.quantity("apple") == 2
    assert inv.quantity("pear") == 0


def test_fulfill_unknown_sku():
    inv = Inventory()
    inv.add("apple", 5)
    with pytest.raises(UnknownSKU):
        fulfill(inv, {"apple": 1, "kiwi": 1})
