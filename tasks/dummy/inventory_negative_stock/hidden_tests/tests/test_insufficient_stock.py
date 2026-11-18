import pytest

from inventory import InsufficientStock, Inventory, UnknownSKU, fulfill


def test_remove_more_than_available_raises():
    inv = Inventory()
    inv.add("apple", 3)
    with pytest.raises(InsufficientStock):
        inv.remove("apple", 5)
    assert inv.quantity("apple") == 3


def test_error_details():
    inv = Inventory()
    inv.add("apple", 3)
    with pytest.raises(InsufficientStock) as exc_info:
        inv.remove("apple", 5)
    assert (exc_info.value.sku, exc_info.value.requested, exc_info.value.available) == (
        "apple",
        5,
        3,
    )


def test_fulfill_is_all_or_nothing():
    inv = Inventory()
    inv.add("apple", 5)
    inv.add("pear", 1)
    with pytest.raises(InsufficientStock):
        fulfill(inv, {"apple": 3, "pear": 2})
    assert inv.quantity("apple") == 5
    assert inv.quantity("pear") == 1

    with pytest.raises(UnknownSKU):
        fulfill(inv, {"apple": 1, "kiwi": 1})
    assert inv.quantity("apple") == 5
