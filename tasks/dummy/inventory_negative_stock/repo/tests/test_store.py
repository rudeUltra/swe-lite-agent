import pytest

from inventory import Inventory, UnknownSKU


def test_add_and_quantity():
    inv = Inventory()
    inv.add("apple", 3)
    inv.add("apple", 2)
    assert inv.quantity("apple") == 5
    assert inv.quantity("pear") == 0


def test_add_rejects_non_positive():
    with pytest.raises(ValueError):
        Inventory().add("apple", 0)


def test_remove_reduces_stock():
    inv = Inventory()
    inv.add("apple", 5)
    inv.remove("apple", 2)
    assert inv.quantity("apple") == 3


def test_remove_exact_amount():
    inv = Inventory()
    inv.add("apple", 5)
    inv.remove("apple", 5)
    assert inv.quantity("apple") == 0


def test_remove_unknown_sku():
    with pytest.raises(UnknownSKU):
        Inventory().remove("apple", 1)
