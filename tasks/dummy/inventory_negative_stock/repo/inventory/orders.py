"""Order fulfilment on top of an Inventory."""

from collections.abc import Mapping

from inventory.store import Inventory


def fulfill(inventory: Inventory, order: Mapping[str, int]) -> None:
    """Remove every line of `order` (sku -> qty) from `inventory`."""
    for sku, qty in order.items():
        inventory.remove(sku, qty)
