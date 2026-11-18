"""Inventory exceptions."""


class InventoryError(Exception):
    """Base class for inventory errors."""


class UnknownSKU(InventoryError):
    def __init__(self, sku: str) -> None:
        super().__init__(f"unknown SKU: {sku!r}")
        self.sku = sku


class InsufficientStock(InventoryError):
    def __init__(self, sku: str, requested: int, available: int) -> None:
        super().__init__(
            f"cannot remove {requested} of {sku!r}: only {available} in stock"
        )
        self.sku = sku
        self.requested = requested
        self.available = available
