"""In-memory stock levels per SKU."""

from inventory.errors import UnknownSKU


class Inventory:
    def __init__(self) -> None:
        self._stock: dict[str, int] = {}

    def __contains__(self, sku: object) -> bool:
        return sku in self._stock

    def quantity(self, sku: str) -> int:
        return self._stock.get(sku, 0)

    def add(self, sku: str, qty: int) -> None:
        if qty <= 0:
            raise ValueError("qty must be positive")
        self._stock[sku] = self._stock.get(sku, 0) + qty

    def remove(self, sku: str, qty: int) -> None:
        if qty <= 0:
            raise ValueError("qty must be positive")
        if sku not in self._stock:
            raise UnknownSKU(sku)
        self._stock[sku] -= qty
