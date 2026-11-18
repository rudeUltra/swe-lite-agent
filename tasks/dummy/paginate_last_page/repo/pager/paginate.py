"""Split a sequence into 1-indexed pages."""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Generic, TypeVar

T = TypeVar("T")


@dataclass(frozen=True)
class Page(Generic[T]):
    items: list[T]
    number: int
    total_pages: int

    @property
    def has_next(self) -> bool:
        return self.number < self.total_pages

    @property
    def has_previous(self) -> bool:
        return self.number > 1


def total_pages(n_items: int, per_page: int) -> int:
    """Number of pages needed for n_items. An empty collection still has one page."""
    if per_page <= 0:
        raise ValueError("per_page must be positive")
    return max(1, n_items // per_page)


def paginate(items: Sequence[T], page: int, per_page: int) -> Page[T]:
    """Return page number `page` (1-indexed) of `items`."""
    pages = total_pages(len(items), per_page)
    if page < 1 or page > pages:
        raise ValueError(f"page {page} out of range 1..{pages}")
    start = (page - 1) * per_page
    return Page(items=list(items[start : start + per_page]), number=page, total_pages=pages)
