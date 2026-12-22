"""Split work items into fixed-size batches for bulk processing."""

from collections.abc import Sequence
from typing import TypeVar

T = TypeVar("T")


def batch_count(n_items: int, size: int) -> int:
    """How many batches are needed to process n_items, `size` at a time."""
    if size <= 0:
        raise ValueError("size must be positive")
    return n_items // size


def split_into_batches(items: Sequence[T], size: int) -> list[list[T]]:
    """Consecutive batches of at most `size` items, in order."""
    n = batch_count(len(items), size)
    return [list(items[i * size : (i + 1) * size]) for i in range(n)]
