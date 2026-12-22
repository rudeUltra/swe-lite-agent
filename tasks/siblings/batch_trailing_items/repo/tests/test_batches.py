import pytest

from batching import batch_count, split_into_batches


def test_exact_multiple():
    assert batch_count(20, 5) == 4
    assert split_into_batches(list(range(6)), 3) == [[0, 1, 2], [3, 4, 5]]


def test_empty_input_has_no_batches():
    assert batch_count(0, 3) == 0
    assert split_into_batches([], 3) == []


def test_invalid_size():
    with pytest.raises(ValueError):
        batch_count(10, 0)
