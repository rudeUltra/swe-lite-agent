from batching import batch_count, split_into_batches


def test_batch_count_rounds_up():
    assert batch_count(7, 3) == 3
    assert batch_count(1, 10) == 1
    assert batch_count(11, 10) == 2


def test_trailing_items_kept():
    assert split_into_batches(list(range(7)), 3) == [[0, 1, 2], [3, 4, 5], [6]]


def test_no_item_is_lost():
    for n in range(30):
        batches = split_into_batches(list(range(n)), 4)
        assert [x for b in batches for x in b] == list(range(n))
        assert all(len(b) <= 4 for b in batches)
