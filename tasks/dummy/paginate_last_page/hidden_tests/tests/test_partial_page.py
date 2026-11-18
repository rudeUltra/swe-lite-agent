from pager import paginate, total_pages


def test_total_pages_rounds_up():
    assert total_pages(25, 10) == 3
    assert total_pages(1, 10) == 1
    assert total_pages(11, 10) == 2


def test_last_partial_page():
    page = paginate(list(range(25)), page=3, per_page=10)
    assert page.items == [20, 21, 22, 23, 24]
    assert page.total_pages == 3


def test_has_next_on_partial_pages():
    items = list(range(25))
    assert paginate(items, page=2, per_page=10).has_next
    assert not paginate(items, page=3, per_page=10).has_next
