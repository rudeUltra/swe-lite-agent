import pytest

from pager import paginate, total_pages


def test_first_page():
    page = paginate(list(range(20)), page=1, per_page=10)
    assert page.items == list(range(10))
    assert page.has_next
    assert not page.has_previous


def test_exact_multiple():
    assert total_pages(20, 10) == 2
    page = paginate(list(range(20)), page=2, per_page=10)
    assert page.items == list(range(10, 20))
    assert not page.has_next


def test_empty_has_one_page():
    page = paginate([], page=1, per_page=10)
    assert page.items == []
    assert page.total_pages == 1


def test_out_of_range():
    with pytest.raises(ValueError):
        paginate(list(range(20)), page=3, per_page=10)
    with pytest.raises(ValueError):
        paginate(list(range(20)), page=0, per_page=10)


def test_invalid_per_page():
    with pytest.raises(ValueError):
        total_pages(10, 0)
