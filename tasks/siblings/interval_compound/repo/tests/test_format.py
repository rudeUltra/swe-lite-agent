import pytest

from schedule import format_interval


def test_format_compound():
    assert format_interval(788400) == "1w2d3h"
    assert format_interval(24 * 3600) == "1d"
    assert format_interval(0) == "0h"


def test_format_rejects_partial_hours():
    with pytest.raises(ValueError):
        format_interval(90)
