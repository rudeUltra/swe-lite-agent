import pytest

from env.capture import CappedBuffer


def test_small_output_kept_exactly() -> None:
    buf = CappedBuffer(100)
    buf.write(b"hello ")
    buf.write(b"world")
    assert buf.text() == "hello world"
    assert not buf.truncated
    assert buf.total_bytes == 11


def test_keeps_head_and_tail_across_chunks() -> None:
    buf = CappedBuffer(10)
    for chunk in [b"AAAA", b"ABBBBBBB", b"BBBBCCCCZ"]:
        buf.write(chunk)
    assert buf.truncated
    assert buf.total_bytes == 21
    assert buf.kept_bytes == 10
    text = buf.text()
    assert text.startswith("AAAAA")
    assert text.endswith("CCCCZ")
    assert "[... 11 bytes truncated by sandbox ...]" in text


def test_exactly_at_limit_is_not_truncated() -> None:
    buf = CappedBuffer(10)
    buf.write(b"0123456789")
    assert not buf.truncated
    assert buf.text() == "0123456789"


def test_invalid_utf8_split_does_not_raise() -> None:
    buf = CappedBuffer(4)
    buf.write("ééééé".encode())  # 10 bytes; cuts land mid-character
    assert buf.truncated
    assert isinstance(buf.text(), str)


def test_limit_validation() -> None:
    with pytest.raises(ValueError):
        CappedBuffer(1)
