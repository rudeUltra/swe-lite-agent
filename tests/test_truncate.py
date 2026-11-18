from agent.truncate import truncate


def _numbered(n: int) -> str:
    return "\n".join(f"line {i}" for i in range(1, n + 1))


def test_short_text_unchanged() -> None:
    text = _numbered(10)
    assert truncate(text, max_chars=1000) is text


def test_keeps_head_and_tail_and_reports_omitted_lines() -> None:
    out = truncate(_numbered(1000), max_chars=2000, head_lines=5, tail_lines=5)
    lines = out.splitlines()
    assert lines[:5] == [f"line {i}" for i in range(1, 6)]
    assert lines[-5:] == [f"line {i}" for i in range(996, 1001)]
    assert "[... 990 lines omitted (lines 6-995) ...]" in out
    assert "line 500" not in out


def test_error_lines_from_the_middle_are_kept_with_line_numbers() -> None:
    lines = [f"ok {i}" for i in range(1, 1001)]
    lines[499] = "Traceback (most recent call last):"
    lines[700] = "AssertionError: expected 3, got 2"
    out = truncate("\n".join(lines), max_chars=2000, head_lines=5, tail_lines=5)
    assert "500: Traceback (most recent call last):" in out
    assert "701: AssertionError: expected 3, got 2" in out
    assert "2 of 2 lines matching error patterns shown" in out


def test_error_lines_are_capped() -> None:
    lines = ["FAILED test_x"] * 500
    out = truncate("\n".join(lines), max_chars=3000, head_lines=2, tail_lines=2, max_error_lines=3)
    assert "3 of 496 lines matching error patterns shown" in out


def test_single_huge_line_is_cut_by_characters() -> None:
    out = truncate("x" * 50_000, max_chars=1000)
    assert len(out) <= 1000 + 60
    assert "characters omitted" in out


def test_output_size_is_bounded() -> None:
    text = "\n".join("error " + "y" * 300 for _ in range(5000))
    assert len(truncate(text, max_chars=5000)) <= 5000 + 60
