"""LLM-facing truncation of tool output (layer 2; the sandbox's hard byte cap is layer 1).

Keeps what a model needs from long output: the first lines (context), the last lines
(summaries, final errors), and lines in between that look like errors — and says exactly
what was dropped so the model can ask for more with a narrower command.
"""

import re

ERROR_PATTERN = re.compile(
    r"error|exception|traceback|failed|failure|assert|fatal|panic|errno|denied|not found",
    re.IGNORECASE,
)


def _clip_line(line: str, max_line_chars: int) -> str:
    if len(line) <= max_line_chars:
        return line
    return f"{line[:max_line_chars]} [... {len(line) - max_line_chars} chars cut]"


def truncate(
    text: str,
    max_chars: int = 10_000,
    *,
    head_lines: int = 40,
    tail_lines: int = 60,
    max_error_lines: int = 40,
    max_line_chars: int = 400,
) -> str:
    """Shorten `text` to roughly `max_chars` (never more than max_chars + ~60)."""
    if len(text) <= max_chars:
        return text

    lines = text.splitlines()
    if len(lines) > head_lines + tail_lines:
        head, middle, tail = lines[:head_lines], lines[head_lines:-tail_lines], lines[-tail_lines:]
        first, last = head_lines + 1, head_lines + len(middle)
        matches = [(first + i, line) for i, line in enumerate(middle) if ERROR_PATTERN.search(line)]
        shown = matches[:max_error_lines]

        note = f"[... {len(middle)} lines omitted (lines {first}-{last})"
        if shown:
            note += f"; {len(shown)} of {len(matches)} lines matching error patterns shown"
        parts = [*head, note + " ...]"]
        if shown:
            parts += [f"{n}: {line}" for n, line in shown]
            parts.append("[... end of omitted lines ...]")
        parts += tail
        out = "\n".join(_clip_line(line, max_line_chars) for line in parts)
    else:
        out = text  # few but long lines: clipping each would waste the budget, cut chars below

    if len(out) > max_chars:  # still too long: few long lines, or many very long ones
        half = max_chars // 2
        out = f"{out[:half]}\n[... {len(out) - 2 * half} characters omitted ...]\n{out[-half:]}"
    return out
