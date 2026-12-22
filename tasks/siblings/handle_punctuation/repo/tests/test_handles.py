from accounts import MAX_LENGTH, make_handle


def test_basic():
    assert make_handle("Ada Lovelace") == "ada_lovelace"


def test_extra_whitespace():
    assert make_handle("  Grace   Hopper ") == "grace_hopper"


def test_digits_kept():
    assert make_handle("Agent 47") == "agent_47"


def test_truncated_to_max_length():
    assert len(make_handle("a" * 40)) == MAX_LENGTH
