from accounts import make_handle


def test_punctuation_removed():
    assert make_handle("Jane O'Neil!") == "jane_o_neil"
    assert make_handle("Dr. Who?") == "dr_who"


def test_separator_runs_collapse():
    assert make_handle("rock - n - roll") == "rock_n_roll"


def test_no_underscore_at_the_edges():
    assert make_handle("--hi there--") == "hi_there"
    assert make_handle("abc def", max_length=4) == "abc"
