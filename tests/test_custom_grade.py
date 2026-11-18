from grading.custom_grade import parse_pytest_report

SAMPLE = """\
============================= test session starts ==============================
collected 4 items / 1 error

tests/test_a.py .F                                                       [ 50%]
tests/test_b.py ..                                                       [100%]

=========================== short test summary info ============================
PASSED tests/test_a.py::test_ok
PASSED tests/test_b.py::test_param[x-1]
XFAIL tests/test_b.py::test_known_bug - reason: tracked upstream
FAILED tests/test_a.py::test_bad - AssertionError: assert 1 == 2
ERROR tests/test_c.py - ImportError: cannot import name 'thing'
==================== 1 failed, 2 passed, 1 xfailed, 1 error in 0.12s ===========
"""


def test_parses_statuses() -> None:
    assert parse_pytest_report(SAMPLE) == {
        "tests/test_a.py::test_ok": "PASSED",
        "tests/test_b.py::test_param[x-1]": "PASSED",
        "tests/test_b.py::test_known_bug": "XFAIL",
        "tests/test_a.py::test_bad": "FAILED",
        "tests/test_c.py": "ERROR",
    }


def test_progress_lines_and_noise_ignored() -> None:
    assert parse_pytest_report("tests/test_a.py .F   [ 50%]\nPASSED\nrandom text") == {}
