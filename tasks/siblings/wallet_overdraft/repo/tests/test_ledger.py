import pytest

from wallet import Ledger, UnknownAccount


def test_deposit_and_withdraw():
    ledger = Ledger()
    ledger.open("alice", 100)
    ledger.deposit("alice", 50)
    ledger.withdraw("alice", 30)
    assert ledger.balance("alice") == 120


def test_unknown_account():
    with pytest.raises(UnknownAccount):
        Ledger().withdraw("ghost", 1)


def test_duplicate_open():
    ledger = Ledger()
    ledger.open("alice")
    with pytest.raises(ValueError):
        ledger.open("alice")


def test_amount_must_be_positive():
    ledger = Ledger()
    ledger.open("alice", 10)
    with pytest.raises(ValueError):
        ledger.withdraw("alice", 0)
