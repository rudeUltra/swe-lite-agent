import pytest

from wallet import InsufficientFunds, Ledger, UnknownAccount, pay_out


def _ledger():
    ledger = Ledger()
    ledger.open("company", 100)
    ledger.open("bob")
    ledger.open("carol")
    return ledger


def _balances(ledger):
    return {a: ledger.balance(a) for a in ("company", "bob", "carol")}


def test_withdraw_more_than_balance_raises():
    ledger = _ledger()
    with pytest.raises(InsufficientFunds) as err:
        ledger.withdraw("company", 150)
    assert (err.value.account, err.value.requested, err.value.available) == (
        "company", 150, 100,
    )
    assert ledger.balance("company") == 100


def test_pay_out_is_all_or_nothing_when_money_runs_out():
    ledger = _ledger()
    before = _balances(ledger)
    with pytest.raises(InsufficientFunds):
        pay_out(ledger, "company", {"bob": 60, "carol": 60})
    assert _balances(ledger) == before


def test_pay_out_is_all_or_nothing_for_unknown_recipient():
    ledger = _ledger()
    before = _balances(ledger)
    with pytest.raises(UnknownAccount):
        pay_out(ledger, "company", {"bob": 10, "ghost": 10})
    assert _balances(ledger) == before
