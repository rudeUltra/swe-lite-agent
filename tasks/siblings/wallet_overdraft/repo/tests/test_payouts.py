from wallet import Ledger, pay_out


def test_pay_out():
    ledger = Ledger()
    ledger.open("company", 1000)
    ledger.open("bob")
    ledger.open("carol", 5)
    pay_out(ledger, "company", {"bob": 300, "carol": 200})
    assert ledger.balance("company") == 500
    assert ledger.balance("bob") == 300
    assert ledger.balance("carol") == 205
