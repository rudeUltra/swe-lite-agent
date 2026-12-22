"""Pay several accounts out of one source account."""

from collections.abc import Mapping

from wallet.ledger import Ledger


def pay_out(ledger: Ledger, source: str, payments: Mapping[str, int]) -> None:
    """Move each amount from `source` to its recipient (recipient -> amount)."""
    for recipient, amount in payments.items():
        ledger.withdraw(source, amount)
        ledger.deposit(recipient, amount)
