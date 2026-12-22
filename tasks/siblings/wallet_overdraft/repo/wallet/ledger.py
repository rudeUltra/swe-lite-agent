"""Account balances in integer cents."""

from wallet.errors import UnknownAccount


class Ledger:
    def __init__(self) -> None:
        self._balances: dict[str, int] = {}

    def open(self, account: str, balance: int = 0) -> None:
        if account in self._balances:
            raise ValueError(f"account {account!r} already exists")
        self._balances[account] = balance

    def balance(self, account: str) -> int:
        if account not in self._balances:
            raise UnknownAccount(account)
        return self._balances[account]

    def deposit(self, account: str, amount: int) -> None:
        if amount <= 0:
            raise ValueError("amount must be positive")
        if account not in self._balances:
            raise UnknownAccount(account)
        self._balances[account] += amount

    def withdraw(self, account: str, amount: int) -> None:
        if amount <= 0:
            raise ValueError("amount must be positive")
        if account not in self._balances:
            raise UnknownAccount(account)
        self._balances[account] -= amount

    def __contains__(self, account: object) -> bool:
        return account in self._balances
