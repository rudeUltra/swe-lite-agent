"""Errors raised by the wallet."""


class WalletError(Exception):
    pass


class UnknownAccount(WalletError):
    def __init__(self, account: str) -> None:
        super().__init__(f"unknown account: {account!r}")
        self.account = account


class InsufficientFunds(WalletError):
    def __init__(self, account: str, requested: int, available: int) -> None:
        super().__init__(
            f"{account!r}: requested {requested}, only {available} available"
        )
        self.account = account
        self.requested = requested
        self.available = available
