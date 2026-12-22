Accounts can be overdrawn; InsufficientFunds is never raised

`Ledger.withdraw` lets a balance go below zero:

```python
>>> ledger = Ledger()
>>> ledger.open("alice", 100)
>>> ledger.withdraw("alice", 150)
>>> ledger.balance("alice")
-50
```

`InsufficientFunds` already exists in `wallet/errors.py` for this, but nothing raises
it. Withdrawing more than the balance should raise `InsufficientFunds` (with `account`,
`requested` and `available` set) and leave the balance unchanged.

`pay_out()` has a related problem: when one payment fails part-way (not enough money
left, or an unknown recipient), the earlier payments have already gone through. A
payout should be all-or-nothing — if it can't be completed, no balance changes.
Unknown accounts should still raise `UnknownAccount`.
