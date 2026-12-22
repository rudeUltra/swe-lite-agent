make_handle() keeps punctuation in user handles

New accounts get a public handle generated from the display name, but punctuation ends
up in it, which breaks our profile URLs:

```python
>>> from accounts import make_handle
>>> make_handle("Jane O'Neil!")
"jane_o'neil!"
>>> make_handle("Dr. Who?")
'dr._who?'
```

Expected `'jane_o_neil'` and `'dr_who'`. A handle may only contain lowercase ASCII
letters and digits joined by underscores: any run of other characters becomes a single
underscore, and a handle never starts or ends with an underscore (also after being cut
to the maximum length).
