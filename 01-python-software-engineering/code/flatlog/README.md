# flatlog

People who share a flat write down what they buy in one file. flatlog says who owes whom.

```bash
uv run flatlog shared.csv --people Ann,Ben,Cara     # balances, then payments
uv run pytest                                       # tests
```

One purchase per line: `date,category,amount,note,payer`. The note may be empty.

- Everybody named after `--people` pays an equal share of every purchase.
- The shares of a purchase always add up to its amount.
- A balance above zero means that this person gets money back.

The exit code is 0 when it worked, 1 when the file is bad, and 2 when the command was typed wrongly.
