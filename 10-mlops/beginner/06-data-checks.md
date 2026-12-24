# 10.6 Data Checks at the Door

Our orders come from one Excel workbook. A workbook can have several sheets, and `load_orders` from lesson 10.1 joins them. Before you trust the result, ask a simple question: do the sheets cover different dates?

Suppose they do not, and the first sheet ends some days after the second one begins. If both sheets hold the lines of those days, then a plain "stack the sheets" counts them twice. Customer 7 has one invoice of £50 in that time. Now their row says:

| | True | Sheets stacked |
|---|---|---|
| `orders_90d` (distinct invoices) | 1 | 1 |
| `spend_90d` | £50 | £100 |

One feature is right and the other is double. Nothing crashes. The model trains without a complaint.

By the end you will be able to:

- say what each kind of data fault does to the model's list
- set a limit for "unusual" that fits how your data really varies
- write a check that looks at a new batch the way the model will
- plant faults on purpose, and measure which of them your checks see

**You need:** lessons [10.1](01-a-notebook-is-not-a-product.md) and [10.5](05-data-versions.md). Lesson 3.24 (Data checks and contracts) goes further, with row rules, quarantine and contracts. You do not need it here. **Time:** about 2 hours with the lab.

The code is in [`code/data_checks_lab.py`](../code/data_checks_lab.py). The lab has not been run on the real orders yet, so this lesson shows how to read its results and does not predict them.

## 1. Look at the sheets

[The page of the data set](https://archive.ics.uci.edu/dataset/502/online+retail+ii) (read on 23 December 2026) gives one period for the whole file and says nothing about sheets or an overlap. So we do not know. You find out:

> Run it yourself: `python code/data_checks_lab.py overlap`

It shows the first and last time of each sheet. If they overlap, it counts how many lines of the earlier sheet in that time are also in the later one. Three outcomes:

- **No shared time.** Then stacking is fine.
- **Shared time, and nearly all lines are in both.** The same export was cut twice. Keep one sheet for that time. `load_orders` cuts the earlier sheet where the later one begins.
- **Shared time, and many lines are in only one sheet.** Then cutting loses real sales. Stop and look at those lines before you train anything.

### Why not just remove duplicates?

`orders.drop_duplicates()` is one short line. It deletes every line that equals another line in all columns.

Now think of a person at the packing table. A customer buys two mugs at £2.50. They are scanned one after the other, so the invoice has two equal lines of 1 mug. The customer paid £5. After `drop_duplicates` they paid £2.50.

There are two kinds of repeats. One comes from the *file*: the same lines were delivered twice. The other comes from the *shop*, and it is true. The lines look the same, and only the way they arrived tells them apart. So repair a double delivery by its cause (this sheet, this time span) and leave honest repeats alone. The `overlap` command also counts the exact repeats that remain after the cut.

## 2. What a fault does to the list

Lesson 3.24 checked data for people who read a report. Our reader is a model. A person who sees that a gift shop sold a mug for £250 laughs and calls someone. A model has no idea what a mug costs. It always answers.

Take a small logistic regression, with example numbers. Spend is scaled: the training average is £400 and the standard deviation £500. The weight of scaled spend is 0.5, and everything else adds up to 0.2. A customer spent £300:

$$
z = \frac{300 - 400}{500} = -0.2, \qquad 0.2 + 0.5 \times (-0.2) = 0.1, \qquad \text{chance} = \frac{1}{1 + e^{-0.1}} = 52\%
$$

Then the shop's system starts to write prices in pence. The same customer now has a spend of 30,000:

$$
z = \frac{30000 - 400}{500} = 59.2, \qquad 0.2 + 0.5 \times 59.2 = 29.8, \qquad \text{chance} \approx 100\%
$$

The model has never seen a value 59 standard deviations from the average. It is more certain than ever.

Boosted trees fail more quietly. A tree only asks "is spend above this limit?", and all its limits come from training. A spend of 30,000 is above all of them. So every customer is treated like the biggest spenders in the training data. The chances still look like ordinary chances.

Here is what three faults do to our Monday list. We will plant exactly these with `break_orders`:

| Fault | What arrives | What the model sees |
|---|---|---|
| `"pence"` | Prices are 100 times too large | Customers with new orders look like huge spenders, and probably leave the list |
| `"no_customer"` | Orders from outside the UK have no customer | `snapshot` cannot use these lines. Someone in France who bought yesterday looks silent, and may get a call |
| `"late_day"` | Sunday's lines are not there yet | Everyone who bought on Sunday looks as if they had not |

In all three, each single line is valid. A price of 250 is a possible price. An order without a customer is normal in this shop. And no rule about lines can see a line that is not there.

## 3. Compared with what?

A fault shows only next to something normal. There are two candidates, and they answer different questions.

**Compare with last week.** This finds sudden changes. But a fault that is already a week old looks normal. And with a slow change, each week looks like the one before.

**Compare with the data the model was trained on.** This asks the question that matters for the model: *is this still the kind of data it learned from?* The model carries the training data inside it, frozen. So the reference must be frozen too, and it must be **the training data of the model that will read the batch**.

In lesson 10.5 we wrote the data key into the run. So the check can always find the right reference: from the model to its run, from the run to the key, from the key to the data. A new model brings its own reference.

One rule for the reference: only accepted data goes in. If a broken week slips into the training data, the broken state becomes "usual", and the check will defend it.

Our checks fall into four groups:

| Group | The question | Example |
|---|---|---|
| **Shape** | Are the columns and types the same? | `price` arrives as text |
| **Values** | Are the values the kind we know? | Prices far from the usual price of the same product |
| **Whole batch** | Are counts and shares usual? | Lines per day, share without a customer |
| **Time** | Is it the right time span, and all of it? | Sunday is missing. Last week's file again |

If the shape is broken, stop there. The other checks would only crash.

## 4. How much is unusual?

Say that in training 22% of the lines have no customer (an example value). A new batch of 10,000 lines has 25%. Is that a fault?

**First answer: treat each line as a coin toss.** Lesson 2.12 (Samples and the central limit theorem) gives the standard deviation of a share:

$$
\sqrt{\frac{0.22 \times 0.78}{10000}} = 0.0041 = 0.41 \text{ points}
$$

Three standard deviations above 22% is $22 + 3 \times 0.41 = 23.2\%$. So 25% rings the alarm.

This limit is far too tight. The formula assumes that each line decides for itself. But the customer belongs to the *invoice*. If an invoice has 20 lines, all 20 have a customer or none has.

**Second answer: count invoices.** With 20 lines each, 10,000 lines are only 500 independent decisions:

$$
\sqrt{\frac{0.22 \times 0.78}{500}} = 0.0185 = 1.85 \text{ points}
$$

Now the limit is $22 + 3 \times 1.85 = 27.6\%$, and 25% is fine.

**Third answer: ask the past.** Even this is too optimistic. It assumes that every week has the same true share, and only luck differs. Real weeks differ for real reasons: a holiday, a campaign, a large trade customer. No formula knows these. The history does.

So cut the training data into weeks and compute the share in each. Say five weeks had 18, 20, 22, 24 and 27%. We use the range from lesson 3.24, the median plus and minus $k$ median distances:

1. The median is 22.
2. The distances from it are 4, 2, 0, 2, 5. Sorted: 0, 2, 2, 4, 5. Their median is 2.
3. With $k = 5$, the usual range is $22 \pm 10$, so 12% to 32%.

That is wide, but it shows how much this number really moves when nothing is wrong.

**The blocks must be as long as the batch.** A share over one day jumps more than a share over a month. `reference_blocks` cuts the training data into pieces as long as the new batch.

### Counts need another scale (optional)

> Optional, go deeper. You can skip this now and come back in Intermediate.

Lines per day can double in a busy season, and they can never fall below zero. Suppose the median is 1,500 lines, with a median distance of 300. The range $1500 \pm 5 \times 300$ goes from 0 to 3,000. **A nearly empty file would pass.**

So for counts we use the logarithm, which turns "300 more or less" into "a quarter more or less". With a typical factor of 1.25:

$$
\frac{1500}{1.25^5} = 492 \qquad\qquad 1500 \times 1.25^5 = 4578
$$

The upper limit now leaves room for a busy autumn, and the lower one can never reach zero.

## 5. Look inside the groups

Our wide range has a price. Take the fault `"no_customer"`. Of 10,000 lines, 800 come from outside the UK, and 20 of those had no customer before. The fault empties the other 780. Overall:

$$
\frac{2200 + 780}{10000} = 29.8\%
$$

The usual range goes up to 32%. **The check stays silent, although every foreign customer has vanished.**

Now look only at the 800 foreign lines. Their share without a customer went from $20/800 = 2.5\%$ to $800/800 = 100\%$. If the usual weeks lie near 2%, no choice of $k$ will miss that.

A total can hide a complete failure in a small group, so check shares **inside the groups in which faults happen**. Here that is the country, because orders from abroad may pass through another payment page or another warehouse. Ask the people who run the source system: what do you handle separately?

Do not cut into every possible group. Each check is another chance of a false alarm, and tiny groups jump around. In our code, a share is only judged when the group has at least 50 lines.

## 6. Build it

`check_orders` returns one plain sentence for each broken rule, and an empty list if the batch is clean. A tired person will read this on a Monday morning.

```python
def check_orders(new, reference, until=None, k=K):
    problems = broken_shape(new, reference)
    if problems:
        return problems
    first = new["time"].min().normalize()
    end = pd.Timestamp(until) if until is not None else new["time"].max().normalize() + DAY
    days = max(1, int(np.ceil((end - first) / DAY)))
    return (broken_time(new, reference, end)
            + broken_calendar(new, reference, pd.Timestamp(until) if until is not None else None)
            + broken_prices(new, reference)
            + broken_ranges(new, reference, days, k))
```

Three parts need a word.

**Missing days.** The file for the week ends on Saturday evening. Is Sunday missing, or is the shop closed on Sundays? The training data knows: `broken_calendar` finds the weekdays on which the shop traded at least 80% of the time, and asks for those.

But it can only do so if it knows when the batch *should* end. That is `until`, for our list Monday 00:00. The data cannot tell you this. **So always give `until` when you know it.** Without it, the function can only compare weekdays: once a batch holds at least four different ones, it reports every usual weekday that is absent. That finds a missing Sunday in a full week, but it also rings falsely for a batch that runs from Thursday to Sunday.

**Prices.** The check compares each price with the usual price of the *same product* in training, and counts the lines that are more than 10 times away:

```python
usual = reference[reference["price"] > 0].groupby("stock_code")["price"].median()
ratio = (new["price"] / new["stock_code"].map(usual)).astype(float)
ratio = ratio[ratio > 0]
far = share((ratio > PRICE_FACTOR) | (ratio < 1 / PRICE_FACTOR))
```

An average price would be weaker: it also moves when customers buy other things. Products that the training data does not know get no usual price, and are left out. We do not forbid every strange price, because some codes may stand for postage or manual corrections. We allow 5% (our setting).

**The other shares.** `statistics` computes eight numbers: lines per day, cancelled lines, exact repeats, and so on. `broken_ranges` compares each with the usual range. So an honest repeated line is fine, and a file that was sent twice is not, because the share of repeats leaves its range.

## 7. The lab: do the checks see anything?

A check that never rings may be perfect or blind. To find out which, we need clean weeks and broken weeks.

**Step 1, false alarms.** Take each week from the end of November 2010 to April 2011, all inside the training time. Compare it with everything before it, for $k$ = 3, 4, 5, 6 and 8.

> Run it yourself: `python code/data_checks_lab.py quiet`

Every sentence is a false alarm or a real surprise. Read them all. Choose the smallest $k$ with a number of false alarms you could live with. Do it now, before step 2.

Weeks around Christmas will probably ring, because a closed shop has missing days. Do not raise $k$ to silence them. A closed week *is* unusual, and a person who knows the calendar can answer quickly.

**Step 2, planted faults.** Now take the 17 weeks from May to August 2011. The reference is frozen: all lines before 27 April 2011, when the last training label closes. Each week is checked clean, and then with each of the three faults, for the whole week and only from Thursday on.

> Run it yourself: `python code/data_checks_lab.py lab 5`

The last number is your $k$.

**How the test stays honest.** You choose $k$ on earlier weeks than those you report on. The live weeks from September on are not touched. And a fault counts as caught only if a rule rings that was silent on the *clean* version of the same week.

**The baseline** is the count of lines alone.

How to read it:

- **First the clean weeks.** Seventeen weeks are few. If none rings, the true rate can still be well above zero: the rule of three (3 divided by the number of tries) gives an upper limit of about $3/17 = 18\%$.
- **If many clean weeks ring with the same sentence,** the shop has changed since training. That is not a false alarm in the usual sense. It may be a reason to retrain (lesson 10.27).
- **The line count alone.** Two of the faults do not remove a single line, so it cannot see them. For `late_day` it can only see the gap if Sunday is a large part of the week.
- **Whole week against from Thursday.** A fault that starts in the middle is diluted by good days. A rule that sees the first and misses the second is close to its limit.
- **The rules listed under each fault.** Write down before the run which rule should ring. If another one does, find out why.

These are three faults that we chose, and we built the checks knowing them. High scores show that the checks work, not that your data is safe.

## 8. The tool: Pandera (optional)

> Optional, go deeper. You can skip this now and come back in Intermediate.

For shape and values, you do not have to write your own code. [Pandera](https://pandera.readthedocs.io/en/stable/) (version 0.37.1, MIT licence, checked on 23 December 2026) lets you describe a table once. To try it, type `uv pip install 'pandera[pandas]'`.

```python
import pandera.pandas as pa

schema = pa.DataFrameSchema(
    {
        "invoice": pa.Column(str),
        "stock_code": pa.Column(str),
        "quantity": pa.Column(int, pa.Check.ne(0)),
        "time": pa.Column(),
        "price": pa.Column(float),
        "customer": pa.Column("Int64", nullable=True),
        "country": pa.Column(str),
        "cancelled": pa.Column(bool),
    },
    checks=pa.Check(
        lambda t: t["invoice"].str.upper().str.startswith("C") == t["cancelled"],
        ignore_na=False),
    strict=True,
)

try:
    schema.validate(orders, lazy=True)
except pa.errors.SchemaErrors as errors:
    problems = errors.failure_cases
```

We wrote this from the documentation and have not run it. Four settings decide whether it does what you think:

- **`nullable`** is off by default. Here only `customer` may be empty.
- **`strict=True`** refuses unknown columns. Without it, they pass.
- **`lazy=True`** collects all problems. Otherwise you see only the first, repair it, and start again.
- **`ignore_na=False`** is the dangerous one. By default, a check on the whole table [skips every row with an empty value](https://pandera.readthedocs.io/en/stable/reference/generated/pandera.api.checks.Check.html). All orders without a customer would silently escape this check, even though it does not look at the customer.

We left out `price >= 0` on purpose. Look at your data before you forbid something. If the shop books corrections with negative prices, your rule refuses correct files.

A sensible split is Pandera for shape and values, and your own `broken_calendar` and `broken_ranges` for the rest.

## 9. When it rings

Lesson 3.24 has three answers: stop, hold single orders, or warn. For a model that makes one list a week, the first question is what happens if you do *not* use the batch.

| Sentence | What to do on Monday |
|---|---|
| Missing column, wrong type, no lines | Stop. Nothing can be computed |
| Prices far from usual, a group without customers | Stop. The features will be wrong |
| The newest line is from Saturday | Wait for the late day, then run again |
| Invoices already in the reference | Stop. It is an old file, or the time spans overlap |
| Unusual number of lines, unusual share | Ask someone who knows the shop. It may be true |

"Stop" needs a plan B, or people will switch the check off on the first busy Monday. For our shop, that is last week's list, or a list from the simple baseline. Lesson 10.8 gives a first answer, and lesson 10.28 weighs all of them.

Put the check **before** everything else: before the batch goes into the store under a trusted name, before features, before training. In project [10.7](07-project-rebuild.md) a broken delivery stops the run before any model is trained. If a person decides to accept a batch that rang, write down who and why, next to the data key.

## 10. Where it breaks

**Small and steady faults.** If 2% of the lines are lost every day, all numbers stay inside their ranges. No statistics on the batch will find it. A number from the sender will: "this file has 9,412 lines" (an example). Lesson 3.24 calls it a control total.

**Faults that were always there.** If the training data has prices in the wrong currency for one country, so has the reference. New data agrees with it, and everything is green. The check asks "same as before?" and never "right?".

**A shop that changes.** After a year, the frozen reference describes an old shop, and more and more weeks ring. Do not swap in a newer reference to make it quiet. The model still remembers the old shop. A noisy check is telling you something about the model.

**Right data, moved customers.** People may simply buy less this year. All data is correct, and the inputs still differ from training. That is drift, not a fault, and it needs other tools (lesson 10.24).

## Exercises

**1. By hand.** In training, 8% of the lines are cancelled. A batch has 4,000 lines. (a) What is the three-sigma limit if every line is independent? (b) And if cancellations come as invoices of 10 lines? (Answer: (a) $\sqrt{0.08 \times 0.92 / 4000} = 0.43$ points, so 9.3%. (b) 400 invoices: 1.36 points, so 12.1%.)

**2. Hidden in the total.** A shop has 5% of its lines from Germany. All German lines lose their customer. Before, 20% of all lines and 0% of the German lines had none. What is the new overall share? Does a usual range of 14% to 26% see it? (Answer: 25%. No. Inside the German lines, the share is 100%.)

**3. Which rule?** Name the rule that should ring: (a) the file of last week is sent again, (b) `quantity` arrives as text, (c) one product is priced at 1000 times its value, (d) Monday's lines are missing at the *start* of the week. (Answer: (a) Invoices already in the reference, if last week belongs to the reference. With a frozen reference it does not! Then `until` helps: the newest line is a week too old. (b) Shape. (c) None: one product is less than 5% of the lines. (d) None. The function takes the first line as the start of the batch.)

**4. Harder.** Add a parameter `since` to `check_orders` for case (d) above. Write two tests: a week without Monday must ring, and a complete week must not.

## Check yourself

<details>
<summary>Why is the limit from the formula for coin tosses too tight for order lines?</summary>

It assumes that all lines are independent. Lines of one invoice share the same customer, so there are far fewer independent cases than lines. Real weeks also differ for reasons that no formula knows.
</details>

<details>
<summary>Why compare with the training data and not with last week?</summary>

The model learned from the training data and does not know last week. A slow change, or a fault that is already a week old, looks normal next to last week.
</details>

## Summary

- A model never complains. Prices in pence make it more certain, not less.
- The reference is the training data of the model that reads the batch. Find it through the data key.
- Take limits from the history, in blocks as long as the batch. Coin-toss formulas ring too often, because lines come in invoices.
- Check shares inside groups. Tell the check when the batch should end, or it cannot notice a missing last day.
- Never use `drop_duplicates` as a repair. Some repeated lines are real sales.
- Plant faults to see what your checks can see, and choose limits on other weeks than those you report.

**Next: [10.7 Project 1: A Model Anyone Can Rebuild](07-project-rebuild.md).** You put the parts together, and somebody else tests whether your model can be made again.

## Further reading

- [Pandera: lazy validation](https://pandera.readthedocs.io/en/stable/lazy_validation.html). A short page that shows what the error report contains.
- [Online Retail II](https://archive.ics.uci.edu/dataset/502/online+retail+ii). Read the description again after the lab.
