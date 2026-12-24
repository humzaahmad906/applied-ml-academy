# 10.9 Was the List Right?

It is Monday 6 June. For five weeks the account team has called 100 people a week. The lead asks you: "Is the list any good?"

A colleague looks up the 100 names of last week. Only 9 of them have bought something (an example). "Excellent," says the colleague. "These were the right people to call. They really do stay away."

But that list is seven days old. We predicted what happens within *30* days, and 23 of them have not happened yet. Perhaps 40 of these people will still buy. Nobody can know today.

In this lesson you find out which lists can be judged, and what you may say about them.

By the end you will be able to:

- say on which day a list can be judged
- fill in a score sheet with one row for each Monday
- say how much of a difference can be luck
- name one thing that the sheet can never show

**You need:** lessons [10.1](01-a-notebook-is-not-a-product.md) and [10.8](08-run-it-every-monday.md), with the lists that you made in its rehearsal. **Time:** about 1.5 hours with the lab.

The code is [`code/was_it_right.py`](../code/was_it_right.py). It was tried on the invented shop only, so this lesson reports no results.

## 1. What the job has kept

To judge a list, you need more than the list. In lesson 10.8 the job wrote the chances of **all** customers into `chances/2011-05-02.csv`, and not only the 100 names. It answers two questions:

- **How often did everybody buy?** Say that 24 of your 100 names bought. That is a good list if 45% of all customers bought, and a useless one if 24% of all customers did.
- **Whom would the four numbers have called?** The column `base` holds the chance from the simple rule of lesson 10.1. So we can write the list that the rule would have made, and compare.

From the 100 names alone you can answer neither.

The answers themselves come from the orders. For each customer we ask: is there a purchase in the 30 days from that Monday on, which was not cancelled? This must be exactly the question that the model learned. So we do not write it a second time. We call the function that made the training labels:

```python
def bought(orders, customers, monday):
    return _label(orders, pd.DataFrame({"customer": customers}), pd.Timestamp(monday)).to_numpy()
```

## 2. When may you look?

Lesson 10.1 had a word for this: a label is **closed** when its 30 days are over. A list closes on the same day, 30 days after its Monday, at 00:00.

| Monday | 2 May | 9 May | 16 May | 23 May | 30 May | 6 June |
|---|---|---|---|---|---|---|
| Closes | 1 June | 8 June | 15 June | 22 June | 29 June | 6 July |

Check the first one. May has 31 days, so 30 days after 2 May is 1 June.

So on 6 June you may judge **one** list, the oldest. On Monday 4 July you may judge five.

What about the others? **An open list has no score.** It does not have a low score, and not a "score so far". The 9 buyers of our colleague can only become more. Any number that you write down today looks too good. So the sheet leaves the row empty.

## 3. The sheet, by hand

Here is a tiny shop with ten customers. The team can call three. All numbers are examples.

| Customer | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|---|---|---|---|---|---|---|---|---|---|---|
| Chance | 0.15 | 0.20 | 0.25 | 0.35 | 0.40 | 0.50 | 0.60 | 0.70 | 0.80 | 0.85 |
| Bought | no | no | yes | no | yes | no | yes | yes | yes | yes |

The model lists the three lowest chances: customers 1, 2 and 3. Suppose the four numbers would have listed 2, 3 and 5. Now count:

| In the sheet | Question | Here |
|---|---|---|
| `list_rate` | How many on our list bought? | 1 of 3 = 0.33 (customer 3) |
| `all_rate` | How many of all customers bought? | 6 of 10 = 0.60 |
| `base_rate` | How many on the list of the four numbers bought? | 2 of 3 = 0.67 (customers 3 and 5) |
| `mean_chance` | What did the model expect on average? | 4.80 / 10 = 0.48 |

On this list a *low* rate is good. We want to call people who would stay away. Someone who comes back anyway did not need the call.

Read the numbers in pairs:

- **0.33 against 0.60.** Our list is better than calling just anybody.
- **0.33 against 0.67.** It also beats the simple rule. But by how much? Both lists hold customers 2 and 3. The whole difference is that we called customer 1, and the rule would have called customer 5. One customer.
- **0.48 against 0.60.** The model expected fewer buyers than there were. It is a little too gloomy.

How many would be enough?

## 4. How much is luck?

Imagine a shop in which each customer on the list buys with a chance of exactly 40%. Nothing ever changes. Will you count 40 buyers among 100 names every week? No, just as 100 coin tosses do not always give 50 heads.

For $n$ customers who decide on their own, with a true rate $p$, there is a formula for how far the counted rate usually strays:

$$
1.96 \times \sqrt{\frac{p(1-p)}{n}}
$$

In about 95 of 100 weeks, the counted rate lies within this distance of the true one. The number 1.96 belongs to the 95%. For 100 names and 40%:

$$
1.96 \times \sqrt{\frac{0.4 \times 0.6}{100}} = 1.96 \times 0.049 = 0.096
$$

That is **9.6 points either way**. A list with a true rate of 40% can show 31% one week and 49% another, and nothing has happened. For a true rate of 24% it is 8.4 points.

So if the rate goes from 38% to 33%, do not celebrate.

### Two lists for the same Monday

Now the harder question. Is our list better than the list of the four numbers?

Say that 70 of the 100 names are on both lists. These 70 people cannot decide anything. Whatever they do, they count the same for both. Only the names that a list has **for itself** matter, 30 on each side:

| | Own names | Of these bought |
|---|---|---|
| Our list | 30 | 9 (30%) |
| The four numbers | 30 | 15 (50%) |

These are example values. Our list has 6 buyers fewer, and per 100 names that is 6 points. How much could be luck? We add up the wobble of both groups:

$$
\frac{1.96 \times \sqrt{30 \times 0.3 \times 0.7 + 30 \times 0.5 \times 0.5}}{100}
= \frac{1.96 \times \sqrt{13.8}}{100} = 0.073
$$

Luck alone can make 7.3 points, and we saw 6. **One Monday proves nothing**, although 9 against 15 looked like a clear win.

### Five Mondays

With more Mondays, luck shrinks. Five Mondays of this kind would bring it down to $7.3 / \sqrt{5} = 3.3$ points, if they were independent. Then 6 points would be more than luck.

But they are not independent. Many customers of 9 May were there on 2 May too, and their 30 days overlap. Someone who stays away for all of May counts in every list. So the true distance is wider than 3.3, and the formula cannot tell you how much. The function `customer_range` from lesson 10.1 can, because it draws whole customers with all their weeks. Exercise 4 uses it.

A simple habit: say how far luck can move a rate in the same sentence as the rate.

## 5. Are the chances themselves true?

The sheet has one more pair: what the model expected on average, and what happened. Take 1,000 customers. The average chance was 46%, and 41% bought (example values). Luck explains about 3 points either way for 1,000 customers. The gap is 5, so somebody should look.

Look in this order:

1. **At the data.** Is a day of orders missing? Then some buyers were not counted.
2. **At the season.** Was it a slow month? The model learned from a whole year.
3. **At the model.** Perhaps customers now behave in another way.

If the *order* of the names is good, the team need not care today. But as soon as somebody uses the chance as a number ("we call everybody below 20%"), it has to be true. [Lesson 4.12 (Can You Trust the Probability?)](../../04-machine-learning/beginner/12-calibration.md) goes further.

## 6. What the sheet can never show

Why does the team call these people? To bring them back.

Now suppose that it works. A customer has a chance of 0.20 to buy. The call lifts it to 0.35 (example values). If the calls help everybody on the list in this way, 35 of 100 buy, and not 20. The sheet says that the list got worse. **It looks worse because it worked.**

The sheet cannot tell a bad list from a good call.

In our data nobody was called, because the team is invented. So our sheet is clean. In a real shop you need two things:

- **Write down who was called.** Not everybody on the list is reached.
- **Leave a few people on the list uncalled, chosen at random.** What they do shows how good the list was. The difference between them and the called ones shows what the calls did.

At random is the important part. If the team chooses, they will leave out the hopeless ones, and the comparison is worth nothing. [Lesson 10.27](../intermediate/27-when-to-retrain.md) does the sums for such a group. [Lesson 4.27 (Predicting Is Not Changing)](../../04-machine-learning/intermediate/27-predicting-is-not-changing.md) explains why nothing else will do.

## 7. What do you say on Monday?

The lead wants an answer, not a table. There are three:

| Answer | When |
|---|---|
| "Keep the model." | Over the closed lists, it beats the rate of all customers and the four numbers, by more than luck |
| "Go back to the four numbers." | Over enough closed lists, the model is not better than they are. It does not earn its place |
| "I cannot tell yet. Ask me on 4 July." | Too few lists are closed, or the difference is within luck |

The third one is a good answer. It has a date.

What if five lists are closed and the difference is still within luck? Then lesson 10.1 has already told you the rule: a model that does not *clearly* beat the baseline has to go. Decide before you look how long you are ready to wait.

One rule goes with all three. **Do not change the model until the sheet looks nice.** If you try ten versions and keep the one with the best May, then May has helped to choose the model. It is no longer a test. For a new model, you need new Mondays.

## 8. The lab

All commands run from the folder `10-mlops/`. You need the five Mondays of the rehearsal in lesson 10.8. With the invented shop, add `--toy` to `run` and `sheet`.

**1. The sums.** Start with sections 3 and 4:

> Run it yourself: `python code/was_it_right.py hand`

**2. One more Monday.** The story is on 6 June, so make that list as well:

> Run it yourself: `python code/every_monday.py run --date 2011-06-06`

If it is held, read the sentence and decide, as in lesson 10.8.

**3. The sheet on 6 June.** Before you start it, write down how many rows will have numbers.

> Run it yourself: `python code/was_it_right.py sheet --today 2011-06-06`

`--today` plays the date. The script first cuts off all orders from that day on. So the sheet cannot see the future.

The sheet has the four columns of section 3, the number of `shared` names, the state, and the model that made the list. The state is `closed`, `open`, or `held` if there was no list. If you followed the rehearsal, 30 May was made by `second`. Do not mix its row with the others when you speak about `first`.

**4. The sheet on 4 July.**

> Run it yourself: `python code/was_it_right.py sheet --today 2011-07-04`

What changed? More rows are closed now. The row of 2 May must be the same as before, to the last digit. If a closed row moves, something is wrong: the orders were changed later, or the script looked too early.

**5. Read it.**

| What you see | What it means |
|---|---|
| `list_rate` is far below `all_rate` in every closed row | The list finds people who stay away |
| `list_rate` is not below `all_rate` | The list is no better than chance. Check first that it was sorted from the lowest chance up |
| `list_rate` and `base_rate` are within luck | You cannot show that the model beats the four numbers. Look at `shared`: with 90 shared names, the two can hardly differ |
| `mean_chance` is far from `all_rate` | The three steps of section 5: data, season, model |
| One Monday is very different from the others | Look at that week before you look at the model. Was the list released although the check rang? |

**6. Say it.** Write two sentences to the team lead, one for 6 June and one for 4 July.

With `--toy` the lists have only 20 names, and luck moves a rate of 40% by 21 points either way. So the toy sheet shows you how the script works, and nothing about any model.

> A test of the script on the invented shop: `python code/was_it_right.py check`

## 9. Where it breaks

**Orders arrive late.** If Sunday's orders reach you on Tuesday, a list that closes on Monday misses some buyers. Wait two more days before you judge it. The 30 days stay 30 days; only the day on which you look moves.

**A customer gets a new number.** Two accounts are joined into one. The old number never buys again, and the sheet counts a customer who stayed away. If your shop does this, ask for the list of changes.

**The orders end too early.** You ask for the sheet of 4 July, but your file of orders stops on 6 June. A careless script would find no purchases and report wonderful lists. Ours stops with an error if the orders end more than a day before a list closes.

**You judge yourself.** The person who built the model also makes the sheet, and nobody else reads it. Send the sheet to somebody who makes calls.

## Exercises

**1. The date.** You look at the sheet every Monday. On which Monday can you first judge the list of 23 May? (Answer: it closes on 22 June, a Wednesday. So on Monday 27 June.)

**2. By hand.** A list has 100 names and a true rate of 30%. How far can luck move the counted rate? (Answer: $1.96 \times \sqrt{0.3 \times 0.7 / 100} = 0.090$, so 9.0 points either way.)

**3. Nearly the same list.** Two lists share 90 names. Of our own 10 names 2 bought, and of the other 10 it was 5. What is the difference between the two rates, and is it more than luck? (Answer: 3 buyers per 100 names, so 3 points. Luck: $1.96 \times \sqrt{10 \times 0.2 \times 0.8 + 10 \times 0.5 \times 0.5} / 100 = 0.040$, so 4.0 points. No.)

**4. Harder: all five Mondays.** Use `customer_range` from lesson 10.1 on the five closed Mondays to get a range for the difference between the two lists. Then write two sentences to the team lead: one with a number, and one with what you do not know.

<details>
<summary>One way to do it</summary>

Give each customer of each Monday a value: 1 if they bought and are only on our list, -1 if they bought and are only on the list of the four numbers, and 0 otherwise. The sum of these values, divided by the $5 \times 100$ names, is the difference between the two rates.

```python
import sys
sys.path.append("code")
import pandas as pd
from monday_list import make_list
from shop_lab import customer_range, load_orders
from was_it_right import bought

orders, size, parts = load_orders(), 100, []
for monday in pd.date_range("2011-05-02", "2011-05-30", freq="7D"):
    kept = pd.read_csv(f"data/weekly/chances/{monday:%Y-%m-%d}.csv")
    base_list = make_list(kept, kept["base"], size)["customer"]
    side = kept["on_list"] - kept["customer"].isin(base_list)
    kept["value"] = bought(orders, kept["customer"], monday) * side
    parts.append(kept)
rows = pd.concat(parts)
scale = len(rows) / (5 * size)
low, high = customer_range(rows["customer"], rows["value"])
print(rows["value"].mean() * scale, low * scale, high * scale)
```

`customer_range` works with the average over all rows, so we multiply by the number of rows and divide by the number of names. For the invented shop, use `toy_orders`, `size = 20` and `data/weekly_toy`.

A negative number is good: fewer people on our list bought. If the range includes zero, you cannot say that one list is better. Two sentences could be: "Over five Mondays, X fewer of our 100 names bought than on the simple list, and the range is from Y to Z. All five Mondays lie in May, so I do not know whether this holds in autumn." If one of the five lists came from another model, say that too.
</details>

## Check yourself

<details>
<summary>Why does an open list have no score, and not a low one?</summary>

Some of its 30 days have not happened yet. People who have not bought so far may still buy. Every number would be too low, and on our list a low number looks good.
</details>

<details>
<summary>Why does the job keep the chances of all customers?</summary>

To compare. The rate on the list means something only next to the rate of all customers and next to the list that the simple rule would have made. Neither can be computed from the 100 names.
</details>

<details>
<summary>Why do names that are on both lists not count in the comparison?</summary>

Whatever they do, they add the same to both rates. Only the names that a list has for itself can make a difference.
</details>

<details>
<summary>How can a good call spoil the sheet?</summary>

It brings the customer back. The sheet then counts one more buyer on the list, and the list looks worse. A few uncalled people, chosen at random, show how good the list really was.
</details>

## Summary

- A list can be judged 30 days after its Monday. Before that it has no score.
- Read the rate of the list next to the rate of all customers and next to the list of the four numbers. That is why the job keeps all chances.
- With 100 names, luck moves a rate of 40% by almost 10 points either way. Between two lists, only the names that they do not share count.
- If the calls work, the list looks worse. Only a random group without calls can tell the two apart.
- "I cannot tell yet, ask me on 4 July" is a good answer.

**Next: [10.10 Project 2: Six Mondays](10-project-six-mondays.md).** Now you do all of it at once: six Mondays in a row, with one bad delivery and one bad model waiting for you.

## Further reading

- [Lesson 4.12 (Can You Trust the Probability?)](../../04-machine-learning/beginner/12-calibration.md). How to check a chance as a number, and how to repair it.
- [Lesson 10.25 (Is It Still Right?)](../intermediate/25-late-labels.md). The same question for a team: what an early look can and cannot tell, and which chart of late answers is always wrong.
