# 11.17 What Does One More Customer Cost?

A company adds a writing assistant to its \$10 plan. People love it. The number of customers grows every month, and so does the loss. Somebody shows that the average customer brings in more than they cost. That is true, and the company still loses money on every person who loves the feature most.

By the end you will be able to:

- work out what one customer leaves you each month, and find the kind of customer who costs you money
- compare an API with your own machines when the cost rises in steps
- find the month in which a move has paid for itself
- give a chance of losing money, where most plans give a single number

**You need:** lesson [11.2](02-sums-on-paper.md) (sums on paper) and lesson [7.26](../07-llm-applications/26-serving-and-cost.md) (what a request costs). **Time:** about 2 hours with the lab.

The code is in [`code/breakeven_lab.py`](code/breakeven_lab.py), in plain Python. The amounts in this lesson are examples unless a source is given.

## 1. One customer on paper

The plan costs \$10 a month. Two things must be paid from it:

- **\$2 for payment and support.** The card fee, and a share of the people who answer mail. We pay this for every customer, whether they use the assistant or not.
- **\$0.02 for each request.** This is the model. Lesson 7.26 shows how to get this number from tokens and prices.

What is left is the **margin** of the customer. With $P$ for the price, $f$ for the fixed part, $c$ for the cost of one request and $q$ requests a month:

$$
\text{margin} = P - f - c\,q
$$

It reaches zero at

$$
q^{*} = \frac{P - f}{c} = \frac{10 - 2}{0.02} = 400 \text{ requests a month}
$$

A customer above 400 requests is paid by the others.

### The average looks fine

Suppose 90% of the customers make 100 requests a month and 10% make 2,000. The average is

$$
0.9 \times 100 + 0.1 \times 2000 = 290 \text{ requests}
$$

That is below 400. The average customer leaves $10 - 2 - 0.02 \times 290 = 2.20$ dollars. Now look at the two groups:

| | Requests | Margin each | From 100 customers |
|---|---|---|---|
| Light users (90) | 100 | $8 - 2 = 6$ | \$540 |
| Heavy users (10) | 2,000 | $8 - 40 = -32$ | -\$320 |
| **Together** | 290 on average | 2.20 | **\$220** |

Nobody in this table uses 290 requests. The average describes a customer who does not exist. One heavy user eats the margin of more than five light ones ($32 / 6 = 5.3$).

A web page with a form hardly has this problem, because one more click costs almost nothing. A model is paid for at every request.

### How many heavy users can the plan carry?

Let $s$ be the share of heavy users. The plan breaks even when the light users exactly pay for them:

$$
6\,(1 - s) = 32\,s \quad\Rightarrow\quad s = \frac{6}{38} = 15.8\%
$$

We have 10%. That sounds safe. The next section shows why it is not.

## 2. The mix moves by itself

The 10% is the share among people who *sign up*. The share among people who *stay* can be different.

Say 6% of the light users cancel each month, and only 2% of the heavy ones, because heavy users need the product. (The share that cancels is called **churn**.) How long does a customer stay on average?

If a share $d$ leaves each month, then $(1 - d)$ of a group is left after one month, $(1 - d)^2$ after two, and so on. Counting the month they join, the average number of paid months is

$$
1 + (1 - d) + (1 - d)^2 + \dots = \frac{1}{d}
$$

So a light user stays $1 / 0.06 = 16.7$ months, and a heavy one $1 / 0.02 = 50$. Over their whole stay:

- a light user leaves $6 / 0.06 = 100$ dollars
- a heavy user leaves $-32 / 0.02 = -1600$ dollars

Take 100 new customers with the same 90 to 10 mix. Together they bring $90 \times 100 - 10 \times 1600 = -7000$ dollars. That is **a loss of \$70 for each new customer**, from a plan that earned \$2.20 a month on average.

Another view: if 100 people join every month for a long time, the group settles at $90 / 0.06 = 1500$ light and $10 / 0.02 = 500$ heavy users. So 25% are heavy, far above the 15.8% that the plan can carry. In the first months the mix is still close to 10%, and the plan looks healthy.

**Follow one group of customers from the month they joined.** Such a group is called a **cohort**. If the margin per customer falls as the cohort gets older, the mix is moving.

## 3. Four repairs, with their price

Start again from the table: 100 customers and \$220 a month.

| Repair | Light user | Heavy user | From 100 customers |
|---|---|---|---|
| Today | \$6 | -\$32 | \$220 |
| Limit of 1,000 requests | \$6 | $8 - 20 = -12$ | \$420 |
| Half the cost per request | \$7 | $8 - 20 = -12$ | \$510 |
| Price of \$12 | \$8 | $10 - 40 = -30$ | \$420 |
| 500 requests included, then \$0.03 each | \$6 | $8 - 40 + 45 = 13$ | \$670 |

The last column assumes that nobody changes what they do. People do change, so ask of each repair who would leave.

**A higher price drives away the wrong people.** The heavy user still has a bargain. How many light users can we lose before the \$12 plan is worse than today? With $L$ light users left:

$$
8L - 10 \times 30 = 220 \quad\Rightarrow\quad L = 65
$$

If more than 25 of the 90 leave, the price rise earned less than doing nothing.

**A limit** is easy to build and to explain. It also stops one customer with a script from running up any bill at all. But 1,000 requests is above the break-even of 400, so each heavy user still loses \$12.

**A charge for extra use** is the only row where the heavy user pays their own way, because \$0.03 is above our cost of \$0.02. If half of the heavy users leave because of it, we still have $540 + 5 \times 13 = 605$ dollars. The drawback is a bill that customers cannot predict, so show them a counter and let them set a maximum.

**A cheaper request** hurts nobody, if the answers stay as good. Shorter prompts and prefix caching (lesson 7.26), or a small model for easy questions (lesson [11.12](12-routing.md)), are the ways to get there. It needs engineering time, and a test that the quality did not fall.

A reasonable order: the limit this week, as protection. Then the cheaper request. Then the charge, if the cohorts still show a loss.

## 4. What must the margin pay for?

**The fixed costs.** Say the team and the office cost \$44,000 a month. At \$2.20 each, we need $44{,}000 / 2.20 = 20{,}000$ customers before the first dollar of profit.

**Winning a customer.** Say adverts and trials cost \$33 for each new customer. At \$2.20 a month it takes $33 / 2.20 = 15$ months to get that back, if everybody stays. They do not. With 5% leaving each month (one kind of customer, to keep it simple), a customer brings $2.20 / 0.05 = 44$ dollars in total. After $m$ months we have received

$$
44 \times (1 - 0.95^{m})
$$

This reaches \$33 when $0.95^m = 0.25$, which takes $\ln 0.25 / \ln 0.95 = 27$ months, not 15. With 8% leaving, the total is only \$27.50. Then we never get the \$33 back, and every advert makes the company poorer.

So a company can have a good margin and still run out of cash because it grows.

## 5. An API or your own machines

Now a different product. An API charges \$0.004 for each request. The alternative is three rented GPUs. Lesson 7.26 found one H100 at [\$5.49 an hour](https://www.together.ai/pricing), read on 23 December 2026. With 730 hours in a month:

$$
3 \times 5.49 \times 730 = 12{,}023 \text{ dollars}
$$

We add \$20,000 a month for the people who install updates, answer alarms and test new models. Together \$32,023. The two are equal at

$$
\frac{32{,}023}{0.004} = 8.0 \text{ million requests a month}
$$

Notice what the people do to this number. Without them it would be 3.0 million. **Below a few machines, you are mostly comparing an API with salaries.**

### Can three machines carry it?

A month has $730 \times 3600 = 2{,}628{,}000$ seconds:

- 8 million requests a month are 3.04 a second on average.
- If the busiest hour has three times the average, that is 9.1 a second.
- One of the three machines is a spare. So two must carry it, 4.6 each.
- We plan to use 60% of what a machine can do, because waiting grows fast above that (lesson [11.3](03-queues.md)). So a load test must show $4.6 / 0.6 = 7.6$ requests a second for each machine.

If your load test says 5, three machines are not enough and the 8.0 million is wrong.

### The cost rises in steps

Suppose the test passes at just 7.6. Then one machine carries 4 million requests a month, and two carry 8 million. At 8.0 million, the machines are exactly full. One request more needs a fourth machine:

| Requests a month | Machines, with a spare | Own cost | API at the top of the row |
|---|---|---|---|
| up to 4 million | 2 | \$28,015 | \$16,000 |
| up to 8 million | 3 | \$32,023 | \$32,000 |
| up to 12 million | 4 | \$36,031 | \$48,000 |

![The API cost is a straight line and the cost of own machines rises in steps. They meet at 9.0 million requests](images/17-steps.svg)

So the lines do not meet at 8.0 million after all. In the third row they are equal at $36{,}031 / 0.004 = 9.0$ million. The smooth sum was off by one million, because it did not ask whether the machines were full.

With other prices the lines can cross more than once. So look for the volume from which your own machines *stay* cheaper. The function `crossover` tries every volume to find it.

### What if the API gets cheaper?

At \$0.003 a request, the API costs \$36,000 for 12 million, just below our \$36,031. We need the next step, five machines for \$40,038, and the lines meet at 13.3 million. A price cut of 25% moved the answer by almost half. The provider decides this input, not you. And if you signed for a year of machines, you cannot follow the price down.

## 6. So what does one more customer cost?

There are three honest answers.

- **Marginal cost** is what the bill grows by if one more comes. On the API it is \$0.004 a request. On your own machines it is zero, until they are full.
- **Average cost** is everything divided by everyone. At 6 million requests, our three machines cost $32{,}023 / 6{,}000{,}000 = 0.0053$ dollars a request.
- **Step cost** is the next machine: \$4,008 a month, for the one customer who no longer fits.

Which one do you use?

| Decision | Use |
|---|---|
| Should we run a night job on machines that stand idle? | Marginal. It is nearly free. |
| What price makes this product pay for itself? | Average, at the volume you really expect |
| Should we sign one large customer? | Step. Does their peak fit into what we have? |

The usual mistake: a team has idle machines, so it prices a new feature at its marginal cost, near zero. The feature succeeds and fills the machines. Now the price was set for a cost that no longer exists.

Failed and repeated requests also cost money, and help nobody. So count the cost for each *useful* result, as lesson 9.15 (Reading a cloud bill) does, or for each finished task, as lesson [11.12](12-routing.md) does.

## 7. When has the move paid for itself?

Being cheaper per month is not enough. Moving costs money first. Take 12 million requests a month, where we save $48{,}000 - 36{,}031 = 11{,}969$ dollars each month. Say the move needs \$50,000 of engineering. That looks like $50{,}000 / 11{,}969 = 4.2$, so it has paid for itself in month 5.

But nobody switches in one night. If both systems run side by side for two months, we pay the API for those months too: $2 \times 48{,}000 = 96{,}000$ dollars. So the real cost of the move is \$146,000, and $146{,}000 / 11{,}969 = 12.2$. That is month 13. **The double running cost more than the engineering.** Lesson [11.20](20-migrations.md) shows how to keep that time short and safe.

When volume and cost change from month to month, dividing no longer works. So write down the total spent by the end of each month, for both choices, and compare the two lists:

```python
def cumulative(one_time, monthly):
    totals, spent = [], one_time
    for cost in monthly:
        spent += cost
        totals.append(spent)
    return totals


def payback_month(new, old):
    if len(new) != len(old):
        raise ValueError("both lists must cover the same months")
    month = None
    for i in range(len(new) - 1, -1, -1):              # walk back from the end
        if new[i] > old[i] and not math.isclose(new[i], old[i]):
            break
        month = i + 1
    return month
```

A small check: a machine for \$900 replaces a service for \$75 a month. The totals are equal after $900 / 75 = 12$ months, and the function gives 12.

Why walk back from the end? The new choice can be ahead for a while and fall behind again when a step comes. We want the month after which it *stays* ahead. If it is behind at the end, the answer is `None`, which means "not within these months". Choose the number of months before you look. A plan that pays back only over five years is a bet that nothing changes for five years.

## 8. Every input is a guess

Back to the \$10 plan. Before launch, we do not know the \$0.02, the 10% or the 2,000 requests. Write a low, a middle and a high value for each, and move one at a time while the others stay in the middle:

| Input | Low | Middle | High | Margin at low | Margin at high |
|---|---|---|---|---|---|
| Payment and support | \$1.50 | \$2.00 | \$3.00 | 2.70 | 1.20 |
| Cost per request | \$0.012 | \$0.02 | \$0.035 | 4.52 | -2.15 |
| Requests, light user | 60 | 100 | 150 | 2.92 | 1.30 |
| Requests, heavy user | 1,000 | 2,000 | 4,000 | 4.20 | -1.80 |
| Share of heavy users | 5% | 10% | 20% | 4.10 | -1.60 |

Check one: with 20% heavy users the average is $0.8 \times 100 + 0.2 \times 2000 = 480$ requests, so $8 - 9.60 = -1.60$.

Three inputs can sink the plan alone. The other two cannot. So measure those three first.

### The middle values do not give the middle result

Look at the ranges. The cost per request can be 0.008 below the middle, or 0.015 above it. Heavy use can be 1,000 below, or 2,000 above.

If we draw each input from a triangle shape (low, middle, high), its average is $(\text{low} + \text{middle} + \text{high}) / 3$. That gives \$2.167, \$0.02233, 103.3 requests, 2,333 requests and 11.67%. Put these in:

$$
0.8833 \times 103.3 + 0.1167 \times 2333 = 363.5 \text{ requests}
$$

$$
10 - 2.167 - 0.02233 \times 363.5 = -0.28 \text{ dollars}
$$

(We may put averages into a product here because we draw each input on its own.)

With the middle guesses, the plan earns \$2.20 per customer. Averaged over everything that could happen, it **loses** 28 cents. The single number hid that the bad surprises are larger than the good ones.

### Two kinds of uncertainty

- **We do not know the true share of heavy users.** Only a test with real users helps.
- **We may be unlucky.** Even if the true share is 10%, a pilot with 50 customers can get 8 heavy users by chance. That is 16%, above the limit of 15.8%. The binomial formula puts the chance of 8 or more at 12%. With thousands of customers this risk almost disappears.

So a pilot of 50 is weak evidence about the mix, in both directions.

## 9. The lab

The simulation creates many possible worlds. In each one it draws all five inputs from their triangles, then draws which customers are heavy, and works out the margin. The share of worlds below zero is the **chance that the plan loses money**, if your ranges are right.

- **Compared:** 50 against 500 customers, and all inputs uncertain against one input known.
- **Baseline:** the single number from the middle guesses, \$2.20.
- **Scores:** the chance of a loss, and the range that holds the middle 90% of the worlds.
- **Honest check:** the first lines must repeat the table of section 8.

> Run it yourself: `python breakeven_lab.py`

How to read it:

- **The chance of a loss is about the same for 50 and 500 customers.** Then luck matters little, and your poor knowledge of the inputs is the risk. More customers will not fix it. Measuring will.
- **Knowing one input lowers the chance a lot.** Pay for that measurement first. If it hardly moves, leave that guess rough.
- **`payback_month` gives `None`.** The move did not pay within 24 months at that growth.

Then put your own values into `GUESSES`, and write down the chance of a loss that you would accept *before* you run it. For a feature you can switch off next week, that may be high. For a one-year contract, it should be low.

The simulation draws each input on its own. If a new model costs more per request and also attracts more heavy users, the bad worlds are worse than the lab shows.

## 10. Where it breaks

**The price list has a line you did not read,** such as writing to a cache. After the first week, compare your sum with the real bill.

**Free customers.** They have costs and no price. If 20 free users each cost \$0.10 a month for every paying one, then the paying customer carries \$2 more. In our plan that leaves 20 cents of the \$2.20.

**People left out.** "The team will look after the machines on the side." Write the hours down.

## Exercises

**1. Break-even.** A plan costs \$20, with \$3 of payment and support, and a request costs \$0.05. How many requests can a customer make? If 5% of customers make 3,000 and the rest make 80, what does the average customer leave? (Answer: $17 / 0.05 = 340$. The average is $0.95 \times 80 + 0.05 \times 3000 = 226$ requests, so $17 - 11.30 = 5.70$ dollars.)

**2. The share you can carry.** In exercise 1, at which share of heavy users does the plan break even? (Answer: a light user leaves $17 - 4 = 13$, a heavy one $17 - 150 = -133$. So $s = 13 / 146 = 8.9\%$.)

**3. Steps.** Use the machines from section 5 (\$4,007.70 each, one spare, \$20,000 for people, 4 million requests per machine). The API costs \$0.005. From which volume are your own machines cheaper? (Answer: with three machines, $32{,}023 / 0.005 = 6.4$ million, and that is below their limit of 8 million, so it counts. With two machines it would be 5.6 million, which is above their limit of 4 million, so that one does not. At the next step, 8 million, the API costs \$40,000 against \$36,031, so own machines stay ahead.)

**4. Card fees.** Stripe's [standard price](https://stripe.com/pricing) for a US card is 2.9% plus \$0.30 per payment (read on 23 December 2026). Compare twelve payments of \$10 with one of \$120. (Answer: $12 \times 0.59 = 7.08$ dollars against $3.48 + 0.30 = 3.78$. Paying yearly saves \$3.30 per customer, more than one month of our \$2.20 margin.)

**5. Harder.** Change `simulate` so that light and heavy users cancel at the rates of section 2, and follow a cohort for 36 months. In which month does the total margin of the cohort start to fall? (Answer by hand: 90 light users bring $540 \times 0.94^m$ and the heavy ones cost $320 \times 0.98^m$ in month $m$, counted from 0. They are equal when $(0.98/0.94)^m = 540/320$, so $m = \ln 1.6875 / \ln 1.04255 = 12.6$. From about the 14th month, each month makes the cohort poorer.)

## Check yourself

<details>
<summary>The average customer leaves 2.20 dollars. Why might growth still make the loss bigger?</summary>

The average can hide a group that costs more than it pays. If that group stays longer or grows faster, its share rises and the average turns negative. Winning customers also costs money now and pays back later.
</details>

<details>
<summary>Your machines are half empty. Is one more request free?</summary>

For today's bill, yes. For the price of a product, no. Once the machines are full, the next request costs a whole machine.
</details>

## Summary

- Price a customer as price minus fixed part minus cost per request times requests. Then do it for each group, because the average customer may not exist.
- The mix moves. Heavy users who stay longer turned \$2.20 a month into a loss of \$70 per new customer.
- An API costs a straight line, your own machines cost steps. Check that the machines can carry the volume at which you claim to break even.
- Count double running and people. In our examples they were larger than the machines or the engineering.
- Give a range and a chance of losing money, and measure first the input that can sink the plan.

**Next: [11.18 Build or buy](18-build-or-buy.md).** The same sums over three years, for a whole tool, with a contract to sign and a finance lead to convince.

## Further reading

- Savage, [*The Flaw of Averages*](https://searchworks.stanford.edu/view/8103947) (2009). A whole book about the mistake in section 8: one number in the place of an uncertain one.
