# 4.26 Project 2: Plan Next Month's Load

An energy supplier has 20 business clients. Every week it must buy electricity for the next four weeks. If it buys too little, it pays a high price for the rest at the last minute. If it buys too much, it sells the surplus at a loss.

A colleague shows a model with a tiny error. You look closer and find that it uses yesterday's load as a column, also for day 28. On the day of the purchase, nobody knows the load of day 27. The score belongs to a one-day forecast, and the supplier needs a 28-day one.

In this project you build the honest version: three methods, tested the way they will be used, a range with measured coverage, and an amount to buy.

**You need:** lessons 4.20 to 4.25. **Time:** about a day.

The code is in [`code/project_load/`](../code/project_load/). `prepare.py` makes the data and `project.py` runs the test. **Neither has been run on the real data yet**, so this lesson shows no scores. The report in step 7 is a blank form for you to fill in.

## The task

**In:** the daily use of 20 clients in kWh, up to today.

**Out:**

1. a forecast for each client and each of the next 28 days
2. an 80% range around each of them
3. for each of the next four weeks, the kWh to buy for all clients together

A new forecast is made once a week.

## The starting point

| Function | From | Job here |
|---|---|---|
| `seasonal_naive` | [4.20](20-time-series-basics.md) | the baseline: repeat the last week |
| `rolling_origins`, `mase` | [4.21](21-testing-a-forecast.md) | forecast from many past dates, compare clients of different size |
| `lag_table` | [4.24](24-boosting-for-forecasts.md) | columns that were known on the day of the forecast |
| `known_widths`, `coverage`, `order_cost` | [4.25](25-forecast-ranges.md) | ranges, their test, and the cost of buying |
| `paired_range` | [4.8](../beginner/08-cross-validation.md) | a range for the difference between two methods |

`known_widths` calls `conformal_width` from lesson 4.25 for each step, with only the errors that were known at that time.

The data is [ElectricityLoadDiagrams20112014](https://archive.ics.uci.edu/dataset/321/electricityloaddiagrams20112014) from UCI (CC BY 4.0, page checked on 2026-12-23). It holds the load of 370 clients every 15 minutes. The text file is 678 MB, so give the first step some time and memory. Download the zip file from that page and put `LD2011_2014.txt` in `data/`.

## Step 1: Write the pass mark first

Fix it before you see any score. It is already in `project.py`:

| Part | Mark |
|---|---|
| Error | scaled error below seasonal naive, with the whole 95% range of the difference below zero |
| No lucky month | better than seasonal naive in every separate 28-day window |
| Coverage | the 80% ranges hold between 72% and 88% of the days |
| Coverage by distance | no week ahead below 70% |
| Decision | buying costs less than with seasonal naive and its own margin |

The coverage limits are a choice. A supplier with a small budget for surprises would ask for a higher floor. Change the numbers now if your case is different, and write one sentence on why.

There is a second way to finish well. If no method beats seasonal naive on the development dates, the script chooses naive itself, and only the two coverage lines are tested. **Shipping the simple method with a tested range is a good result.** Shipping a complex one that did not earn its place is not.

## Step 2: Prepare the data

```bash
uv pip install numpy pandas scikit-learn statsmodels
python code/project_load/prepare.py data/LD2011_2014.txt
```

Four decisions are hidden in this short script.

**From kW to kWh.** The file gives kW, which is a speed of use. Four readings of 8 kW make one hour at 8 kW, so 8 kWh: $(8 + 8 + 8 + 8)/4 = 8$. A day is the sum of 96 readings divided by 4.

**Which day does midnight belong to?** The labels mark the end of each quarter of an hour, so the reading labelled 00:00 belongs to the day before. The script moves each label back by 15 minutes, and then stops if any day does not have exactly 96 readings. If the labels meant something else, the first day would not have 96, and you would know at once.

**Clock changes.** The UCI page explains that every day has 96 readings, even the two days a year when the clock moves. In March the missing hour is filled with zeros. In October one hour holds the use of two. Take a client that uses a steady 10 kW:

| Day | Real hours | kWh |
|---|---|---|
| normal | 24 | 240 |
| March change | 23 | 230 |
| October change | 25 | 250 |

At the level of days nothing is broken. The client really used 230 kWh on the short day. So we leave these days alone. If you forecast quarter-hours one day, the zeros in March are not real and you must deal with them.

**Which clients?** Some clients joined after 2011, and the file shows zeros before that. A model trained on them would learn that load jumps out of nothing. We start in 2012 and keep clients with use above zero on every day **before 1 October 2014**. Then 20 are drawn at random with a fixed seed.

That date matters. If you also asked for use above zero in the last three months, you would drop clients who closed in that time. Real suppliers cannot do that in advance. And if you picked the clients after seeing scores, you would pick the easy ones.

## Step 3: Lock the last three months

The table has 1,096 days, from 2012 to 2014. The last 92 days, October to December 2014, are locked.

| Part | Forecasts made | Used for |
|---|---|---|
| Development | 52 weekly dates, September 2013 to September 2014 | choosing a method, finding mistakes |
| Locked | 10 weekly dates, October to early December 2014 | the final score, once |

Each forecast covers 28 days, and each method is fitted again on every date, on the days before it. The last development forecast ends on 30 September, so it never touches the locked part. In the `dev` run, the script cuts the locked days off before it does anything else.

The first 12 development dates are not scored. They only supply past errors, because a range needs some before it can start.

Ten locked dates sound like a lot. They are not. One forecast a week with 28 days each means that neighbours share 21 days. Only **three** of the ten do not overlap. Keep that number in mind when you read the result.

## Step 4: Three methods

**Seasonal naive** repeats the last seven days four times. It has no settings.

**Holt-Winters** ([lesson 4.22](22-exponential-smoothing.md)) follows level, trend and weekday pattern, with one model per client. The trend is damped, because a straight line drawn for 28 days can run far away. The script takes the level, trend and season from statsmodels but adds them up itself, because the forecast of versions 0.14.6 and 0.15.0 is off at 7, 14, 21 and 28 days (lesson 4.22).

**One shared boosting model** learns from all 20 clients. Three details make it work:

- **Ratios, not kWh.** A small shop and a factory have very different sizes. Each client's values are divided by its mean of the last 28 known days. The model predicts the ratio, and we multiply back. This also helps with growth, since trees cannot go above their training values.
- **Only known columns.** The table is built separately for each step from 1 to 28 with `lag_table(..., horizon=step)`, so a lag counts back from the day of the forecast. This is the mistake from the opening, removed by construction.
- **Last year.** The lag `364 - step` points at the same weekday 52 weeks before the target day. Check it: the last known day is `step` days before the target, and $step + (364 - step) = 364$. August holidays and December look different from other months, and this column lets the model see it.

The step is a column too, so one model serves all 28 days. It is trained on absolute error, because we score absolute error.

What is left out? The weather, because nobody knows it 28 days ahead. Public holidays are known in advance and could help. They are the first idea in "Go further".

## Step 5: Compare on the development dates

> Run it yourself: `python code/project_load/project.py dev`

This makes 52 forecasts with each method, prints one block per method, and saves the choice in `settings.json`.

### How the choice is made

The error is MASE from lesson 4.21, computed for each client and each date and then averaged. Every client counts the same, whatever its size. In kWh, the largest client would decide alone.

Remember that a MASE below 1 does not mean "better than naive", because the scale comes from the training days. So look at the line `minus naive`, which gives the difference with a 95% range. All 20 clients of one date stay together in the bootstrap, since a cold week hits all of them.

The script starts with the simplest method. It moves to the next one only if the whole range of the difference is below zero. A tie goes to the simpler method.

This range is still too narrow, because neighbouring dates share days. That is why the pass mark has a second line about separate windows.

### What to look at

| What you see | What to think of |
|---|---|
| boosting far better than the rest in week 1, equal in week 4 | normal: recent days help less and less |
| the error does not grow at all with distance, and is very low | look for a leak before you celebrate |
| one client with a much larger error | plot it: a closed site, a new machine, a holiday pattern |
| bias far from zero | the method always plans too high or too low, often because of growth |
| Holt-Winters bad on a few dates only | the trend caught a holiday week and carried it on |

You may change methods and run `dev` again as often as you like. Write down every version you tried. The number belongs in the report, because the best of 30 tries looks better than it is.

## Step 6: From a forecast to an amount

### The range per client

For each client and each of the 28 steps, the script sorts that client's known past errors and takes the 80% rank. Then it counts how many true days fall inside. Read coverage and mean width together.

### The amount to buy

A missing kWh costs 4 and a surplus kWh costs 1. These are example prices, and only their ratio matters. By lesson 4.25 the best amount is the $4/(4+1) = 0.8$ quantile of the week's total.

**Do not add up the clients' upper limits.** Take two clients whose errors are independent, with typical sizes 30 and 40 kWh. Together the typical error is $\sqrt{30^2 + 40^2} = 50$, not 70, because high and low partly cancel. Adding the limits would buy too much. If a cold week moves all clients together, less cancels. We do not have to guess how much. We take the past errors of the **total** and use their rank.

**By hand.** The forecast for one week is 1,000 kWh in total. Nine past errors of such totals, truth minus forecast, are

> -60, -40, -30, -20, 10, 20, 30, 50, 90

The rank is $\lceil 10 \times 0.8 \rceil = 8$, so the margin is 50 and we buy 1,050. Compare two possible weeks:

| Truth | Cost if we buy 1,050 | Cost if we buy 1,000 |
|---|---|---|
| 1,030 | 20 left over: 20 | 30 missing: 120 |
| 970 | 80 left over: 80 | 30 left over: 30 |

The margin loses a little in the second week and saves a lot in the first.

Time matters here too. The total for week 4 of an old forecast is known only after its last day. The script passes that day to `known_widths`, so a margin never uses a week that is not over.

The script prints the cost with and without the margin, for every method. If the margin does not lower the cost for the method you chose, its past errors did not look like the new ones. Check the bias first.

## Step 7: Open the locked months once

When you are happy with the choice, stop. Then:

> Run it yourself: `python code/project_load/project.py locked`

The script reads the choice from `settings.json`, makes the ten forecasts, prints each line of the pass mark, and writes `locked.json`. If that file exists, it refuses to run again.

All three methods are scored, but only the chosen one is judged. If another one turns out better on the locked months, write it down and **do not switch**. Choosing on the locked months would turn them into development data.

### How to read the outcomes

- **All lines pass.** Ship it, and say that the evidence is three separate months of one autumn.
- **The error passes, one window fails.** The method is better on average, but not reliably. Look at what happened in that window.
- **The error passes, the decision fails.** A lower average error does not always give cheaper buying. The method may be good for small clients, which count fully in MASE but hardly at all in the total. The decision is what the supplier pays for, so do not ship on the error alone.
- **Coverage fails low.** The locked months were harder than the year before. Look at the weeks around Christmas. The ranges contain only one earlier Christmas.
- **Coverage fails high.** The ranges are safe but too wide, and money goes into surplus.
- **Everything about beating naive fails.** Ship seasonal naive with its range if its coverage is fine, and say so.

### The report

One page. Copy this form and fill it in from your run.

**Setup**

| | |
|---|---|
| Clients with a full history, clients used, seed | fill in |
| Versions tried on the development dates | fill in |
| Chosen method | fill in |
| Date of the locked run | fill in |

**Locked months**

| | Seasonal naive | Holt-Winters | Boosting |
|---|---|---|---|
| Scaled error (MASE) | | | |
| Difference to naive, with range | none | | |
| Error in kWh, weeks 1, 2, 3, 4 | | | |
| Separate windows better than naive (of 3) | none | | |
| Coverage, weeks 1, 2, 3, 4 | | | |
| Mean width of the range | | | |
| Cost with margin | | | |
| Cost without margin | | | |

**In words**

- Ship it, or not? One sentence.
- The three clients with the largest error, and what their curves show.
- How much to buy for the next four weeks, and the margin inside that number.
- What this test cannot tell you.

For the last point, here are two to start with. The locked part covers only autumn and early winter. And the clients were chosen because they had been active for years, so nothing here speaks about new ones.

## Where it breaks

- **A client leaves or arrives.** Past errors know nothing about it. Planned changes must come from people who talk to the clients.
- **One total for all.** The margin protects the total. A single client can be far outside its range while the total looks fine.
- **Old data.** The file ends in 2014. The method carries over to today, but the numbers do not.
- **The price changes.** The 0.8 comes from "four to one". If the ratio moves, change `SHORT` and `SURPLUS`. The forecast stays the same.

## Go further

1. **Add public holidays.** The dates are known in advance, so the column is allowed. Predict which weeks will change, then run `dev`.
2. **Change the price ratio** to 1 to 1 and to 9 to 1. Work out the two quantiles first.
3. **One model per client.** Compare it with the shared model. For which clients would you expect it to win?

<details>
<summary>What to expect</summary>

1. Only weeks with a holiday in them, or with one in the days that a lag looks at. The model sees few holidays in the training years, so the gain may be too small to show.
2. $1/2 = 0.5$ and $9/10 = 0.9$. At 0.5 the margin is the median past error, so it only corrects bias. At 0.9 the script needs at least 9 past errors, because $\lceil 10 \times 0.9 \rceil = 9$.
3. For clients with a long, regular history that looks unlike the others. For the rest, the shared model can borrow patterns from 19 more clients.
</details>

## Summary

- Test the forecast that will be used: 28 days ahead, once a week, with only what was known on that day.
- Choose clients, methods and pass mark before the locked months are opened, and open them once.
- Overlapping forecasts are not separate evidence. Ten dates here hold three separate windows.
- A forecast becomes a decision through costs. Take the margin from past errors of the total, not from the sum of the ranges.
- If the simple method is not clearly beaten, ship the simple method.

**Next: [4.27 Predicting Is Not Changing](27-predicting-is-not-changing.md).** You can now say what will happen if nothing changes. The next part asks what happens if you change something.
