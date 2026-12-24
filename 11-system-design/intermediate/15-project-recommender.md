# 11.15 Project 2: Design and Simulate a Recommender

The owner of a reading app writes to you:

> "People open the app, see the same popular articles as everybody else, and leave. We have 200,000 articles and 3 million readers a day. I want a front page that fits each reader. It must never be slow, and it must never be empty."

You will hand in two things: a design document that the owner can read, and a simulation that tests it, including three bad days. The pass mark is fixed before you see any score.

**You need:** lessons [11.1](../beginner/01-from-request-to-design.md), [11.4](../beginner/04-sums-on-paper.md) to [11.7](../beginner/07-when-parts-fail.md), [11.10](10-two-stage-ranking.md) and [11.11](11-learning-from-clicks.md), and [11.9](09-owning-a-design.md) for step 7. **Time:** about two days.

The code is in [`code/project_recommender/`](../code/project_recommender/). [`reader_app.py`](../code/project_recommender/reader_app.py) is the product and [`evaluate.py`](../code/project_recommender/evaluate.py) is the test. **Neither has been run at full size**, only on toy settings to check that the code works. So this lesson shows no scores, and the report at the end is a blank form.

The code needs NumPy. If you have not installed it yet, see [Set up once](../README.md#setup).

## What is already written

| Function | From | Job here |
|---|---|---|
| `peak_rate`, `machines`, `monthly_cost` | [11.4](../beginner/04-sums-on-paper.md) | sizes and money |
| `poisson_arrivals`, `simulate_queue`, `percentile` | [11.5](../beginner/05-queues.md) | readers arriving, and how long they wait |
| `make_world`, `factorize`, `features`, `fit_logistic` | [11.10](10-two-stage-ranking.md) | a world with a known truth, and both stages |
| `looking`, `estimate_look` | [11.11](11-learning-from-clicks.md) | how readers look at places, and how we measure it |

New here are the log of an old system, a `Recommender` with two sources and a fallback, and a line of readers with a limit on the wait.

## Step 1: Ask, then assume

Write down questions for the owner first. This project assumes these answers:

| Question | Assumed answer |
|---|---|
| What is a good front page? | Readers find something to read. We count expected clicks, and we know that a click is not the goal |
| How often do readers open the app? | 4 times a day, an example value |
| How uneven is the day? | The busiest time has 4 times the average |
| How old may a page be? | A few minutes, if the reader opens the app again |
| What may never be shown? | Articles already seen, and those a rule forbids |
| What happens when we are overloaded? | A less personal page is fine. An empty or late page is not |

The last answer shapes the design more than any choice of model.

## Step 2: Do the sums

3 million readers with 4 visits make 12 million pages a day. That is 139 a second on average, and 556 a second at the busiest time.

**The first stage.** With 64 numbers of 4 bytes, 200,000 articles take 51 MB. That fits in the memory of every machine. Do we need an approximate index? In [lesson 7.12](../../07-llm-applications/intermediate/12-vector-search.md), an exact search over 200,000 vectors of 128 numbers took 10.6 ms on one processor thread. We plan with 10 ms and keep the simple exact search for now.

**The second stage.** 500 candidates at an example 20 microseconds take 10 ms. Together one page needs 20 ms of work, so one core makes 50 pages a second.

**The cache.** If a reader comes back within a few minutes, we show the stored page, which costs 1 ms. Say that this covers 60% of visits. The average work is then

$$
0.6 \times 1 + 0.4 \times 20 = 8.6 \text{ ms}
$$

or 116 pages a second for each core.

**The machines.** We plan to keep cores 60% busy and add one spare. There are two ways to count:

| | Counting on the cache | As if there were no cache |
|---|---|---|
| Pages a second for each core | 116 | 50 |
| Cores needed | 556 / (116 × 0.6) = 8.0, so 8 | 556 / (50 × 0.6) = 18.5, so 19 |
| With one spare | **9** | **20** |
| At an example \$0.05 per core-hour | \$328.50 a month | \$730 a month |

**The log.** 12 million pages with 10 articles each are 120 million rows a day. At 50 bytes a row that is 6 GB a day.

> Run it yourself: `python code/project_recommender/evaluate.py sums`

Check that you get the same numbers by hand. Then change one input at a time and see which one moves the bill most.

### Which plan?

Look at what happens when the cache restarts empty. All 556 pages a second now need the full 20 ms. That keeps $556 \times 0.020 = 11.1$ cores fully busy. Nine cores cannot do it, and the line grows until the cache has filled up again. Twenty cores can.

So the 9-core plan is only safe with a good fallback, and the 20-core plan costs about \$400 a month more. Compare that with a week of an engineer's time. At this size, the cheap answer is to buy the extra cores. At a hundred times the size it may not be. Write down both plans, choose one, and say at what size you would change your mind. You will test both in step 6.

## Step 3: Write the pass mark

These marks are in `MARK` in `evaluate.py`:

| Part | Mark |
|---|---|
| Expected clicks per page, against popular articles | at least 10% more on average, and more in every test world |
| The same, against the first stage alone | at least 10% more on average, and more in every test world |
| Pages with all 10 articles, under a rule that forbids 40% | 100% |
| Clicks lost to shuffled pages | at most 1% |
| Readers who get the popular page at the peak | at most 1% |
| The same with one core lost | at most 1% |
| The same while the cache restarts | at most 10% |

They are choices. If the owner would accept other numbers, change them **now**, and write one sentence on why. After the test they are fixed.

Why two baselines? Popular articles is what the app does today. The first stage alone is the simpler system. If the second stage does not beat it clearly, we should not build it.

## Step 4: Read the design in the code

**The old log.** `old_system_log` plays the system of today. It guesses the quality of each article once, prefers articles with a good guess, and puts the best guess on top. The readers look at place $k$ with chance $1/k$. A share of 5% of pages is in random order.

**Learning.** The recommender sees only the log and the list of followed authors. It measures the looking chances on the shuffled pages, never divides by less than 0.1, and turns each click into a corrected one:

```python
self.look = np.maximum(estimate_look(log.clicked, log.shuffled), FLOOR) if correct else np.ones(SLOTS)
target = log.clicked / self.look
```

The older half of each reader's pages builds the vectors. The newer half trains the second stage, and only for two thirds of the readers. The last third is kept for scoring.

**Two sources.** Some candidates come from the vectors, the others from followed authors. Each one carries the name of its source.

**The rule.** `page` applies it before the cut. With `late_rule=True` it does it the wrong way, so that you can see the damage.

**The fallback.** `popular` needs no vectors and no second stage. In production, keep this list in the memory of every machine and refresh it every hour. If it had to come from the same store as the vectors, it would fail together with them.

**The line.** `serve` knows how long a new reader would wait. Above 50 ms it does not put the reader in the line, and shows the popular page. So no reader ever waits longer than 50 ms, by design. The number to watch is not the wait. It is **how many readers get the lesser page**.

## Step 5: Tune, then test once

```bash
python code/project_recommender/evaluate.py dev
```

This makes three worlds and tries 50, 100, 200 and 500 candidates, with 0%, 25% and 50% from followed authors. It saves the cheapest setting that is within 1% of the best. Before you accept it, look at the whole table:

- **More candidates stop helping.** Then the smaller number is right. Your sums in step 2 change with it, so redo them.
- **The best is at the edge of the table,** for example at 500. Then you do not know where the end is. Add larger numbers.
- **One source is best alone.** Drop the other one. It would be a part that can break and brings nothing.

You may run `dev` as often as you like. When you are done:

```bash
python code/project_recommender/evaluate.py test
```

This makes ten new worlds with new readers and new articles, and scores readers whose clicks did not train the second stage. If the result file exists, it refuses to run again.

Each world is one test, so the range runs from the worst world to the best. Do not count readers as separate tests, because all readers in a world share the same articles and the same trained model.

### How to read the result

- **Two stages do not beat the first stage by 10%.** The second stage costs half of the work on each page. Report that it is not worth it.
- **The gain is large on average, but below zero in one world.** That is a fail by our mark. Look at that world before you trust the average. The owner has one app, not ten.
- **Raw clicks do as well as corrected clicks, or better.** This can happen. With few shuffled pages the looking chances are rough, and dividing adds noise. Try more shuffled pages or a higher floor, on `dev` worlds. If raw still wins, use raw and say so. But then remember what lesson 11.11 showed: a system that learns from its own order can lock itself in, and one round of training cannot show that.
- **Shuffled pages lose more than 1% of clicks.** Shuffle fewer pages, or swap only two places.

## Step 6: Three bad days

### A rule removes 40% of the articles

A contract ends, and 40% of articles may not be shown any more. `test` scores the page twice: with the rule applied to the finished page, and with the rule applied before the cut.

By hand first. If the rule hits each article independently, a finished page keeps all 10 with chance $0.6^{10}$, about 0.6%. On average 6 articles are left.

With the early rule, all pages must be full. Compare the expected clicks with those before the rule. This gap is the true price of the contract, and the owner should know it.

### The cache restarts, and ten times the load

```bash
python code/project_recommender/evaluate.py load
```

This plays three minutes of the busiest time for both plans: a normal peak, one core lost, a cache that comes back empty after one minute, and ten times the load. Every line shows the share of readers who got the popular page, and the slowest 1% wait if there were no fallback.

Work out the ten-times case before you look. (If `dev` saved another number of candidates than 500, the script sizes both plans for that number. Then use your own cores and times in this sum.) There are 5,556 pages a second. Twenty cores with a working cache can make $20 / 0.0086 = 2{,}326$ of them. So about 42% of readers get a personal page and 58% get the popular one. If the simulation says something very different, find out why.

Without a fallback the line grows by more than 3,000 readers every second.

How to read the outcomes:

- **The 9-core plan passes the restart.** Then the fallback did its job, and you can defend the cheaper plan.
- **It fails the restart, and passes the rest.** Buy cores, or fill the cache before the machine takes readers. Say which, and what it costs.
- **Both plans pass everything.** Do not stop there. Find the load at which each one breaks. A design document should state that number.

The simulation is kinder than real life. Every new page takes the same work, readers do not press "reload", and the fallback never fails. Name one of these in your report.

### Join quality and load

The popular page is worth fewer clicks than a personal one. Put your two results together. If 58% of readers get the popular page, the average page is worth

$$
0.42 \times \text{two stages} + 0.58 \times \text{popular}
$$

Now you can tell the owner what an overload costs, in clicks.

## Step 7: Write the design document

Two pages, for the owner and for the engineers who will build it. Use the eight parts from [lesson 11.1](../beginner/01-from-request-to-design.md):

1. **The request,** in the owner's words.
2. **Questions and assumed answers.** Mark the ones that nobody has confirmed.
3. **Load.** Average, busiest time, and what could make it grow.
4. **Sums.** Requests, storage, memory, machines, money. Show the working.
5. **Two options in one table.** For example 9 cores against 20, or pages made at night against pages made on request. Give each its best case.
6. **The choice,** and the reason in two sentences.
7. **The failure plan.** What fails, what readers see, who acts.
8. **What would change the decision.** Name a number that you will watch.

For part 7, start from this table and fill in the last column yourself:

| What fails | What readers see | Who acts, and how do they notice? |
|---|---|---|
| second stage is down | pages sorted by the first stage | |
| vectors and index do not match | odd pages, no error | |
| followed authors are missing | pages look normal, one source counts zero | |
| cache is empty | some popular pages | |
| yesterday's log is missing | nothing today, older taste tomorrow | |

The second row is the dangerous one, because nothing crashes.

Then put your three largest guesses in a list, as in lesson [11.9](09-owning-a-design.md): the value, a low and a high one, how you will measure it, by when, and what changes if it is wrong. The share of visits that the cache covers belongs in it.

## The report

Copy this form and fill it in from your runs.

| | |
|---|---|
| Settings chosen on `dev`, and how many you tried | fill in |
| Date of the one test run | fill in |
| Marks changed before the test, and why | fill in |

| Part | Mark | Result | Worst world or seed | Verdict |
|---|---|---|---|---|
| Against popular articles | 10% more | | | |
| Against the first stage alone | 10% more | | | |
| Full pages under the rule | 100% | | | |
| Clicks lost to shuffling | at most 1% | | | |
| Popular page at the peak | at most 1% | | | |
| Popular page, one core lost | at most 1% | | | |
| Popular page, cache restart | at most 10% | | | |

In words:

- Build it, or not? One sentence.
- What the 40% rule costs in expected clicks.
- The load at which your plan breaks.
- Two things that this simulation cannot tell you.
- The first live test you would run, and what would make you stop it.

If a mark fails, report the failure. You may go back to `dev` and improve, but the ten test worlds are used. Take new seeds for the next test, and say that it is the second one.

## Marking guide

| Points | For |
|---|---|
| 20 | Sums are shown, with units, and match the script |
| 15 | Assumptions are marked, and the three that matter most are in a list, each with a way to measure it and a date |
| 20 | Two real options, each with its best case, and a clear choice |
| 15 | The pass mark was fixed first, and the test ran once |
| 20 | The failure plan says what readers see and who acts |
| 10 | The limits of the simulation are stated honestly |

A project that fails its pass mark and says so can still earn all 100 points.

## Go further

1. **New articles.** Give 200 articles no history at all. How many reach a page? Add a source for them, set its share, and measure what it costs today.
2. **Several rounds.** Let the new system write the next log, train on it, and repeat five times. Do it with raw clicks and with corrected clicks. Predict first which one keeps showing the same articles.
3. **An index in place of exact search.** Lesson 7.12 reports 0.21 ms for HNSW at 200,000 vectors. Redo the sums of step 2.

<details>
<summary>The sum in idea 3</summary>

One page now needs about 0.2 + 10 = 10.2 ms, so one core makes 98 pages a second. Without counting on the cache, 556 / (98 × 0.6) = 9.5, so 10 cores and a spare make 11 in place of 20. That saves 9 cores, or about \$330 a month at the example price. In return you have an index to build, refresh and watch, and it may miss some good articles. At this size, that is a poor trade.
</details>

## Summary

- Ask what may happen under overload before you choose a model. The answer shapes the design.
- Size the system for the day the cache is empty, or prove that the fallback carries you.
- Measure a design with a limit on the wait by the share of readers who get the lesser page.
- Fix the marks, tune on some worlds, test once on new ones, and treat each world as one test.
- Put quality and load together, so that an outage has a price.

**Next: [11.16 Design Case: a Chat Service](16-design-chat-service.md).** The same method, for a system where one request takes ten seconds.
