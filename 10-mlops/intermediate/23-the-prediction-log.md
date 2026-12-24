# 10.23 What to Write Down

A customer writes to the shop: "You called me three weeks ago and asked why I had stopped buying. I had ordered that same week. Why did you call me?"

The account team asks us. We open the notebook, build this customer's features, run the model, and get a healthy 70%. (All numbers in this story are examples.) With a chance like that they should never have been on the list. So was it a bug? An older model? An order that arrived late? We cannot say. The model did its job that Monday, and then we threw the evidence away.

By the end you will be able to:

- write a prediction log that explains any single prediction months later
- keep the prediction apart from what was done with it
- choose the few signals that tell you a weekly job or a service is alive
- combine response times from several servers without a wrong answer

**You need:** lessons [10.12](12-when-a-run-fails-halfway.md), [10.14](14-training-serving-skew.md) and [10.20](20-batch-or-online.md). **Time:** about 2 hours.

The code is in [`code/prediction_log_lab.py`](../code/prediction_log_lab.py). It was tried on small made-up tables and on the invented shop in `shop_lab.py`. It has not been run on the real workbook, so no results from it appear here.

This opens Part 4. The model is live, and the ten live Mondays from lesson 10.1 begin.

## 1. Why you cannot recompute it later

"We have the data and we have the model, so we can always run it again." Four things break it:

1. **The data moved.** An order from Sunday may reach our table on Tuesday. Today's table has it, Monday's did not. This is known time against event time, from lesson [10.13](13-point-in-time-join.md).
2. **The feature code moved.** Someone repaired how returns are counted.
3. **The model moved.** The registry can tell you where the alias `champion` pointed that day ([10.17](17-the-registry.md)), but not that the job forgot to reload.
4. **Something went wrong that day.** This is the case you care about most. A recomputed answer shows what *should* have happened. The log shows what *did*.

The fourth point gives the main rule of this lesson: **log the features as the model received them, not a pointer to where they came from.** If the log says `days_since_order = 41` and the order table says 4, you have found the fault in one look. 

## 2. One line per prediction

Here is a line from our log, with example values:

```json
{"prediction_id": "5b0c71e29a44d1f0", "customer": 7, "as_of": "2011-09-26T00:00:00",
 "version": 4, "features": {"days_since_order": 41, "orders_30d": 0, "spend_90d": 212.5}, "p": 0.18}
```

(The real line holds all seven features.) Each field answers a question:

| Field | The question it answers |
|---|---|
| `prediction_id` | Which prediction are we talking about? Joins the log to everything that happens later |
| `customer`, `as_of` | Who, and what moment was the model looking from? |
| `version` | Which model? From the registry's number, never "latest" |
| `features` | What did the model see? |
| `p` | What did it say? |

Two details of `version` matter. First, write the number that the process really loaded, not what the alias says when you write the line. Second, the service of lesson 10.20 gives a fallback answer when the model is not available. That answer goes in the log too, with a version such as `"baseline"`. Otherwise you will later judge the model on answers it never gave.

### An id made from the content

What should the id be? A random number works until a job runs twice. Then the same prediction is in the log under two names, and every count is wrong.

Lesson [10.5](../beginner/05-data-versions.md) named a file by the hash of its content. We do the same with a line:

```python
record = {"customer": int(row["customer"]), "as_of": pd.Timestamp(row["as_of"]).isoformat(),
          "version": plain(version), "features": {c: plain(row[c]) for c in names}, "p": float(chance)}
content = json.dumps(record, sort_keys=True, allow_nan=False)
prediction_id = hashlib.sha256(content.encode()).hexdigest()[:16]
```

Now look at the two kinds of rerun:

- **The job runs again on the same data.** Every line gets the same id as before. `read_log` keeps one of each, so the repeat does no harm.
- **The job runs again after a repair.** The features differ, so the ids differ, and *both* lines stay. This is what we want. The first line is the one that caused the phone call. An id built only from customer and date would have let the repair erase the evidence.

The second case has a price. After a repair the log holds two lines for one customer and one Monday. Which of them was *used*? That needs a second log.

## 3. The prediction is not the decision

The model says 0.18. It does not say "call". The list says "call", because 0.18 was among the 100 lowest that Monday and somebody sent the list. If you store only the prediction, you cannot tell who was called. If you store only the call, you cannot tell why. So keep a second file, one line per customer on the list that was **really sent**:

```json
{"prediction_id": "5b0c71e29a44d1f0", "rank": 87, "action": "call"}
```

![One Monday: features, prediction and decision are logged at different moments and joined by one id](../images/two-logs.svg)

The id ties the two together. It also joins the third part, which arrives 30 days later: did the customer buy? Lesson [10.25](25-late-labels.md) does that join. In lesson [10.27](27-when-to-retrain.md) you will need the decision log again, because a customer who was called may return *because* of the call.

## 4. "Why did the model choose me?"

First read the line. The features may already be wrong. If they are right, which of them pulled the chance down? A simple method: change one feature at a time to a typical value, keep the rest, and run the same model version again.

```python
def what_moved_it(predict, row, typical):
    p = float(predict(row)[0])
    changes = {}
    for name, value in typical.items():
        swapped = row.astype({name: float})
        swapped[name] = value
        changes[name] = float(predict(swapped)[0]) - p
    return pd.Series(changes).sort_values(key=abs, ascending=False)
```

**This method can also say nonsense.** Take a tiny made-up model with one rule: the chance is 0.2 if the last order is more than 30 days old *or* the customer has a single order in 90 days, and otherwise 0.6. Our customer has both problems: 45 days, one order.

- Set the days to a typical 10. The single order still triggers the rule. Change: 0.
- Set the orders to a typical 3. The 45 days still trigger it. Change: 0.

The table says that nothing mattered, and in truth both did. One change at a time cannot see two reasons that cover for each other. Changing both gives +0.4.

So use it as a pointer for a colleague who investigates, and do not send it to a customer as "the reason". What the model used is also not what *caused* the customer to stop buying: see lesson 4.27 (Predicting is not changing).

## 5. What the log costs, and what must stay out

**Size, by hand.** Suppose a line is 400 bytes and the shop has 4,000 active customers (example values). One list a week for a year is $4{,}000 \times 52 \times 400 = 83$ MB. A service at 8 requests a second writes $8 \times 86{,}400 \times 400 = 276$ MB a day, about 101 GB a year. Nobody will search that as one text file. Write one file per day, and turn old days into Parquet (lesson 3.28, Inside a column file).

Do not keep only every tenth line: nine times out of ten, the line behind a complaint is gone. If you must save space, keep every line that led to an action and a random sample of the rest.

**What must stay out.** Lesson [7.20](../../07-llm-applications/intermediate/20-keeping-it-healthy.md) has the full list of what never to log. One thing is new here. A customer number is not a name, but it leads to one person as soon as you join it to the order table, so treat this log as personal data:

- Log the features, not the whole customer record. No name, no phone number.
- Give it the same access rules as the order table, and an end date for each line.
- Know how you would delete one customer on request, before the first request comes.

## 6. Did it run? Signals from a weekly job

The prediction log explains single cases. On Monday morning you also need a few numbers about the whole run:

| Signal | What it catches |
|---|---|
| Time since the last **success** | The job did not start, died, or hangs |
| Number of rows, and customers that appear twice | Half a list, a double list |
| Age of the newest order line it used | Yesterday's data never arrived, and the job ran happily on old data |
| Minutes it took | Data grew, a step got slow. Often an early sign |

The first one has a trap. **A job that did not run cannot report that it did not run.** So the job writes down the time of each success, and something *else* checks how old that time is.

How old may it be? The job runs every Monday at 00:00 and usually takes 9 minutes (example values). A limit of exactly 7 days rings whenever this run takes a minute longer than the last one. A limit of 8 days rings on Tuesday, too late. Allow for the longest run you accept, say one hour: 7 days and 1 hour. If the job succeeded at 00:09 last Monday, the alarm rings at 01:09 this Monday, before anybody needs the list.

The third signal deserves its place too. Suppose the Sunday export failed. The job starts on time, finds its customers, and finishes in 9 minutes. All green. Only the newest line gives it away: it is not from Sunday. For everyone who bought on Sunday, `days_since_order` is wrong, and some of them will get a call. This is the `"late_day"` fault of `shop_lab.py`. Before you set a limit, look at your quiet weeks: is the shop open on every day?

## 7. Signals from a service

If the model also answers live requests, watch three things for each version: **how many** requests, **how many failed**, and **how long** they took. Zero errors is no comfort if traffic dropped to zero too.

Count fallback answers separately from errors. The caller got an answer, so nothing failed, and still the model was not used. If fallbacks climb to 60%, the service looks perfect and the model is mostly switched off.

Time is the difficult one.

### Averages hide the slow ones

Take 1,000 requests: 900 take 100 ms, 100 take 1,000 ms. The average is $0.9 \times 100 + 0.1 \times 1{,}000 = 190$ ms. Not one request took anything like 190 ms. So we use **percentiles**. The 95th percentile (p95) is the time that 95% of requests do not exceed. Sort the 1,000 times and take number 950. The first 900 are 100 ms, so number 950 is 1,000 ms. The p50 is 100 ms.

A percentile needs enough requests above it. With 50 requests, the p99 is number $\lceil 0.99 \times 50 \rceil = 50$, which is the slowest one.

### Never average percentiles

Now the 1,000 requests are spread over two servers. Server A handled the 900 quick ones, server B the 100 slow ones.

- p95 of server A: 100 ms.
- p95 of server B: 1,000 ms.
- The average of the two: **550 ms**.
- The p95 of all requests, worked out above: **1,000 ms**.

The dashboard shows 550 and is wrong by nearly half. Weighting by traffic does not save it: $0.9 \times 100 + 0.1 \times 1{,}000 = 190$, which is worse. A percentile is a position in a sorted list, and each server has thrown its list away. The same goes for time: the average of 24 hourly p95 values is not the p95 of the day.

### Counts can be added

The repair is to have each server keep something that *can* be added. Choose some limits in advance, and count how many requests fall between them. This is a **histogram**, and the ranges are **buckets**.

| Bucket | Server A | Server B | Sum |
|---|---|---|---|
| up to 0.1 s | 900 | 0 | 900 |
| 0.1 to 0.5 s | 0 | 0 | 0 |
| 0.5 to 1.0 s | 0 | 100 | 100 |

The sum is exactly the histogram of all requests.

To read the p95 from it, look for request number 950. The first bucket ends at 900, so it is in the last one, 50 places in, out of 100. We do not know where the values sit inside the bucket, so assume that they are spread evenly:

$$
0.5 + (1.0 - 0.5) \times \frac{950 - 900}{100} = 0.75 \text{ s}
$$

The truth was 1.0 s. So the histogram is also wrong, and you should know by how much. **The error is at most the width of the bucket.**

You also control it. If you promised an answer within 300 ms, put a bucket limit exactly at 0.3. The share of requests at or below 0.3 is then exact, with no guessing: it is a count divided by a count.

```python
def bucket_percentile(counts, bounds, q):
    rank, total = q * counts.sum(), np.cumsum(counts)
    i = int(np.searchsorted(total, rank, side="left"))
    if i == len(bounds):
        return float(bounds[-1])                   # all we know: it is above the last bound
    low, before = (bounds[i - 1], total[i - 1]) if i else (0.0, 0)
    return float(low + (bounds[i] - low) * (rank - before) / counts[i])
```

If the p95 is in the last bucket, the one with no upper end, the function returns the last limit. So a flat line at exactly 10 seconds on a dashboard often means "10 seconds *or more*, we cannot see".

## 8. At work: Prometheus

[Prometheus](https://prometheus.io/docs/introduction/overview/) is a free and common choice. Your service shows its counters on a web page, Prometheus reads that page every few seconds, and you ask questions in its query language. Lesson 9.25 (Seeing what runs) sets up the server. Here we only add the counters. The names below are from the [Python client's documentation](https://prometheus.github.io/client_python/). All pages in this section were read on 23 December 2026.

```python
from prometheus_client import Counter, Histogram

ANSWERS = Counter("prediction_answers", "Answers given", ["version", "source"])
SECONDS = Histogram("prediction_seconds", "Time to answer", ["version"],
                    buckets=[0.01, 0.025, 0.05, 0.1, 0.2, 0.3, 0.5, 1, 2.5])

def answer(customer):
    with SECONDS.labels(version="4").time():
        p, source = predict_or_fall_back(customer)     # "model" or "fallback"
    ANSWERS.labels(version="4", source=source).inc()
    return p
```

`predict_or_fall_back` stands for the code of lesson 10.20. The limits include 0.3 because this example promises 300 ms. The p95 over all servers is then:

```text
histogram_quantile(0.95, sum by (le) (rate(prediction_seconds_bucket[5m])))
```

`rate` turns the growing counters into counts per second over five minutes. `sum by (le)` adds the servers bucket by bucket (`le` means "less than or equal", the upper limit of a bucket). Only then comes the percentile. The [Prometheus guide to histograms](https://prometheus.io/docs/practices/histograms/) shows the other order, `avg` over percentiles, and marks it `BAD!`.

**Three things that go wrong:**

**Customer as a label.** Every combination of labels is stored as its own series. Our histogram has 9 limits, plus one bucket for everything above, plus a sum and a count: 12 series per version. (The Python client [adds one more](https://prometheus.github.io/client_python/instrumenting/), the time of creation, unless you switch it off.) With 3 versions that is 36. Add a label for 5,000 customers and it is $36 \times 5{,}000 = 180{,}000$. The [naming guide](https://prometheus.io/docs/practices/naming/) warns against exactly this. Single customers belong in the prediction log.

**Several worker processes.** Each process keeps its own counters, and the page shows whichever one happened to answer. The client has a [multiprocess mode](https://prometheus.github.io/client_python/multiprocess/) for this.

**The weekly job.** Prometheus cannot read a page from a job that has ended. The job can push its numbers to a small helper, the Pushgateway. The [official advice](https://prometheus.io/docs/practices/instrumentation/#batch-jobs) names the time of the last success as the key number for a batch job, as in section 6. But the Pushgateway [never forgets](https://prometheus.io/docs/practices/pushing/): it shows the last pushed value for ever. So never ask "is there a value?". Ask "how old is the time inside it?"

For one weekly list you may need none of this. A small script on another machine that reads the time of the last success at 01:09 and sends an e-mail is enough.

## 9. The experiments

**The log on ten live Mondays.** The script trains on the training weeks, then walks through the live Mondays. Each time it predicts, writes both logs and prints the batch signals. At the end it takes the customer with the lowest chance on 26 September, prints the line, and swaps one feature at a time. The finishing time is a fixed example.

> Run it yourself: `python code/prediction_log_lab.py log`

How to read it:

- **Run it twice and compare the number of rows.** The file grows, and the number of rows in the log should not. If it does, some step is not repeatable (lesson 10.3), and the changed ids tell you which rows to compare.
- **Look at the age of the newest order.** Its normal range is the start of your limit.
- **Read the customer's line first, then the swaps.** Would you have called this customer? If every swap changes almost nothing, remember the two reasons that cover for each other, and swap two features together.

**Percentiles from two servers.** This one is a simulation with invented times: a quick server with 9,000 requests, a slow one with 1,000. It compares the true percentile of all requests with the average of the two servers, with a histogram of 3 limits, and with one of 14.

> Run it yourself: `python code/prediction_log_lab.py times`

How to read it:

- **Compare each column with "all requests".** In which direction is the average of the two servers wrong?
- **Compare 3 limits with 14.** More limits should bring you closer *where the limits are close together*. The further out you go, the wider they are.

## 10. Where it breaks

**The log is written after the answer.** The service answers, then crashes before it writes. The missing lines are not a random sample: they come from the time of the trouble. Compare the number of answers with the number of lines every day.

**The log blocks the answer.** The disk is full, and customers get an error because of a *log*. For a call list, stop: no log, no list. For a live answer, usually answer and count the missing line.

**A half-written line.** The job dies in the middle of writing. The next run adds its first line directly behind the broken half, and now two are unreadable. `log_predictions` writes everything in one go, which makes this rare, not impossible. The write-then-rename method of lesson 10.12, with one file per Monday, is safer.

The log is evidence. It does not ring. Which signals should wake someone is the subject of lesson [10.26](26-alarms.md).

## Exercises

**1. The combined p95.** Server A has 500 requests of 50 ms. Server B has 480 of 80 ms and 20 of 2,000 ms. What is the p95 of each server, their average, and the true p95? (Answer: A is 50. For B, number 475 of 500 is 80. The average is 65. Of all 1,000, number 950 is 80, because 980 requests take 80 ms or less. The p95 misses the 20 slow ones. The p99, number 990, shows them: 2,000 ms.)

**2. From buckets.** A histogram has 600 requests up to 0.1 s, 300 from 0.1 to 0.25 s, and 100 from 0.25 to 0.5 s. Estimate the p90 and the p95. Within what range must the true p95 be? (Answer: number 900 is exactly the end of the second bucket, so the p90 estimate is 0.25 s. The p95 is $0.25 + 0.25 \times 50/100 = 0.375$ s. The true value lies between 0.25 and 0.5 s.)

**3. Two lines, one customer.** After a repair, the log holds two lines for customer 7 on 26 September. Which one do you use to answer the complaint, and which one to judge the model? (Answer: for the complaint, the one whose id is in the decision log. For judging, it depends: the used line shows how good the *system* was, fault included, and the repaired line how good the *model* is on correct data. Say which one you report.)

**4. Harder.** Change `log_predictions` so that it writes one file per Monday, under a temporary name, and renames it when complete. What do you lose if a rerun after a repair uses the same file name? (Answer: the evidence. Add a run number to the name and keep both files.)

## Check yourself

<details>
<summary>Why log the feature values when the order table still has all the data?</summary>

The table shows what is known today. Orders arrive late, code changes, and faults get repaired. Only the log shows what the model received at that moment.
</details>

<details>
<summary>The job has a perfect record: it never reported an error. What else must you know?</summary>

Whether it ran. A job that never starts reports nothing. Something outside the job must check the age of its last success.
</details>

<details>
<summary>Three servers report a p99 of 200, 210 and 900 ms. What is the overall p99?</summary>

You cannot know from these numbers. It lies somewhere from 200 to 900, depending on how the requests are spread. Add up their histograms and read the percentile from the sum.
</details>

## Summary

- Log what the model received and what it said, with the version that was really loaded. A recomputed answer is not evidence.
- An id made from the content makes exact reruns harmless and keeps both lines when a repair changes something.
- Keep the decision in a separate log, joined by the id. The label will join them later.
- A weekly job needs four numbers, and the age of its last success must be checked from outside.
- Add histogram buckets, never average percentiles. The error is at most one bucket wide, and you choose the widths.

**Next: [10.24 Did the Data Move?](24-drift.md)** We now have a week of logged features for every Monday. The next question is whether this Monday looks like the weeks the model learned from, and whether that matters.

## Further reading

- Prometheus, [Histograms and summaries](https://prometheus.io/docs/practices/histograms/). How the estimates are made, and how wrong they can be.
- Sculley et al., [*Hidden Technical Debt in Machine Learning Systems*](https://papers.nips.cc/paper_files/paper/2015/hash/86df7dcfd896fcaf2674f757a2463eba-Abstract.html) (2015). Why the code around a model is most of the work, including what to monitor.
