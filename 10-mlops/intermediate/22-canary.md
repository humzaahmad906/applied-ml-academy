# 10.22 A Canary with a Stop Rule

"We gave the new version to a few customers and looked at the dashboard for an hour. It seemed fine."

Let us check that sentence. Say 100 requests reached the new version in that hour (an example). Normally 1% of requests fail, and 3% would be bad. Two failures came in. Is that fine?

- With a **healthy** version, two or more failures in 100 requests happen 26% of the time.
- With a **bad** version, *fewer* than two happen 19% of the time.

So two failures do not prove that something is wrong, and no failures do not prove that all is well. An hour of looking could not answer the question. The team needed a rule, made before the first request, that says when to stop and when there is enough evidence to go on.

By the end you will be able to:

- choose who gets the new version, and keep that choice fixed
- work out how many requests you need
- explain why looking again and again gives false alarms
- build a test that may look after every request, and derive its limits

**You need:** lessons [10.20](20-batch-or-online.md) and [10.21](21-shadow.md), and logarithms. **Time:** about 2.5 hours with the lab.

The code is in [`code/canary_lab.py`](../code/canary_lab.py). We only checked that it works, so this lesson gives no results of the experiment. All numbers here are worked by hand.

## 1. A small part, for a limited time

A **canary** gives the new version to a small part of the users, watches it, and then either goes on or goes back.

It is one of three steps that are easy to mix up:

| Step | Who gets the new answers? | Question |
|---|---|---|
| Shadow (10.21) | Nobody | Does it run? Where does it differ? |
| Canary | A few | Does it do harm when it is used? |
| A/B test (lesson 4.28) | Often half | Is it *better*? |

A canary finds damage: errors, missing answers, slow answers. It is too small and too short to show that customers buy more. Lesson 4.28 (Designing an A/B test) is for that question.

### What can you take back?

Before you choose a size, ask what happens if the version is bad.

| Already happened | Can you undo it? |
|---|---|
| The new list was written, not sent | Yes. Replace the file |
| A page showed a wrong chance | Mostly. The next view is right |
| 100 customers were called | No |
| A discount was promised | No, and it costs money |

Rolling back a model takes one command (lesson [10.17](17-the-registry.md)). Rolling back a phone call is impossible. So for our Monday list, put the check **before** the point of no return: write the list, check it, then send it. And let a few calls come from the new version in the first week, not all 100.

## 2. Who is in the canary?

Suppose we send 5% of all requests to the new version, chosen at random each time. A customer whose page is opened five times then has a chance of

$$
1 - 0.95^5 = 23\%
$$

to get the new version at least once, and probably mixed with the old one. The account team sees 0.31, opens the page again, and sees 0.24. And far more than 5% of the customers have met the new version.

So choose **customers**, not requests, and keep the choice fixed. We could store a list of them. A hash does the same without a table:

```python
def in_canary(customer, share, salt):
    digest = hashlib.sha256(f"{salt}:{customer}".encode()).digest()
    return int.from_bytes(digest[:8], "big") / 2**64 < share
```

A hash turns any text into a fixed number that looks random. We scale it to lie between 0 and 1. With a share of 0.05, everybody below 0.05 is in. This gives us three things:

- **Always the same answer** for one customer, on every machine, without any communication.
- **Growing keeps everybody.** A customer with 0.03 is in at 5%, and still in at 25%. Nobody jumps back and forth.
- **A new salt gives a new group.** The **salt** is a text that we add, such as `"v4"`. Without it, the same customers would be the first to meet every bad version for years.

Why not take customers whose number ends in 7? Customer numbers are often given out in order or per country, so the last digits may mean something. And it would be the same group each time.

The full function has one more line, for a trap in pandas. A column with missing values may turn `12345` into `12345.0`. As text these are different, so the same customer would get two answers. The function turns such a number back first.

The share is not exact. Of 1,000 customers we expect 50, but the usual jump is $\sqrt{1000 \times 0.05 \times 0.95} = 6.9$. So 40 or 60 is normal.

## 3. What counts as a failure?

Write this down before the start, because afterwards every failure has an excuse. For the service of lesson 10.20:

| Counts as a failure | Why |
|---|---|
| An error (status 500 or higher) | The caller got nothing |
| `source` is `fallback` | The model did not answer. Without this line, a broken model looks perfect |
| An answer later than 200 ms | The caller had stopped waiting |

A status 404 for an unknown customer is not a failure of the model. Leave it out for both versions.

We also need two rates. **p_ok** is the normal rate. Take it from the old version, over several weeks. Here we use 1%. **p_bad** is a rate that you must catch. That is a decision, not a measurement: how much harm would make you go back? We use 3%.

## 4. How many requests?

Start with the usual way: collect a fixed number, then decide once. We accept two risks:

- $\alpha = 5\%$: we stop a version that is fine.
- $\beta = 20\%$: we let a version through that fails 3% of the time. The other 80% is the **power**.

Lesson 4.28 derives the number for two groups of equal size, old and new. With 1.645 for a one-sided 5% and 0.842 for 80% power:

$$
n = \frac{(1.645 + 0.842)^2 \,(0.01 \times 0.99 + 0.03 \times 0.97)}{(0.03 - 0.01)^2}
= \frac{6.185 \times 0.0390}{0.0004} \approx 603
$$

That is 603 requests in each group. At 100 canary requests per hour, it takes about 6 hours, not one.

If the normal rate is known well from weeks of data, we do not have to estimate it again. Then only the new version has luck in it, and one group is enough:

$$
n = \frac{\left(1.645\sqrt{0.0099} + 0.842\sqrt{0.0291}\right)^2}{0.0004} = \frac{0.0944}{0.0004} \approx 236
$$

Both formulas replace whole counts by a smooth curve, so they are only close. With so few failures, the exact number is higher. The lab finds it by counting.

**A second question: could we have missed it?** Say a fault hits one request in 100, always the same rare kind. The chance that $n$ requests all miss it is $0.99^n$. It drops below 5% at $n = 299$. After 100 requests it is still 37%.

## 5. The cost of looking

Six hours is long. So people look earlier: every hour, and if it looks bad, they stop.

Each look is another chance for a false alarm. If we look five times, each with a 5% risk, and if the looks were independent, then

$$
1 - 0.95^5 = 23\%
$$

of good versions would be stopped. Real looks share most of their data, so they are not independent and the true number is lower. But every extra look adds to the risk, and nobody has counted it.

"Never look early" is not the answer either. If the first 20 requests all fail, nobody should wait for number 603. We need a rule that is *made* for looking all the time.

## 6. The sequential test

Abraham Wald published one [in 1945](https://projecteuclid.org/euclid.aoms/1177731118). It is called the **sequential probability ratio test**, or SPRT. The idea is one question, asked after every request: **how much better does "bad" explain what we have seen than "ok"?**

One failure. A bad version produces it with chance 0.03, a good one with 0.01. So a failure is three times as likely under "bad". One success: 0.97 against 0.99, so slightly less likely under "bad".

For several requests we multiply these ratios. Products are awkward, so we take logarithms and add:

$$
\text{failure: } \ln\frac{0.03}{0.01} = +1.099 \qquad
\text{success: } \ln\frac{0.97}{0.99} = -0.0204
$$

The score starts at 0. Each failure pushes it up by a lot, each success pulls it down by a little. A failure weighs as much as $1.099 / 0.0204 = 54$ successes.

### Where are the limits?

We stop when "bad" explains the data $A$ times better than "ok". Which $A$ keeps our promises?

Look at all the histories that end in "stop". In each of them, the data was at least $A$ times as likely under "bad" as under "ok". Add them all up, and the same holds for the totals:

$$
P(\text{stop} \mid \text{bad}) \ge A \times P(\text{stop} \mid \text{ok})
$$

We want the left side to be $1 - \beta = 0.80$ and the last factor to be $\alpha = 0.05$. So $A = 0.80 / 0.05 = 16$, and we stop above $\ln 16 = 2.773$.

The same argument for "promote" gives the lower limit. A bad version ends there with chance $\beta$, a good one with $1 - \alpha$:

$$
\ln\frac{\beta}{1 - \alpha} = \ln\frac{0.20}{0.95} = -1.558
$$

Between the two limits, the answer is "go on".

![The score climbs with each failure and sinks slowly with each success](../images/sprt.svg)

In practice the score jumps a little over a limit and does not land on it. This is why both promises hold only approximately. The lab checks how well.

### By hand

**No failures at all.** After $n$ successes the score is $-0.0204n$. It passes $-1.558$ at $1.558 / 0.02041 = 76.3$, so at request **77**. Then the version is promoted.

**Three failures** give $3 \times 1.099 = 3.296$. That is above 2.773 as long as the successes pulled it down by less than 0.523. So we stop if there were at most $0.523 / 0.02041 = 25$ successes. Three failures in the first 28 requests are enough. One hour of waiting would have hurt many more customers.

**In general:**

| Failures so far | Stop, if successes are at most | Promote, if successes reach |
|---|---|---|
| 0 | never | 77 |
| 1 | never | 131 |
| 2 | never | 185 |
| 3 | 25 | 238 |
| 4 | 79 | 292 |
| 5 | 133 | 346 |

### Is 77 clean requests really enough?

It feels like too few, so check. A bad version passes 77 requests without a failure with chance $0.97^{77} = 9.6\%$. This is not a mistake in the test. It is part of the 20% that we allowed. If that is too much for you, choose a smaller $\beta$ and pay with more requests.

### How long does it take?

For a good version, the average step is

$$
0.01 \times 1.099 - 0.99 \times 0.02041 = -0.0092
$$

It ends at the lower limit 95% of the time and at the upper one 5% of the time, so on average at $0.95 \times (-1.558) + 0.05 \times 2.773 = -1.342$. The average length is about $1.342 / 0.0092 = 146$ requests. This is rough, because it ignores the jump over the limit. A fair comparison is the 236 from section 4, since both take the normal rate as known. It is not the 603.

The saving is an average. When the true rate lies in the middle, at 2%, the average step is $0.02 \times 1.099 - 0.98 \times 0.02041 = +0.002$. The score hardly moves in either direction, and the test can take very long. So set a maximum, for example 1,000 requests, and decide in advance what happens then. We suggest: keep the old version, and find out why the new one is not clearly fine.

## 7. The code

```python
def update(self, failed):
    if self.answer == "go on":
        self.score += self.if_failed if failed else self.if_fine
        if self.score >= self.stop_at:
            self.answer = "stop"
        elif self.score <= self.promote_at:
            self.answer = "promote"
    return self.answer
```

A decision is final.

In the service, it looks like this:

```python
test = Sprt(p_ok=0.01, p_bad=0.03)

def choose(customer):
    in_group = in_canary(customer, share=0.05, salt="v4")
    return "v4" if in_group and test.answer != "stop" else "v3"

def after_answer(version, source, seconds):
    if version == "v4":
        test.update(source == "fallback" or seconds > 0.2)
```

"Stop" takes effect with the next request. No person has to be awake. With several copies of the service, the test must live in one place that sees all requests, for example a small job that reads the log each minute.

### After "promote"

Promote means "this step is over", not "everybody gets it now". A usual plan is 5%, then 25%, then 100%, with a new test at each step. More users bring more load and rarer cases.

More steps mean more tests. With three steps, a good version is stopped by accident with a chance of $1 - 0.95^3 = 14\%$. A bad one gets through all three with $0.2^3 = 0.8\%$, if the steps are independent. For a release this is a good exchange: a false stop costs a day, a bad version costs customers.

At the end, move the alias:

```python
registry.point("champion", 4, who="kim", why="canary passed at 5, 25 and 100 percent")
```

## 8. The same thing with a tool

On Kubernetes, Argo Rollouts changes the share in steps and asks a metric at each step. Lesson 9.23 (Serving on Kubernetes) shows where the traffic is split. The part that decides looks like this:

```yaml
metrics:
  - name: success-rate
    interval: 1h
    count: 5
    successCondition: result[0] >= 0.99
    failureLimit: 2
```

It measures the success rate each hour, five times. `failureLimit` is easy to misread. The [documentation](https://argo-rollouts.readthedocs.io/en/stable/features/analysis/) (read 23 December 2026) calls it the maximum number of failed runs that are *allowed*. So 2 does not mean "stop at the second". It stops at the **third**. The default is 0: stop at the first.

Now use what you know about luck. With 100 requests per hour and a healthy 1% failure rate, one measurement misses the 0.99 limit when there are two or more failures. That is the 26% from the start of this lesson.

- With `failureLimit: 0`, a healthy version survives five hours with $0.736^5 = 22\%$. **78% of good releases would be stopped.**
- With `failureLimit: 2`, three or more of five must fail. That happens by luck in 12% of good releases.

The mistake was to put the limit at the normal rate. A healthy version is on the wrong side of its own average quite often. A tool runs your rule very reliably, also when the rule is bad. Do this sum for your own traffic, or let the tool ask a small program that contains the test of section 6.

## 9. The lab

It needs no shop data, only numpy and scipy. All requests are **simulated**: we choose the true failure rate, so we know the right answer.

> Run it yourself: `python code/canary_lab.py rules`

Three rules see the same requests: one look at the end, five looks at 5% each, and the sequential test. The first line prints the exact plan for one look. Compare it with the 236 of our curve. How to read the table:

- **True rate 1%, column "stop".** These are false alarms. One look must stay at or below 5%. Five looks should be higher than that rule. How far below 23% are they? The looks share data, and failures come in whole numbers, so each single look risks less than 5%. The sequential test should be near or under 5%.
- **True rate 3%, column "promote".** These are the bad versions that got through. We allowed about 20%.
- **Column "requests".** Is the sequential test really shorter? Compare it only with rules that keep the same promises.
- **True rate 2%.** We promised nothing here. Watch how the length changes.
- **True rate 6%.** How fast does each rule react to a serious fault?
- **If the sequential test does not save requests at your rates,** take one look. It is easier to explain.

The last line tells you how much luck is left in 2,000 rounds. Do not read more into a difference than that.

> Run it yourself: `python code/canary_lab.py clustered`

Now 1% of the *customers* fail every time, and the others never. Each customer sends five requests in a row. The average failure rate is still 1%. Before you run it, read the next section and predict what happens to the false alarms.

## 10. Where it breaks

**Failures come in groups.** The test assumes that each request is a new throw of the dice. But the customer without a country fails on every request. With five requests per customer, one such customer brings five failures at once, and that stops the test: the table allows up to 133 successes for five failures. In the first 77 requests we meet about 15 customers. The chance to meet at least one broken one is $1 - 0.99^{15} = 14\%$, not 5%. The repair: count **customers**, not requests. One customer is one trial, and it fails if any of their requests failed. Then measure `p_ok` in the same way.

**The normal rate moves.** On Monday morning everything is slower, for both versions. The test compares with a fixed 1%, so it blames the new version. Watch the old version in the same hours. If its rate is well above 1% too, pause the test: the fault is somewhere else. If the normal rate moves often, do not treat it as known. Compare two groups of the same size, and accept the larger number of requests. Google's [guide to canaries](https://sre.google/workbook/canarying-releases/) argues strongly for a group that runs at the same time.

**The canary group is not typical.** With 5% of customers, there may be no large customer in it at all. The hash is fair on average, not for rare kinds. Check who is in the group before you trust "promote".

**Slow harm.** A model that slowly fills the memory looks perfect for 77 requests. So set a minimum time as well, for example one full day. If the test says "promote" after an hour, keep the share where it is and start a new test for the rest of the day.

**Fine and wrong.** Every request is answered in time, and all answers are 0.5. No failure is counted. Add a check on the answers themselves, such as the typical gap to the old version (lesson 10.21).

## Exercises

**1. By hand.** The normal rate is 2% and 6% is bad, with the same $\alpha$ and $\beta$. What does a failure add, what does a success add, and after how many clean requests is the version promoted?

**2. By hand.** You want both risks at 5%. Where are the two limits? With 1% and 3%, how many clean requests promote now?

**3. Read a history.** With the rates of this lesson, the first failure came at request 10, the second at 40, the third at 60. Where is the score after request 60? Has the test decided?

**4. Find the mistake.** A team uses `in_canary(customer, 0.05, salt=today)`. What is wrong with this salt?

**5. Choose.** The canary of the Monday list has 10 calls from the new version. How likely is it that you see a fault that hits 1 customer in 20? What would you do instead of waiting for more calls?

<details>
<summary>Answers</summary>

1. Failure: $\ln 3 = 1.099$. Success: $\ln(0.94/0.98) = -0.0417$. Promoted at $1.558 / 0.0417 = 37.4$, so after 38.
2. $\ln(0.95/0.05) = 2.944$ and $\ln(0.05/0.95) = -2.944$. Clean requests: $2.944 / 0.02041 = 144.3$, so 145.
3. Three failures and 57 successes: $3.296 - 57 \times 0.02041 = 2.13$. Below 2.773, so "go on". It did not decide earlier either: two failures are not enough to stop, and it never had the 131 or 185 successes needed to promote.
4. The group changes each day. Customers switch between versions, and after a few weeks most have met the new one. Use the name of the release.
5. $1 - 0.95^{10} = 40\%$. Check the whole new list before sending: compare it with the old list, look for missing values, and read the names that entered. That costs no calls.
</details>

## Check yourself

<details>
<summary>Why is a fallback counted as a failure, although the user got an answer?</summary>

The model did not produce it. If fallbacks count as success, a model that crashes on every request passes the canary without one failure.
</details>

<details>
<summary>May you look at the sequential test after each request?</summary>

Yes. Its limits were worked out for exactly that. What you may not do is change the limits, the rates or the meaning of "failure" while it runs.
</details>

<details>
<summary>The canary was promoted. Is the new model better?</summary>

You only know that it does not fail much more often than normal. Whether it is better needs closed labels or an A/B test.
</details>

## Summary

- An hour of looking at 100 requests cannot tell 1% from 3%. Decide before the start what a failure is, which rate is bad, and when to stop.
- Choose customers with a hash and a new salt per release. The group stays fixed and can grow.
- Checking a normal test several times gives more false alarms than promised. The sequential test is made for it: add 1.099 for a failure, take away 0.0204 for a success, stop at 2.773, promote at $-1.558$.
- It assumes a known normal rate and independent failures. Count customers when failures come in groups.
- A canary finds harm. It does not show that the model is better.

**Next: [10.23 What to Write Down](23-the-prediction-log.md).** The new model is live for everybody. Three weeks later, somebody asks why it chose a certain customer.

## Further reading

- Wald, [*Sequential Tests of Statistical Hypotheses*](https://projecteuclid.org/euclid.aoms/1177731118) (1945). The original paper. The first pages explain the idea in words.
- Google, [*Canarying Releases*](https://sre.google/workbook/canarying-releases/), in the Site Reliability Workbook. How to choose the group, the time and the metrics.
- Argo Rollouts, [*Analysis*](https://argo-rollouts.readthedocs.io/en/stable/features/analysis/). All the options of the example in section 8.
