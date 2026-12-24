# 10.26 Alarms People Still Read

Every Monday at 00:40 a message arrives: "Drift found in 2 of 7 features." In the first week, three people look into it and find nothing. In the fifth week, one person opens it. In the ninth week the export from the shop fails, the message has the same colour as always, and the account team calls 100 customers from a broken list.

The alarm worked. It had also taught everybody not to read it. This lesson is about alarms that are few enough, and clear enough, to be believed.

By the end you will be able to:

- work out how many of your alarms will be real before you switch them on
- separate things that must ring from things that belong on a dashboard
- find the last moment at which an alarm can still help
- set a limit from quiet weeks, and say how weak that limit is
- replay an alarm table on past weeks, with and without injected faults

**You need:** lessons [10.23](23-the-prediction-log.md) (what we write down), [10.24](24-drift.md) (PSI) and [10.25](25-late-labels.md) (late labels). **Time:** about 2 hours with the lab.

The code is in [`code/alarms_lab.py`](../code/alarms_lab.py). It has only been tried on an invented shop, so this lesson reports no results.

## 1. Why the message was red so often

We have seven features. Suppose we test each one every week, and each test rings by chance in 5% of quiet weeks. Seven tests are seven chances to be unlucky. If the features were independent, the share of quiet weeks with at least one ring would be

$$
1 - 0.95^7 = 1 - 0.698 = 30\%
$$

Almost every third quiet week is red.

Our features are not independent. `orders_30d`, `orders_90d` and `spend_90d` rise and fall together. What does that change? Two limits hold in any case:

- If all seven always moved as one, they would ring together, and only 5% of quiet weeks would be red.
- Whatever the connection between them, the share can never be above the sum, $7 \times 5\% = 35\%$.

So the truth is somewhere between 5% and 35%. If you want at most 5% in total and know nothing about the connections, give each test $5\% / 7 = 0.71\%$. This is the **Bonferroni** rule. Its price: a stricter test misses more real faults.

## 2. How many alarms are real?

Now think about the person who gets the message. They do not ask "how often does this ring by chance?" They ask "it rang, so is something wrong?" Those are different questions.

Take one year with 52 Mondays. In 2 of them there is a real fault. The alarm finds 90% of faults and rings in 5% of quiet weeks. (All three are example values.)

- Real rings: $2 \times 0.90 = 1.8$
- False rings: $50 \times 0.05 = 2.5$

$$
\text{share of rings that are real} = \frac{1.8}{1.8 + 2.5} = 42\%
$$

When this alarm rings, it is wrong more often than right. Nothing is broken in the test. Faults are simply rare, so even a small false rate has many quiet weeks to work on.

Change only the false rate:

| Rings in quiet weeks | False rings a year | Real rings a year | Share that is real |
|---|---|---|---|
| 30% (seven tests at 5%) | 15 | 1.8 | 11% |
| 5% | 2.5 | 1.8 | 42% |
| 1% | 0.5 | 1.8 | 78% |

### Is a false ring expensive?

Say a check costs £40 of somebody's time, and a fault that nobody notices costs £500 that week (both examples). Looking is worth it if

$$
P(\text{real}) \times 500 > 40 \quad\Rightarrow\quad P(\text{real}) > 8\%
$$

On paper, even the 11% alarm in the first row pays. But this sum assumes that the twentieth message is read as carefully as the first. Google's book on running services [describes what happens instead](https://sre.google/sre-book/monitoring-distributed-systems/): people "second-guess, skim, or even ignore" alerts that come too often, and miss the real one behind the noise.

Put that into the sum. If people open only every third message, the first alarm really finds $0.90 / 3 = 30\%$ of faults. An alarm that finds only 60% but is always read is twice as good. **The reader is part of the detector.**

## 3. Ring for damage, draw the causes

So we must choose. For every possible alarm, ask one question:

> If this is true, must somebody do something today?

If the answer is no, it does not ring.

| What happened | Must somebody act today? | Where it goes |
|---|---|---|
| The list is not ready at 06:00 | Yes, the calls start at 09:00 | ring |
| The list has 40 names, or one name twice | Yes | ring |
| The newest order in the data is three days old | Yes, the list is built on old facts | ring |
| Prices are 100 times higher than last week | Yes, that cannot be true | ring |
| 60 of the 100 names are new this week | No, but it is strange | task for this week |
| `orders_30d` has a PSI of 0.12 | No | dashboard |
| The model is 20 weeks old | No | dashboard, see [10.27](27-when-to-retrain.md) |

The first four are **damage**: the thing we deliver is late, incomplete or wrong. The last ones are **possible causes**. A cause can be present without damage: in autumn many features move, and the model may be fine. Damage can also have a cause that nobody listed. If you ring for damage, you catch both.

When a damage alarm rings, the dashboard is the first place you look. A drifted feature is a bad alarm and a good clue.

Prices are a borderline case, because a price is an input. We ring because the size of the change is impossible, not merely unusual.

### Two alarms that are easy to forget

**The job that never started.** A check at the end of the scoring script cannot tell you that the script did not run. No run, no check, no message. Silence looks exactly like health. So something *outside* the job must know when it last finished, and ring when that is too long ago.

**The value that is missing.** Suppose the share of missing customers cannot be computed because the table is empty. The value is `nan`, "not a number". In Python every comparison with `nan` is false, so `if value > limit: ring()` stays silent. Write the test the other way round, and ask whether the value is *inside* the limits:

```python
def ringing(table, values, action="hold"):
    return [a for a in table if a.action == action and not (a.low <= values[a.signal] <= a.high)]
```

Now `nan` is not inside, so it rings.

## 4. The last moment that still helps

A fast alarm interrupts a person. A slow one waits in a queue. To choose, do not ask how bad the fault is. Ask how long you can wait before the alarm is useless.

**By hand.** The calls start on Monday at 09:00. Finding and repairing a fault takes about 2 hours, and a full run takes 40 minutes (examples). Count backwards:

$$
09{:}00 - 2{:}00 - 0{:}40 = 06{:}20
$$

An alarm after 06:20 describes the damage and does not prevent it. The job starts at 00:00 and normally ends at 00:40, so any time between 00:40 and 06:20 is early enough. Ring at 05:40, and the person on duty has slept.

That sum also shows how to make the alarm less urgent: **move the job.** If the list were built on Sunday evening, the same fault could wait for a normal morning. The price is features that are some hours older.

A service that answers with errors leaves no time at all, so it interrupts at once. A drop in quality is the other end. Nothing that needs 30 days to be known ([10.25](25-late-labels.md)) can deserve a call at night: make it a task. For slow drops, use the running total from [lesson 7.20](../../07-llm-applications/intermediate/20-keeping-it-healthy.md).

## 5. Where do the limits come from?

Some limits need no data. The list must have exactly 100 different names. For others, such as the number of order lines in a week, we need to know what is normal.

We have ten quiet weeks: the five validation and the five test Mondays. We use them only to set alarm limits, not to choose a model, so the test set keeps its value. The live weeks stay closed until the replay.

The first idea is to use the highest value seen so far. How good is that? Suppose the weeks are like random draws from the same world. Take the ten quiet weeks and one new quiet week: eleven values. Each of them is equally likely to be the highest. So the new week is above the old maximum with chance

$$
\frac{1}{10 + 1} = 9\%
$$

If the limit has a lower side too, the new week can also be the lowest, and the chance of being outside is $2/11 = 18\%$. For one signal. No statistics can get around this: **ten weeks cannot show you what happens once in a hundred weeks.** To reach 1% on one side in this way you need 99 quiet weeks, almost two years.

And our weeks are worse than random draws, for two reasons:

- **They overlap.** Two neighbouring snapshots look back 90 days and share 83 of them, which is 92%. Ten such weeks carry much less than ten weeks of news.
- **They are all from May to August.** The live weeks run from September to November. Autumn is not in the quiet weeks at all.

So we add room. The rule in the lab takes the quiet range and makes it wider by its own width on each side. If the customers in a snapshot were between 1,000 and 1,100 (example values), the width is 100 and the limits become 900 and 1,200.

This is a choice, not a law. It rests on a remark from section 3: the faults that must ring are usually not small. Prices in pence are 100 times too high. A lost day is a whole day. For faults that large, a wide limit loses little and prevents many false rings. For a small fault, a wide limit is blind.

## 6. The table is code

An alarm is more than a limit. When it rings, somebody must know that it is theirs and what to do first. We put all of it in one row:

```python
@dataclass(frozen=True)
class Alarm:
    signal: str
    action: str                 # "hold": do not send the list, call the owner now. "look": a task for this week.
    owner: str
    first_step: str
    low: float | None = None    # None: learn the limit from quiet weeks
    high: float | None = None
```

Here are three of the eight rows:

```python
TABLE = [
    Alarm("list_names", "hold", "ML team", "Open the log of the scoring step", low=LIST_SIZE, high=LIST_SIZE),
    Alarm("hours_since_order", "hold", "data team", "Did yesterday's export arrive?", low=0),
    Alarm("new_names", "look", "ML team", "Read ten new names and their features"),
]
```

Four decisions are hidden in this small class:

- **One owner.** If two teams get the same message, each may think that the other is on it. The owner may ask for help, but the first move is theirs.
- **One first step.** Not a manual, but a single action that a tired person can do in two minutes. If you cannot write it, the alarm is not ready.
- **`hold` changes the default.** When a hold alarm rings, the list is *not sent* until a person releases it. What to send instead is the subject of [10.28](28-incidents.md).
- **It is in Git.** Every changed limit has an author, a date and a reason.

The limits are filled in from the quiet weeks. A limit that is written in the table stays as it is:

```python
def set_limits(table, quiet):
    done = []
    for alarm in table:
        low, high = quiet[alarm.signal].min(), quiet[alarm.signal].max()
        done.append(replace(alarm, low=low - (high - low) if alarm.low is None else alarm.low,
                            high=high + (high - low) if alarm.high is None else alarm.high))
    return done
```

`hours_since_order` has `low=0` because very fresh data is not a fault. Think about each side of each limit in this way.

`new_names` is the share of today's list that was not on last week's. It says nothing about any feature. It watches the **decision**, the only thing that the account team sees.

## 7. The tool: Prometheus and Alertmanager

In lesson 10.23 the signals went to Prometheus. It can also hold the alarm rules. This is the rule for the job that never started:

```yaml
groups:
  - name: monday-list
    rules:
      - alert: MondayListLate
        expr: >
          time() - shop_list_last_success_timestamp_seconds > 622800
          or absent(shop_list_last_success_timestamp_seconds)
        for: 10m
        labels:
          severity: page
          owner: ml-team
        annotations:
          summary: "No new Monday list. Do not start the calls."
          first_step: "Open the scheduler: did the 00:00 run start?"
```

Read it slowly:

- The job writes the time of its last success as a metric. The rule subtracts it from now. 622,800 seconds are 7 days and 5 hours. If last week's run ended on Monday at 00:40, the limit is passed today at 05:40, before our last useful moment of 06:20.
- [`absent()`](https://prometheus.io/docs/prometheus/latest/querying/functions/#absent) gives a result when the metric does not exist. Without it, a metric that disappears produces no value, so there is nothing to compare and nothing rings. This is the `nan` problem again, in another language.
- [`for: 10m`](https://prometheus.io/docs/prometheus/latest/configuration/alerting_rules/) waits until the condition has been true for ten minutes.
- The labels carry the owner, and the annotations carry the first step.

A weekly job runs for less than an hour, and Prometheus normally collects from programs that are still running. So the job sends its result to a small helper, the Pushgateway. The documentation says that the outcome of such a batch job is [usually its only valid use](https://prometheus.io/docs/practices/pushing/). It also keeps the last value forever, which is what we want here: the old time of success stays visible.

The same project gives [advice for batch jobs](https://prometheus.io/docs/practices/alerting/#batch-jobs): leave time for at least two full runs before you page anybody, because one failed run should not need a person. If you cannot stand one failure, run the job more often. Our weekly list cannot wait for a second Monday. So let the scheduler try again at 01:30 and 03:00 ([10.12](12-when-a-run-fails-halfway.md)), and ring only when those runs have failed too.

[Alertmanager](https://prometheus.io/docs/alerting/latest/alertmanager/) receives the rings. It joins related ones into a single message (**grouping**), and it can keep an alarm quiet until a given time (**silencing**). Always silence with an end date and a reason. (These pages were read on 23 December 2026.)

![The weekly job pushes the time of its last success to a small store. Prometheus compares it with a limit for ten minutes, Alertmanager joins related alarms, and the owner gets one message with the first step.](../images/alarm-path.svg)

If the job never starts, nothing new arrives in the second box, and that silence is what the rule measures.

## 8. The experiment: replay the table

**What is compared.** Two ways to ring:

1. **The alarm table**, only its `hold` rows, with limits from the ten quiet weeks.
2. **Any red feature:** ring when at least one of the seven features has a PSI above 0.1 against the training rows. This is the common dashboard rule that 10.24 warned about.

**On which data.** First the ten live Mondays as they really were. Then the same weeks with an injected fault from `break_orders`: prices in pence, no customer number on foreign orders, or every Sunday missing. Each fault starts on one of three Mondays.

**How it stays honest.**

- The limits never see a live week.
- A ring counts for a fault only if the clean replay did *not* ring for the same signal in the same week. Otherwise an alarm that is always red would find every fault.
- The quiet weeks are not reported as a success. The limits were built around them, so silence there is guaranteed.

**The score** is not a number of days. The list goes out once a week, so what matters is **how many broken lists are sent before the first ring**. If a fault starts on Monday at 00:00, today's list is still clean, because a snapshot uses only orders from before that moment. Next Monday's list is the first broken one. A result of 0 means that the first broken list was stopped.

The lab also counts how many names changed compared with the clean list. This tells you whether there was anything to notice.

> Run it yourself: `python code/alarms_lab.py` (add `--toy` to try the code on invented orders first)

How to read it:

- **Start with the clean live weeks.** Every ring there is either real autumn or a false alarm. Look at which signal it is. If `lines_7d` rings week after week, the shop is probably busier than in summer. The honest repair is a limit that knows the season, not a wider one for everything.
- **The table is quiet and stops the faults at 0.** Then a few plain checks did the job, and the feature tests belong on the dashboard.
- **The red-feature rule stops more faults.** Compare how often it rang in the clean weeks. If it was red nearly every week, use the sum from section 2 before you prefer it.
- **A fault is never found, and few names changed.** The alarm missed it, and the damage to the list was small.
- **A fault is never found, and many names changed.** This is the result to fear. Read which signal moved, even if it stayed inside its limits, and ask whether a new signal is needed. For `no_customer`, a missing share per country may be sharper than the total. If you add it, test it on a fault that you did not design it for.
- **Do not turn "7 of 9 found" into a rate.** The nine cases are three faults with three starting days. They are not nine independent samples, and real faults will be of kinds that we did not inject.

## 9. Where it breaks

**The threshold creeps.** After each false ring somebody raises the limit a little. Before you change a limit, replay the injected faults and see what you lose.

**Old alarms stay.** Once a month, list every alarm that rang and write one word next to it: *acted* or *ignored*. An alarm that was ignored three times in a row must be repaired, moved to the dashboard, or deleted.

**The fault teaches the normal.** If you learn new limits every week from the last ten weeks, ten weeks of pence become normal. Learn limits only from weeks that somebody has declared quiet.

**All quiet, for months.** Is the system healthy, or is the alarm dead? Inject a fault on purpose, in a copy, and check that the message reaches a person. Lesson 10.28 makes this a habit.

## Exercises

**1. More features.** You test 20 features at 1% each. What share of quiet weeks is red if they are independent, and what is the highest it can be? (Answer: $1 - 0.99^{20} = 18.2\%$, and at most 20%.)

**2. Rarer faults.** A daily alarm finds 80% of faults and rings on 2% of quiet days. There are 3 faults in 365 days. What share of rings is real? (Answer: $2.4 / (2.4 + 362 \times 0.02) = 2.4 / 9.64 = 25\%$.)

**3. The last moment.** A price file must reach the shops at 07:00. A rerun takes 90 minutes and a repair about one hour. The job normally ends at 03:00. When must the alarm ring at the latest? (Answer: 04:30. There are 90 minutes between the normal end and that moment.)

**4. Quiet weeks.** You have 24 quiet weeks and use their highest value as a one-sided limit. How often does a new quiet week ring? With four independent signals, how often does at least one ring? (Answer: $1/25 = 4\%$, and $1 - 0.96^4 = 15\%$.)

**5. Daily checks.** The lab checks on Mondays only, although orders arrive every day. Write a check that runs each morning and compares yesterday with the same weekday of earlier weeks. Which fault does it find days sooner, and does that save a list? (Hint: if Monday's check stops the first broken list anyway, an earlier ring saves no list. It gives you days instead of hours for the repair.)

**6. Harder.** Autumn is not in the quiet weeks. Build limits for `lines_7d` and `customers` from the change against the same week one year earlier. What do you do when last year's week had a fault of its own?

## Check yourself

<details>
<summary>An alarm rings in only 2% of quiet weeks. Why can most of its rings still be false?</summary>

Quiet weeks are far more common than faults. A small share of many quiet weeks can be more rings than a large share of a few bad ones. You need the number of faults to know.
</details>

<details>
<summary>Why does a drifted feature go on the dashboard and not to the phone?</summary>

It is a possible cause, not damage. Nobody has to act today because of it. When something that does need action rings, the drifted feature is a clue.
</details>

<details>
<summary>The scoring job has checks at the end, and none has rung for a month. What could be wrong?</summary>

The job may not run at all, or a check may compare with nan and stay silent. Watch the time of the last success from outside the job, and test for "inside the limits".
</details>

<details>
<summary>Why is the highest of ten quiet weeks a weak limit?</summary>

A new quiet week is above it with a chance of 1 in 11, even if nothing changed. Overlapping weeks and a new season make it weaker still.
</details>

## Summary

- Many tests at 5% ring all the time. Faults are rare, so false rings easily outnumber real ones.
- The reader is part of the detector. An alarm that people skip finds nothing.
- Ring for damage: a late, incomplete or impossible result. Draw causes on a dashboard.
- Work out the last moment that still helps, and ring before it.
- Ten quiet weeks give weak limits. Leave room, and aim at faults that are too large to miss.
- Every alarm has one owner, one first step, and a default action that prevents harm.
- Replay the table on past weeks with injected faults before you trust it.

**Next: [10.27 When to Retrain](27-when-to-retrain.md).** Drift has been found, and somebody suggests starting a retrain automatically. We look at when that helps, and at the day when it teaches the model the fault.

## Further reading

- Beyer et al., *Site Reliability Engineering*, [chapter 6](https://sre.google/sre-book/monitoring-distributed-systems/). Symptoms and causes, and the questions to ask before you create a page.
- [Prometheus: alerting practices](https://prometheus.io/docs/practices/alerting/). One page, with a paragraph for each kind of system.
- [*The Site Reliability Workbook*, "Alerting on SLOs"](https://sre.google/workbook/alerting-on-slos/). For services with many requests.
