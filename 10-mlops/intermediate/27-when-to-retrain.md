# 10.27 When to Retrain

On Monday 19 September 2011 at 00:00 the shop's export starts to send prices in pence instead of pounds. (We injected this fault. The shop did not have it.) On 26 September the drift report turns red. A rule that somebody wrote months ago reads the report and starts a new training run. The new model passes its tests and takes over.

It repaired nothing. The new model learned from the same clean history as the old one, and it still receives prices in pence.

Five weeks later it gets worse. On 31 October the first broken rows have their labels, so the next automatic retrain learns from them. The model now treats pence as normal. On the day somebody repairs the export, that model is wrong.

By the end you will be able to:

- name the one kind of change that retraining repairs
- say how old a "fresh" model really is
- choose an interval from two costs, and see how much a wrong choice matters
- replay different plans on history before you pay for one
- notice when your model has started to change its own labels

**You need:** lessons [10.16](16-the-model-gate.md) (the gate), [10.24](24-drift.md) (drift) and [10.25](25-late-labels.md) (closed labels). **Time:** about 2 hours with the lab.

The code is in [`code/retrain_lab.py`](../code/retrain_lab.py). It has only been tried on an invented shop, so this lesson reports no results.

## 1. Three changes, one of them is a job for training

A model learned a rule from features to a chance. Three things can change around it.

**The input is broken.** Prices are in pence, a day is missing. The world is as before, only our picture of it is wrong. Training on a wrong picture does not correct the picture.

**The mix changed.** Take two kinds of customers. Recent buyers come back with a chance of 0.80, silent ones with 0.30 (example values). In summer each kind is half of the list:

$$
0.5 \times 0.80 + 0.5 \times 0.30 = 0.55
$$

In autumn, 30% are recent and 70% are silent:

$$
0.3 \times 0.80 + 0.7 \times 0.30 = 0.45
$$

The average dropped by 10 points, and a drift test rings. But a model that knows 0.80 and 0.30 is still right about every customer. A retrain would learn the same two numbers again. (It can help if the model was poor for silent customers, because there are now more of them to learn from.)

**The relation changed.** A competitor opens, and silent customers now return with 0.20 and not 0.30. At first the features look as before, so the drift report stays green. But the model is wrong for every silent customer. This is what retraining repairs.

| What changed | Drift report | Does retraining help? |
|---|---|---|
| Input broken | often red | no, repair the input |
| Mix of customers | red | little, if the model was good |
| Relation of features to label | can stay green | yes, once new labels are closed |

Look at the middle column. The drift report rings for the two cases where training helps least, and can be silent in the case where it helps most. That is why **"drift found, so retrain" is a bad rule.**

## 2. A fresh model is not fresh

Can the model at least follow the world quickly? Count the days.

Today is Monday 3 October 2011. A row may be used only when its 30 days are over, so its Monday must be 3 September or earlier. The last Monday before that is 29 August. The newest thing that we can learn is **35 days old**. This comes from the question we ask, and no tool changes it.

Then the new model must pass the gate, on rows that it did not see. The best test is the newest closed weeks. But those are also the rows we most want to learn from. Suppose we keep four Mondays for the test, 8 to 29 August. Training rows must be closed before 8 August, so their Monday is at most 9 July, and the last one is 4 July.

![One retrain on 3 October: training, a gap, the test weeks, and weeks without labels](../images/how-old-is-new.svg)

The newest row inside the "new" model is **91 days old**. You have two honest choices:

- **Ship the model that you tested.** Its knowledge ends on 4 July, and you know how it scores.
- **Test, then train once more on everything closed,** with the same settings. Now the knowledge ends on 29 August. But the model that you ship was never tested, only its recipe was. Check its behaviour (10.16) and let it run in the shadow first ([10.21](21-shadow.md)).

We take the first as the default. Choose the second only if the replay in section 7 shows that freshness is worth much here.

The split is a few lines. Note the second use of `closed_rows`, which makes the gap:

```python
def closed_rows(rows, now):
    return rows[rows["as_of"] + LABEL <= pd.Timestamp(now)]

def split_for_gate(rows, now, gate_weeks=4):
    closed = closed_rows(rows, now)
    test = last_weeks(closed, gate_weeks)
    return closed_rows(rows, test["as_of"].min()), test
```

## 3. How often? Two costs that pull in opposite directions

Retraining often costs work. Retraining rarely costs quality. Put both in pounds per week.

Suppose one retrain costs £240: machine time, and somebody who reads the gate report. Suppose also that each week of age makes the model £30 per week worse. (Both are example values.) With a retrain every $T$ weeks, the ages in one cycle are $0, 1, \dots, T-1$. The average age is $(T-1)/2$, so the average weekly cost is

$$
C(T) = \frac{240}{T} + 30 \times \frac{T-1}{2}
$$

Work it out:

| $T$, weeks | Retraining | Ageing | Total per week |
|---|---|---|---|
| 1 | 240 | 0 | £240 |
| 2 | 120 | 15 | £135 |
| 3 | 80 | 30 | £110 |
| **4** | 60 | 45 | **£105** |
| 5 | 48 | 60 | £108 |
| 8 | 30 | 105 | £135 |
| 13 | 18 | 180 | £198 |

Four weeks is best. To get it without a table, let $F$ be the cost of one retrain and $a$ the cost of one week of age. The slope of $F/T + aT/2$ is zero where $F/T^2 = a/2$:

$$
T_{\text{best}} = \sqrt{\frac{2F}{a}} = \sqrt{\frac{2 \times 240}{30}} = 4
$$

Two things are worth remembering.

**The bottom is flat.** 3, 4 and 5 weeks cost nearly the same. Even at half or double the best interval, the cost is only 29% higher. So you do not need exact costs. You need to know whether the answer is near one week, one month or one year.

**The square root is kind.** If your guess of $a$ is wrong by a factor of 4, the interval is wrong by a factor of 2.

### Where does the £30 come from?

This is the difficult part, and an honest range is better than a clever number. Compare an old and a fresh model on the same weeks. Count how many customers on the list would have been different, and how often each group bought again. Then ask the account team what one wasted call costs.

If the old and the fresh model make lists of the same quality, then $a$ is near zero, and the formula says "almost never". That is a valid result.

The formula also assumes that ageing is a straight line. A new product range or a new country is a jump. Section 5 comes back to this.

## 4. How much history?

You can train on all closed weeks, or only on a recent window.

- **All history** gives more rows, so less luck in the fit. But it keeps old habits that no longer hold.
- **A window** forgets. That is good after a real change, and bad for everything that happens rarely.

Seasons are the trap. Take a window of 26 weeks on 3 October 2011. The newest closed Monday is 29 August 2011, and 25 weeks before it is 7 March 2011. All 26 weeks lie between March and August. The model goes into the Christmas season and has never seen an autumn. With all history, last year's autumn is still in the data.

So a window shorter than one year forgets the season just before it returns. If you must forget old rows, keep at least a full year, or keep all rows and give old ones less weight. (Our data holds only one earlier autumn. One example of a season is little, and no choice of window repairs that.)

## 5. What should start a retrain?

| Start | Good | What goes wrong |
|---|---|---|
| **The calendar** | simple, and tested so often that it keeps working | works for nothing when nothing changed, and is slow after a jump |
| **A lower score** | reacts to real harm | late and noisy |
| **Drift** | early | rings for the wrong reasons (section 1) |
| **An event** that people know about, such as a new country | on time, for a reason | somebody must tell you |

How late is "a lower score"? Suppose the relation changes on Monday 5 September. That Monday's rows close on 5 October, so the first bad score is visible on Monday 10 October. One bad week can be luck. If you wait for three of them, the last one (19 September) closes on 19 October, and you act on Monday 24 October, **seven weeks after the change**. A monthly calendar would have run at least once by then.

A good default follows from the table:

1. Retrain by the calendar, with the interval from section 3.
2. Let a person start an extra run after a known event.
3. Let drift and falling scores call a *person*, who first asks which of the three changes it is.
4. **Never let any of them train on data that failed its checks.**

## 6. One retrain, with its guards

An automatic retrain is a deploy that nobody watches. So it needs a way to say no at each step, and "no" must leave the old model in place:

```python
def retrain(rows, now, old_model, broken_rules, gate_weeks=4):
    if broken_rules:
        return old_model, "not trained, the data is broken: " + "; ".join(broken_rules)
    train, test = split_for_gate(rows, now, gate_weeks)
    new_model = train_model(train)
    result = gate(old_model, new_model, test)
    return (new_model, "passed") if result["passed"] else (old_model, "refused: " + "; ".join(result["reasons"]))
```

`broken_rules` is the list from `check_orders` in lesson [10.6](../beginner/06-data-checks.md). It must cover **every week that is used for training**, not only the newest one. Otherwise the pence of September walk in at the end of October, as in our opening. (If you keep four weeks for the gate, they spoil the test first and the training some weeks later.) Mark a broken week when you find it, and keep it out until it is repaired ([10.28](28-incidents.md)).

### Same rows, or no comparison

The old model had a log loss of 0.50 in July. The new one has 0.53 in August. Is it worse?

You cannot know. August may be harder for everybody. Score the *old* model on the August rows too. Say it gets 0.56 there. Then the new model is better by 0.03 on the same rows. (Example values. Lower is better.)

There is a second condition. The old model must not have been *trained* on those rows, or it has seen the answers. If you retrain every week and test on four weeks, check this each time: the champion's last training row must be older than the first test Monday, with the 30-day gap.

And if the new model is only equal? The gate of 10.16 accepts it, because a model with newer knowledge is a small insurance. But each change of model also changes names on the list, and people must explain them. If equal results come month after month, retrain less often.

## 7. The experiment: replay seven plans

You do not have to guess. History can be replayed, as long as each decision uses only what was known on its day.

**What is compared.** Retraining every 1, 4 or 13 weeks, each with all history or with the last 26 weeks. The seventh plan is *never*: train once and leave it.

**On which data.** The training and validation weeks only. The replay starts on the first Monday with 26 closed weeks, 27 September 2010, so that all plans begin with the same model. It ends on 30 May 2011, after the four Mondays that the course leaves out between training and validation. The test weeks and the live weeks stay closed: choosing a plan is a choice like any other.

**How it stays honest.** On each Monday, a model sees only rows that were closed on that day. All plans are scored on the same rows.

**The score.** The log loss of the plan minus the log loss of *never*, so below zero means that retraining helped. The 95% range comes from drawing customers, not rows, because one customer appears in many weeks. The lab also prints the difference for each Monday. It does not include the gate and its 91 days: here we ask only what fresh knowledge is worth at best.

> Run it yourself: `python code/retrain_lab.py` (add `--toy` to try the code on invented orders first)

The lab fits the model about 90 times, so give it some minutes. How to read it:

- **All ranges include zero.** Within these months, ageing is too small to see. Take the longest interval, and spend the time on data checks.
- **Every week and every four weeks are about equal.** Take four weeks. Fewer changes, fewer lists to explain.
- **All history helps and the 26-week window does not.** Careful: with all history, a retrain brings *newer* rows and *more* rows. The window brings only newer ones. So this pattern says that more data helps, not that the old model went out of date.
- **The window is good in spring and bad in December,** or the other way round. Read the table by Monday. An average can hide a plan that fails in the weeks that matter most. The column "worst Monday" is there for this.
- **One plan wins by a little.** You compared six plans, so the best is partly lucky ([10.4](../beginner/04-tracking-experiments.md)). If the simpler plan is inside the range, take the simpler one.

One thing this replay cannot separate: *never* is oldest in May, and also May is in May. Age and season move together. To pull them apart you would need several starting dates, or several years. (Exercise 6 does the first.)

The live model learned from 57 weeks, and *never* from 26. A model with a year of data may age differently. Use the result as a direction, not as a promise.

## 8. When the model changes its own labels

So far the world did not react to us. In our data nobody was called, so that is true here. In a real shop, the team calls the 100 lowest customers *in order to* change what they do.

Say that customers on the list return with a chance of 0.20 if nobody calls, and 0.35 if somebody does (example values). Follow the weeks:

1. The model says 0.20 and is right. The team calls. 35 of 100 return.
2. The scoreboard says: "predicted 20%, saw 35%, the model is too pessimistic." In fact the calls worked.
3. The next retrain learns that such customers return with 0.35. They leave the list, and customers with 0.30 take their places.
4. Nobody calls the first group any more. They return with 0.20 again.

The model was right, was punished for it, and then moved the help away from the people for whom it worked. This is a **feedback loop**: the prediction changes the label that the next model learns. No drift test and no gate sees it, because the labels themselves have changed their meaning. They no longer say "comes back", but "comes back, given what we did".

### Keep a few customers uncalled

The repair is to leave some customers on the list without a call, **chosen at random**, and to write down who they are. Say 10 of the 100.

**What it costs.** Ten customers each lose 15 points of chance: $10 \times 0.15 = 1.5$ returning customers per week. If one is worth £100 (example), that is £150 per week.

**What it buys, first: clean labels.** For training, drop the called rows of the list and keep the ten uncalled ones. They stand for all 100, so each gets a weight of $100 / 10 = 10$. Without the weight, the model would see too few customers of the kind it cares about most. With only a few heavy rows it becomes less steady, which is the price of a small group.

**What it buys, second: the effect of the calls.** After 52 weeks you have 520 uncalled and 4,680 called customers. If they were independent, the uncertainty of the difference would be

$$
\sqrt{\frac{0.20 \times 0.80}{520} + \frac{0.35 \times 0.65}{4680}} = 0.0188
$$

so the 95% range is $0.15 \pm 0.037$, from 11 to 19 points. After only 4 weeks (40 and 360 customers) it is $\pm 0.133$, from 2 to 28 points. The same customer can be on the list many times, so the real ranges are wider.

That second number answers a larger question than "when to retrain": do the calls help at all? Lesson 4.27 (Predicting is not changing) explains why only a random group can tell, and lesson 4.35 (Who should get it?) goes on to choose the customers for whom a call changes the most.

## 9. Where it breaks

**The settings are old too.** Retraining usually means the same recipe on new rows. If the recipe was chosen on last year's data, choose it again from time to time, as a real experiment with its own test.

**The gate becomes a ritual.** If twenty retrains in a row pass, is the gate good or blind? Send it a broken model on purpose, one of the four from lesson 10.16.

**Small steps add up.** Each new model may be a little worse than the last, within the margin that the gate allows. After ten steps the sum is large. So compare with a fixed old model as well, for example the one from launch day.

## Exercises

**1. The interval.** A retrain costs £900 and each week of age costs £50. What is the best interval, and what does it cost per week? (Answer: $\sqrt{2 \times 900 / 50} = 6$ weeks. $900/6 + 50 \times 5/2 = 150 + 125 = £275$.)

**2. How fresh?** The label needs 60 days and not 30. Today is Monday 3 October 2011. What is the newest closed Monday, and how old is it? (Answer: 60 days back is 4 August, so Monday 1 August, 63 days old.)

**3. Mix or relation?** Recent customers return with 0.70 and silent ones with 0.20. Last month 60% were recent, and 50% returned in total. This month 40% are recent, and 32% returned. Did the relation change? (Answer: the mix alone gives $0.4 \times 0.70 + 0.6 \times 0.20 = 40\%$, not 32%. If the range around 32% excludes 40%, the relation changed too. The old total fits: $0.42 + 0.08 = 50\%$.)

**4. Weights.** You keep 5 of 100 listed customers uncalled. Which weight does each get, and what does the group cost per week with the values of section 8? (Answer: 20, and $5 \times 0.15 \times 100 = £75$.)

**5. Find the fault.** A team retrains every Monday and tests the new model on the last closed Monday. The old model, from last week, is tested on the same Monday. They leave no gap. Name two problems. (Answer: training rows from the Mondays just before share label days with the test Monday, so the new model has partly seen the answers. And one Monday is a small test, so luck decides.)

**6. Harder.** Change `replay` so that the *never* model can start on different Mondays. For each scored Monday you then have models of several ages. Plot the loss against age for the same Monday. Now you can estimate the ageing without the season.

## Check yourself

<details>
<summary>Why is an automatic retrain after a drift alarm a bad idea?</summary>

Drift rings for broken input and for a changed mix, where training helps little or does harm. A changed relation, where it helps, can leave the features unchanged.
</details>

<details>
<summary>The team retrained yesterday. How old is the newest thing the model knows?</summary>

At least 30 days plus the wait for the next Monday, because labels must close. If the newest closed weeks were kept for the gate, it is much older.
</details>

<details>
<summary>The new model has a worse score than the old one had last month. Do you refuse it?</summary>

Not for that reason. The weeks are different. Score both models on the same rows, which neither was trained on.
</details>

<details>
<summary>More customers return than the model predicted, and the team calls everyone on the list. What do you check?</summary>

Whether the calls caused the difference. Compare with customers from the list who were left uncalled at random. Without such a group you cannot tell.
</details>

## Summary

- Training repairs a changed relation. It does not repair broken input, and it does little for a changed mix.
- Closed labels make the newest knowledge 35 days old. Keeping four weeks for the gate makes it 91.
- The best interval balances the cost of a retrain and the cost of age. The bottom is flat, so a rough estimate is enough.
- A window shorter than a year forgets the season that is about to return.
- Use the calendar as the default, let alarms call a person, and never train on data that failed its checks.
- If people act on the predictions, the labels change. Keep a small random group without the action.

**Next: [10.28 The Bad Monday](28-incidents.md).** The prices are in pence, the list is out, and the phone rings. What do you do first?

## Further reading

- Sculley et al., [*Hidden Technical Debt in Machine Learning Systems*](https://papers.nips.cc/paper_files/paper/2015/hash/86df7dcfd896fcaf2674f757a2463eba-Abstract.html) (2015). Names hidden feedback loops as one of the special costs of ML systems.
- Perdomo et al., [*Performative Prediction*](https://arxiv.org/abs/2002.06673) (2020). The theory of predictions that change what they predict, and of when repeated retraining settles down.
