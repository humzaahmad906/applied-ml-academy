# 10.30 From a Request to a Model in Use

A mail with one sentence arrives: "We lose money on returns. Can AI tell us which orders will come back?"

Two people have signed it. One runs the returns desk, the other runs the web shop. You could train a model on the old orders today and show a score. Both would say: "Nice. That is not what I meant."

Other lessons began with a decision that somebody had written down. Here we go from the sentence to one page that people can approve or refuse. For our shop, the honest page will say: no model yet.

By the end you will be able to:

- turn a vague sentence into one or two decisions
- find out whether the label exists, and what to start storing today
- work out by hand what an answer is worth, and on which day you will know that it helps
- write a one-page design that says what is there on day one, and which sign would add the next part
- defend the page against the five usual attacks

**You need:** the Intermediate level or the same experience, above all lessons [10.20](../intermediate/20-batch-or-online.md) (list or service), [10.23](../intermediate/23-the-prediction-log.md) (what to write down) and [10.27](../intermediate/27-when-to-retrain.md) (when to retrain). Lesson [4.28](../../04-machine-learning/intermediate/28-designing-an-ab-test.md) (A/B tests) helps with section 5. **Time:** about 2.5 hours.

The code is in [`code/design_lab.py`](../code/design_lab.py). The orders of the shop are real. The two people, their wishes and all prices and rates in this lesson are invented examples.

## 1. One sentence, two products

Ask each of the two the same question: **what will you do differently on the day you get the answer?**

**The returns desk** says: "On Friday I plan how many people unpack parcels next week." They need one number a week. They do not care *which* orders come back.

**The web shop** says: "At the checkout I would ask: twelve mugs, is that right? Some people would correct the order, and it would never come back." They need an answer in about a tenth of a second, for an order that did not exist a moment ago.

One sentence, two products. Row, label, speed and the cost of a mistake are all different.

The question can also end a project. Suppose one person unpacks 40 parcels a week. A simple guess says 96 parcels next week. A good model says 92. The desk needs three people in both cases. **A better number that leads to the same action is worth nothing.**

Lesson [11.1](../../11-system-design/beginner/01-from-request-to-design.md) has the general method for this conversation, and lesson [3.35](../../03-data-engineering/advanced/35-from-request-to-data-design.md) uses it for data. Here we look at what is special about a model: the label, the worth, the waiting, and the way it changes its own data.

## 2. Is there a label?

A model for the web shop learns from old orders with a mark: came back, or did not. Do we have the mark?

The [page of our data set](https://archive.ics.uci.edu/dataset/502/online+retail+ii) says of the invoice number: "If this code starts with the letter 'c', it indicates a cancellation" (read 24 December 2026). It names no column that says *which* order was cancelled. So look at four lines (an invented example):

| Date | Customer | Product | Quantity |
|---|---|---|---|
| 2 May | 7 | mug | 12 |
| 9 May | 7 | mug | 6 |
| 12 May | 7 | mug | -6, cancelled |
| 12 May | unknown | mug | -12, cancelled |

The first cancellation fits the order of 9 May. It also fits half of the order of 2 May. The second one has no customer number, so it fits nobody, although it looks a lot like 2 May.

So the label is a guess. And "cancelled" is not the same as "sent back": an order can be cancelled before it leaves the building.

### Count before you promise

`match_returns` in the script counts, for each cancelled line, the earlier sales with the same customer, the same product and at least that quantity. For the two cancelled lines above it gives 2 and 0.

> Run it yourself: `python code/design_lab.py count`

It uses cancellations from March 2010 on, so that each has 90 days of earlier sales, and stops before the validation weeks. How to read it:

- **Exactly one sale fits, for most lines.** You have a usable label. Say on the page how many lines you had to leave out.
- **Many lines find several sales.** You need a rule, such as "the newest one". Check 50 of them by hand, because the rule becomes part of your label.
- **Many lines find none.** The orders behind them would be marked "did not come back", and a model would learn from false zeros.
- **Product codes at the end.** Can each be sent back? Postage cannot.

With `--toy` you only see that the code works. In the invented shop a cancellation follows its order after one day and copies its quantity, so it cannot answer the question.

The desk needs only the *number* of returns each week, and no match at all. This problem belongs to the web shop alone.

### Ask for the missing number today

Whatever the count says, ask the owner of the shop's system for one change: **store the old invoice number with each return.** Each week without this field is a week of labels that nobody can recover.

## 3. Eight questions

| Question | Returns desk | Web shop |
|---|---|---|
| When is the answer needed? | Friday, once a week | at the checkout, in about 0.1 seconds |
| Which inputs exist at that moment? | all orders up to Thursday night | this basket, and the customer's past |
| When does the label close? | at the end of the next week | after the time allowed for returns, say 30 days |
| What does the answer change, and does that change the label? | the staff plan; no | the customer may correct the order; **yes** |
| What if no answer comes? | use last week's number | show no question, and take the order |
| What must be written down from day one? | the number that was sent, and the number that came | basket, answer, **was the question shown**, what the customer did, old invoice number |
| Who may say stop? | the head of the desk | the head of the web shop |
| Which choice is hard to take back? | nearly none | not storing something; a promise made to customers |

**Inputs at that moment.** The old order table tempts you with columns that did not exist at the checkout, such as the delivery date (lesson [10.13](../intermediate/13-point-in-time-join.md)).

**Does the answer change the label?** The question works, so a risky order is corrected and does not come back. The log now says "risky order, no return". The next model learns that such orders are safe, and stops asking. This is the loop of lesson [10.27](../intermediate/27-when-to-retrain.md). The cure has to be there on day one: some risky orders get no question, chosen at random, and the log says which.

**Hard to take back.** You can change the model next week. A value that was not stored is gone. So is trust, if you told customers that a person decides and then a program did.

## 4. What is it worth?

Take one week of the web shop (example values).

- 1,000 orders, and 80 of them come back.
- The model marks 100 orders. Of these, 24 would really come back.
- The question stops a quarter of those: 6 returns less. A return costs £6 to handle: **£36 saved**.
- But 2 of the 100 people who see the question leave without buying. Each takes £15 of margin with them: **£30 lost**.

$$
24 \times 0.25 \times £6 - 100 \times 0.02 \times £15 = £36 - £30 = £6 \text{ a week}
$$

That is **£312 a year**, from a model that is three times better than chance (24% against 8%).

Now move one number at a time:

| Change | A week | A year |
|---|---|---|
| As above | £6 | £312 |
| 1 of 100 leaves, not 2 | £21 | £1,092 |
| A return costs £20, not £6 | £90 | £4,680 |

**What a return costs, and how many people leave:** these two numbers move the result more than a better model can. To reach £90 by the score alone, 80 of the 100 marked orders would have to be right, so the model would have to find every return. Both numbers are unknown today, and no model is needed to learn them.

### How good must it be to pay for its care?

A model needs somebody to look after it. Lesson [10.33](33-cost-and-switching-off.md) adds that up for the call list and gets £2,560 a year. Take the same amount here, about £49 a week. The model must bring in $6c - 30 \ge 49$ pounds a week, where $c$ is the cost of a return. So $c$ must be at least

$$
\frac{49.23 + 30}{6} = £13.20
$$

At £6 this model does not pay for itself. At £20 it does. So first ask the desk what a return costs, with postage, unpacking, and goods that cannot be sold again.

### Could the question work without a model?

Show it to *everybody*. Then 80 returns are in reach and not 24, but 1,000 people are disturbed and not 100:

$$
80 \times 0.25 \times £6 - 1{,}000 \times 0.02 \times £15 = £120 - £300 = -£180 \text{ a week}
$$

At £20 for a return it is $£400 - £300 = +£100$, a little more than the model's £90. So the model's job is only to disturb fewer people. A plain rule can do that too, such as "ask if there are more than ten of the same item". The model must beat *that*.

Rule 1 of Google's [Rules of Machine Learning](https://developers.google.com/machine-learning/guides/rules-of-ml) says: "Don't be afraid to launch a product without machine learning" (read 24 December 2026).

## 5. When will you know?

There are two clocks, and people often mix them up.

### The clock of the machine

Say the first answer is given on Monday 5 September 2011, and a label closes after 30 days.

- That day's labels close on **5 October**, a Wednesday.
- So the first Monday on which you can judge anything is **10 October**.
- When can a retrain first learn from the model's own use? The gate wants four weeks that do not overlap the first labels: 10, 17, 24 and 31 October. The last of them closes on 30 November. So the retrain is on **5 December, 91 days** after the start.

If customers may return goods for 90 days, the same steps end on 26 March 2012, after **203 days**. The return policy of the shop sets the speed of your project, and no tool changes it.

### The clock of the money

"The model gives good chances" is not "the question saves money". To show the second, half of the marked orders get the question, chosen at random, and half do not.

Without the question, 24% come back. If it stops a quarter, 18% do. Lesson 4.28 gives the size of each group for an 80% chance to see such a difference:

$$
n = \frac{7.849 \times (0.24 \times 0.76 + 0.18 \times 0.82)}{0.06^2} = 720
$$

With 100 marked orders a week, each group gets 50, so this takes $720/50 = 14.4$, that is 15 weeks. Then the last labels need 30 days more. Together about **four and a half months**, to find out about a gain of £312 a year.

If one customer places many orders, flip the coin for the customer and not for the order, and expect to need more weeks.

### A faster way to learn

Test the *question* first, without a model. Show it at random to half of all orders. Now each group has 500 a week. The effect is smaller, 8% against 6%, and the formula asks for 2,551 orders in each group: **6 weeks**, not 15.

The same test tells you about people who leave. Flip the coin late, at the moment when somebody presses "order", because almost nobody leaves after that by themselves. If 1% leave without the question and 3% with it, 766 in each group are enough, and that is two weeks.

It is not free. Half of the £180 a week above is £90, so six weeks cost £540, more than the model would earn in a year at £6 for a return. So take the steps in this order:

1. Ask what a return costs. An afternoon.
2. Only if it is near £13 or more: test the question at random for six weeks. At £20 the test even earns money while it runs.
3. Only if the question works and disturbs people: build a model that chooses whom to ask.

Each step can end the project.

> Run it yourself: `python code/design_lab.py hand`

It checks the sums of sections 4 and 5. Give `worth`, `timeline` and `weeks_to_see` your own values.

## 6. The smallest safe design

Suppose the answers are good and a model will be built. Which parts of the Intermediate level does it need? Sort them by one question: **if this part is missing on the first day, can we add it later without a loss?**

| Part | What it does | Day one? | The sign that would add it |
|---|---|---|---|
| Decision and owner, by name | somebody can say stop | yes | |
| The date as an input | an old day can be repeated | yes | |
| Checks at the door | broken data does not reach people | yes | |
| Log of inputs, answers and actions | explains one case, and trains the next model | yes, nothing recovers it | |
| Stand-in | what people get when the answer fails | yes | |
| Way back | the last version, in one command | yes | |
| Small random group | shows the effect, keeps labels clean | yes, nothing recovers it | |
| Gate and registry | judge and store versions | later | the second version of the model |
| Shadow | a new version answers, nobody uses it | later | the first change to a live service |
| Canary | a few users first, with a stop rule | later | a wrong answer costs a customer |
| Live service | an answer while somebody waits | later | one input is newer than last night |
| Feature store | features shared, ready to read | later | a second service needs the same features ([10.31](31-feature-stores.md)) |
| Automatic retraining | nobody has to remember | later | three retrains by hand were boring |
| Record with approval | who said yes, and for what | later | the answer decides about people ([10.32](32-the-model-record.md)) |

Most of the first seven are only a file, a column or a name.

**A sign is something that you can see happen.** "When we scale" is not a sign. "When a second service reads `spend_90d`" is one.

Here are the main parts of this course in one drawing. The solid ones are there on day one, with simple alarms among them, and the dashed ones wait for their sign.

![The whole platform for a model in three rows: make a model, use it, and learn from it. Solid parts are needed on day one. Gate, registry, live service, feature store and automatic retraining are dashed, because they can come later.](../images/whole-platform.svg)

Cover the dashed boxes with your hand: what remains is a complete system, and it is enough for the first day.

The table depends on the case. For the web shop the basket is always newer than last night, so a live service is needed from day one. For a model that decides about credit, the record with approval moves up.

## 7. One page

Here is the form, filled in for the web shop:

| | |
|---|---|
| **Decision** | At the checkout, show "is this quantity right?" or do not |
| **User, and moment** | The customer, after pressing "order", within 0.1 seconds |
| **Label, and when it closes** | The order came back within 30 days. Today only a guess: a return does not name its order |
| **Rule to beat** | Never ask. Then: ask everybody. Then: ask above ten of the same item |
| **Logged from day one** | Basket, question shown or not and why, what the customer did, old invoice number of each return |
| **If no answer comes** | No question. The order goes through |
| **Stop rule, and who may use it** | Two weeks in, stop if clearly more people leave. The head of the web shop, without asking anybody |
| **Worth** | £312 a year at £6 for a return, £4,680 at £20 |
| **The two weakest numbers** | What a return costs. How many people leave |
| **Day on which we know** | Cost of a return: this week. Test of the question: 6 weeks, and 30 days for the last labels |
| **Left out, with the sign** | A model: when the question works and disturbs people. A service for it: together with the model. Retraining: after the first model |
| **Decide again on** | A date, with the names of those who will be there |

For the returns desk, three lines are enough. Decision: how many people next week. Answer: last week's share of returns, times this week's orders, in a table on Friday. Sign for a model: the table leads to a wrong staff plan more than once a quarter.

So the result is small. A table for one user, and one question at random for the other, *if* a return costs enough. One new field in the shop's database. No model yet, and a date on which to decide again.

## 8. Defend it

Expect these five attacks. A good answer names a number or a sign, not a principle.

**"Others do this with AI."** "Maybe a return costs them £40. For us the line is at about £13. We will know our number this week."

**"Why not start with the model, and collect the data later?"** "Because the model learns from the data. Today a return does not say which order it belongs to. If we start with the model, we get a score that we cannot trust."

**"What if the data is wrong?"** "Then no question is shown, and orders go through as today. The worst case is the shop that we have now."

**"Why do you need so long?"** "Six weeks to see 8% fall to 6%, and 30 days for returns to arrive. In three weeks we would miss such an effect about four times in ten. Do you want that?" This turns a complaint into a choice.

**"What would make you change your mind?"** "A return that costs more than £13, and a test in which the question works but drives people away. Then a model that asks fewer people has a job."

## 9. Where it breaks

**The target was already promised.** Somebody told the board "30% fewer returns". Your page says that a quarter of the *marked* returns is 6 of 80, less than 8%. Show that sum to the person who made the promise first.

**The model changes its own label, and nobody planned for it.** The scores fall because the question works. Without the random group, that looks like a model that got worse.

**Nobody told the team about the random group.** A colleague sees a risky order without a question, reports a bug, and somebody "repairs" it. Name the group on the page and in the log.

**The design lists tools.** Cross out the product names. Is a decision left?

**The small first version is never looked at again.** "No model yet" becomes "no", because nobody meant to decide again. That is why the page ends with a date and names.

## Exercises

**1. By hand.** The model marks 100 orders a week, and 40 of them would really come back. The question stops a third of those. A return costs £6, 1 of 100 people leaves, and the margin is £15. What is it worth in a week, and in a year? (Answer: $40/3 = 13.3$ returns less, so $13.3 \times 6 - 1 \times 15 = 80 - 15 = £65$ a week, £3,380 a year.)

**2. The clock.** The first answer is on Monday 5 September 2011. A label closes after 14 days, and the gate wants four weeks. When is the first retrain that learned from its own use? (Answer: the first labels close on 19 September, which is a Monday. The gate weeks are 19 and 26 September, 3 and 10 October. The last closes on 24 October. That is after 49 days.)

**3. What cannot be taken back?** The kind of model; not storing the old invoice number; the size of the list; telling customers that a person decides. (Answer: the second and the fourth.)

**4. Where is the line?** Use the first example of section 4, but only 1 of 100 people leaves, and the care costs £2,560 a year. How much must a return cost? (Answer: $6c - 15 \ge 49.23$, so $c \ge 64.23/6 = £10.71$.)

**5. Harder.** Take a request from your own work and fill in the page of section 7. Then ask somebody to attack it with the five questions of section 8. Which line changed after that?

## Check yourself

<details>
<summary>What must be logged from the first day, and why just that?</summary>

What nobody can recover later: the inputs as they were at that moment, the answer, whether somebody acted on it, whether the case was in the random group, and the link to the outcome.
</details>

<details>
<summary>Why work out the worth before training a model?</summary>

The sum shows which numbers matter most. Here they are the cost of a return and the share of people who leave. Both can be learned without a model.
</details>

<details>
<summary>What makes a good sign for adding a part?</summary>

You can see it happen, and it is agreed in advance: "a second service needs the same features", not "when we grow".
</details>

## Summary

- Ask what each person will do differently on the day of the answer. One sentence can hide two products.
- Check the label before you promise a model, and ask today for the field that is missing.
- Work out the worth by hand, then move one number at a time. The weakest numbers decide what to learn first.
- Say when you will know. Labels must close, and the effect needs a random group and enough weeks.
- Start with the parts that nothing can recover later. Give every other part a sign, and the whole page a date.

**Next: [10.31 Do You Need a Feature Store?](31-feature-stores.md).** The design says which parts must be there on the first day. Somebody in the meeting says: "Then we need a feature store." Perhaps. We build a small one and find out.

## Further reading

- Google, [Rules of Machine Learning](https://developers.google.com/machine-learning/guides/rules-of-ml). Rules 1 to 4.
- Chen, D., [Online Retail II](https://archive.ics.uci.edu/dataset/502/online+retail+ii). The description of the columns.
- Lesson [11.13](../../11-system-design/intermediate/13-design-fraud.md): a much larger live model, with late labels too.
