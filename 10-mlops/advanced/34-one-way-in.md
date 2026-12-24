# 10.34 One Way In for Every Model

Some time has passed, and the shop now has five models: the call list, an estimate of spending, a count of returns, a stock forecast, and one that reads the reasons out of customers' notes. Two of them run on the weekly job that you know. The other three have scripts of their own. All the alarms ring on one phone, and it is yours.

On Friday somebody asks: "I have a sixth. Where do I put it?"

You could look after that one too. Or you could make one way in, where every model gets its checks, its log and its way back. (The orders are real. The team and the other models are invented.)

By the end you will be able to:

- list what runs, who owns it, and how it was last judged
- write a one-page agreement between a model and the shared way
- build tests that try any model without knowing what it predicts
- review what a machine cannot see
- say how people may leave the shared way, and how you may change it

**You need:** the gate, the registry and the checks on every change (lessons [10.16](../intermediate/16-the-model-gate.md), [10.17](../intermediate/17-the-registry.md) and [10.18](../intermediate/18-ci-cd-for-models.md)), and the record of [10.32](32-the-model-record.md). Lesson [3.43](../../03-data-engineering/advanced/43-standards-reviews-self-service.md) has the human side of standards and helps here. **Time:** about 2.5 hours.

The code is in [`code/way_in_lab.py`](../code/way_in_lab.py) and [`code/call_list_task.py`](../code/call_list_task.py). It was tried on a small invented shop only.

## 1. First a list, not a platform

Start with a table, not with a drawing of boxes and arrows. An example:

| Model | Owner | Runs on | Last judged | Way back | On the shared way? |
|---|---|---|---|---|---|
| Call list | Sam | the weekly job | last Monday | one command | yes |
| Spending | Kim | the weekly job | last Monday | one command | yes |
| Count of returns | left in May | a laptop | never | none | no |
| Stock forecast | left in August | its own server | on the day it was built | an old file, by hand | no |
| Reasons in the notes | Ana | its own service | last month, by hand | the old prompt, in a chat | no |

**Two models have no owner**, so nobody can say stop. **One runs on a laptop**, and when it is closed, nobody gets an alarm. And **two may be ready to go**. Before you move the count of returns to the shared way, ask the question of lesson [10.33](33-cost-and-switching-off.md): is it worth what it costs? The cheapest model to move is the one you switch off.

The risk framework of the American standards institute asks for such a list, in GOVERN 1.6: "Mechanisms are in place to inventory AI systems and are resourced according to organizational risk priorities." ([NIST](https://airc.nist.gov/airmf-resources/airmf/5-sec-core/), read on 24 December 2026.)

## 2. The agreement

A shared way needs a border: who brings what? We already have one. In the final project, everything special about a model is in one file, [`task.py`](../code/final_project/task.py), and [`project.py`](../code/final_project/project.py) does the rest.

| The model brings: ten names in one file | The way gives back |
|---|---|
| `make_rows`, `label`: the inputs and the truth for a list of Mondays | the dates, with the gap between training and gate |
| `HORIZON`, `FIRST_MONDAY`: when a label closes, where training may begin | checks at the door, before anything is trained |
| `train`, `predict` | the data key, the run, the settings, a rebuild |
| `baseline`: the simple rival | the record, the approval, the registry |
| `gate`: may this model replace that one? | the Monday job, held lists, the log |
| `invalid`, `top`: which answers nobody can use, and who is on the list | shadow, canary, the way back |

Every table of rows has the columns `customer`, `as_of` and `label`. All other columns are inputs. The tests below rely on that.

The rule for the border is short:

> What is special about this model stays in the file. What is the same for all of them is in the way.

The gate is both. *That* a gate must say yes is shared. *What* counts as worse is special. So the file brings a function called `gate`, and the way calls it with the right weeks.

![Two model files with the same ten names plug into one shared way, which does checks, training, gate, registry, the weekly job and the release.](../images/one-way-in.svg)

A third model would add one box on the left and nothing on the right.

### Does the border hold? Bring a second model

One model can never show whether a border is right. So [`call_list_task.py`](../code/call_list_task.py) gives the call list the same ten names. Most of it only passes calls on to `shop_lab` and `gate_lab`. Two things did not fit.

**The way knew about money.** Search `project.py` for `MIN_POUNDS`. The rebuild uses it to compare two estimates, and the weekly job prints the word "pounds". A chance has no pounds. The repair: the *way* chooses a tolerance that fits any number, and the *task* names its unit. Giving the call list a `MIN_POUNDS` would keep the way quiet, and fill the agreement with names that mean nothing.

**The behaviour tests had no place.** The gate of lesson 10.16 also asks about two known customers, and that needs the model. Our `gate` gets only answers. The spending model has no such tests, so for now they stay outside. Write that loss down, and add an eleventh name, `known_cases(model)`, when a second model wants them.

The general habit: **one exception stays with the model. The second one moves the border.**

## 3. Ten tests for any model

You get a file with the ten names, and you do not know what the model predicts. You can still check a lot. Change something that must not matter, or break something that must matter, and compare.

| | Test | The mistake that it must catch |
|---|---|---|
| 1 | Orders after the Monday change nothing | an input that looks ahead |
| 2 | Two trainings agree | a hidden random draw |
| 3 | Rows in another order get the same answers | answers joined by position |
| 4 | One row alone gets the same answer as in the batch | a mean taken over the batch |
| 5 | A missing column is refused | a silent zero |
| 6 | All answers can be used | infinite or negative answers |
| 7 | A model trained on shuffled labels fails the gate | a gate that lets everything pass |
| 8 | The baseline goes through the same gate | a rival made of straw |
| 9 | The model loads in a fresh process | a function that lives only in a notebook |
| 10 | The record has an owner and a purpose | nobody to call |

You know 1, 3 and 4 from lesson 10.16.

**Test 5: an error is the good result.** We take away one column at a time. If `predict` stops, fine. If the answers stay the same, the model does not use that column. If they *change*, something has filled the hole without telling anyone.

**Test 7: the gate is on trial, not the model.** We shuffle the labels and train on them. This empty model must be refused twice: against the baseline, and against the honest model. Against the baseline the margin is zero, so a margin that is far too wide shows only against the honest model.

**Test 8: a weak rival makes everybody look good.** So the baseline goes through the gate as a candidate, against one average for everybody. If it cannot match that, it is no rival.

### One by hand

Customers 7 and 9 have the chances 0.31 and 0.47.

The weekly job hands over the rows sorted the other way: 9, then 7. Inside `predict`, somebody sorts the table by customer number, "to be tidy". The answers come back as 0.31, 0.47. The job puts them next to its own rows, by position:

| Row in the job | Gets | Should get |
|---|---|---|
| Customer 9 | 0.31 | 0.47 |
| Customer 7 | 0.47 | 0.31 |

Who notices? The sum is 0.78 both ways, so the average is the same. The whole distribution is the same, so a drift chart (lesson [10.24](../intermediate/24-drift.md)) stays flat. And the wrong person gets the call.

Our own rows hide it, because `snapshot` sorts them by customer. Test 3 shuffles them on purpose.

## 4. Build it

Each test is one function. It gets what all tests share (orders, rows, the trained model, its answers for one Monday) and returns whether it passed, and **one sentence**. The first one:

```python
def later_orders_change_nothing(c):
    late = c.orders["time"] >= c.monday
    cut = c.orders[~late | (np.arange(len(c.orders)) == len(c.orders) - 1)]
    after = c.task.make_rows(cut, [c.monday])
    if list(after["customer"]) != list(c.week["customer"]):
        return False, "other customers appear when later orders are removed"
    moved = [name for name in c.week.columns.drop(KEYS) if differ(c.week[name], after[name])]
    return not moved, f"these inputs look ahead: {', '.join(moved)}" if moved else "no input looks ahead"
```

The very last line of the file stays, because `label` looks at the last date and refuses a Monday whose 30 days are not over. The labels of this cut table are wrong, so we do not compare them.

"Test 1 failed" sends the author to you. "These inputs look ahead: days_since_order" sends them to the line. `check(task, orders, record)` runs the ten, and a crash counts as a failure.

> Run it yourself: `python code/way_in_lab.py check code/final_project/task.py`, and then the same for `code/call_list_task.py`

This uses the invented shop. Add `--data data/online_retail_II.xlsx` for the real one. It sets the clock to 4 July 2011 like the final project, so the test weeks stay closed.

**The file is run, not only read.** Use this only on code from people you trust, or in a job without keys and without access to customer data, as in lesson 10.18.

How to read it:

- **All ok, and the record "not given".** The file keeps the agreement, and nobody has shown an owner yet. Whether the model is good is the gate's answer, on real orders.
- **Add `--record code/final_project/statement.json`.** Before you fill it in, it must fail and name both empty fields.
- **A test fails on a file that is right.** Repair the test for everybody. Do not add a switch for one model.

### Now test the tests

A green line proves little until you have seen it turn red. So `planted` makes ten broken copies in memory. Nine get a few extra lines, such as these. The tenth has a record without an owner.

```python
_predict = predict
def predict(model, rows):                       # sorts for itself, and does not say so
    return _predict(model, rows.sort_values("customer"))
```

> Run it yourself: `python code/way_in_lab.py planted`. It trains many models, so give it a few minutes.

Read `PLANTS` first, and write down which tests you expect to fail. Then compare:

- **Caught.** The test made for this mistake found it. Does its sentence tell the author what to do?
- **Not caught.** The *test* is weak, not the copy. Do not trust its green line until you have repaired it.
- **Also failed.** One mistake can break several tests.

Then run `planted code/final_project/task.py`. A mistake that is found in one model may slip through in another. For example, set the margins of both files to 1.0 and look at test 7. In the call list it can find the bad margin. In the spending model a few very large customers make the range wide, so it may reach past even this margin. Then the gate refuses the empty model, test 7 says "ok", and the bad margin stays hidden. So a person should still read the margins.

## 5. What a machine cannot see

Here is a file that passes. Take the call list and turn `top` upside down, so that it returns the 100 customers with the **highest** chance. The team calls the most loyal customers of the shop, and no test complains, because none of them asks who should be on the list.

"Does this do what the person wanted?" has no general test. For that you need a **readiness review**: one person who did not build the model, 30 minutes, four questions.

1. **What happens on a Monday without an answer?** "That should not happen" is not an answer.
2. **Who acts on it, and have you watched them?** Perhaps they skip everybody without a phone number, and 100 names are 80 calls.
3. **What is it not for?** If the answer is "nothing", ask who else would like to have the scores.
4. **What would make you switch it off?** A number and a date, not a feeling.

Then look at the first and the last five names on one list, together with the person who will use it. That finds the upside-down list.

Comments follow lesson 3.43: a case, then a question. Not "looks good", but "The label counts orders that are cancelled the next day. Is that what the planner wants?" Not "needs better monitoring", but "The total may move by a factor of 1.5 before anything rings. From which error does the planner order wrongly?"

**How many reviews can you do?** In Google's book on running services, taking over one service first needed two or three engineers, typically for two or three quarters of a year. Then good practice went into shared code, and it was usually one engineer and one quarter ([chapter 32](https://sre.google/sre-book/evolving-sre-engagement-model/), read on 24 December 2026). Your models are smaller, but the direction holds: what the way does by itself leaves the review.

After each review, ask which comment could be test eleven.

## 6. A way out

Some models will not fit. Ana's model reads notes with a language model. It has no `train`, and what changes is a sentence (that is lesson [10.35](35-releasing-a-prompt.md)). Forced into ten names, it gets a `train` that does nothing, and a green line that lies.

So people may leave, if they fill in this table:

| The way did this for you | Who does it now? |
|---|---|
| checks on the data before use | |
| a log of what was asked and answered | |
| a way back, tried once | |
| the phone at night | |
| the line in the list of section 1 | *not optional: every model stays in the list* |

An empty cell is not a no. It is the thing to talk about. Often only one part must go. So build the way in parts.

When a shared way pays, and what you must promise to its users, is lesson [11.28](../../11-system-design/advanced/28-platforms.md).

## 7. Changing the way itself

With five scripts, a mistake hits one model. With one way, it hits all of them on the same evening.

**Old and new names both work for a time.** Say `top` should get the Monday as well. Do not change its arguments. Accept a second name, `top_for(rows, estimate, monday)`, and fall back to `top` if a file does not have it. Move the models one at a time, and set the date on which `top` goes.

**Before each release of the way, for every model:**

1. Run the ten tests, with the old way and with the new one.
2. Build last Monday's list again with both, from the same data key and the same model version.
3. Expect **no difference**: the same names in the same order, and the same answers within the tolerance.

Step 1 shows that the files still fit, and step 2 that nothing moved. Print the names that differ: "customer 9 left the list, 0.312 became 0.318" can be explained, "two lists differ" cannot.

**The owner of a model that differs gets the difference, not a surprise.** Let them choose the Monday, even if the new list is better. If one of five cannot move this week, release for the other four. So write down the version of the way for each model, next to the version of the model.

Lesson [11.22](../../11-system-design/intermediate/22-migrations.md) does this for a live system.

## 8. Is it working?

### Days until the first judged list

From the wish to the first Monday on which somebody can say whether a real list was right. An example, asked for on 1 March 2011:

| Part | Days | Date at the end |
|---|---|---|
| Building | 15 | 16 March |
| Waiting for access to the data | 12 | 28 March, a Monday: the first list |
| The label is open | 30 | 27 April |
| Waiting for the next Monday | 5 | 2 May: judged |
| **Together** | **62** | |

The shared way can shorten the first two rows, 27 days. The other 35 belong to the calendar. Say building takes 5 days and access is there at once. Then the first list goes out on Monday 7 March, closes on 6 April, and is judged on Monday 11 April: 41 days.

So the gain is three weeks out of nine, not "ten times faster". And 12 of the days were a wait for a permission, which no code shortens. Agree once which data a model on the way may read, and let the way hold the right (lesson [9.10](../../09-cloud-kubernetes/beginner/10-identity.md)).

### The share of models that are on it

In our table it is 2 of 5. If it does not grow, ask why before you write a rule:

- **They do not know it.** Show it on their next model.
- **It does not fit.** Two models that left for the same reason show where the border is wrong.
- **It costs them more than it gives.** Then they are right.

Do not chase 5 of 5. A way that fits the strangest model is hard to use for the other four.

## 9. Teach it until you are not needed

Three Mondays with each new owner: on the first they type and you sit beside them. On the second you only watch, and write down where they stop. On the third you are away, and they have a page and a phone number.

A question that comes twice gets a line on the page or, better, a sentence in the error message. And soon, let somebody else change the way itself, while you only review.

## 10. Where it breaks

**It serves its builder.** The way was cut out of your own model, so yours fits best. Let the second model come from another person, and let *them* say what is missing.

**Forty names.** Each new model adds one, "only optional", until nobody can write a file without copying an old one. Once a year, move names that only one model uses back into its file.

**"Skip it for this one."** A test gets a switch on a busy Friday, and the switch stays. Give each exception a reason and an end date.

**Green as an argument.** "It passed the ten tests" is heard as "it is good". The tests say that the file keeps the agreement, not that the model helps.

**One person understands it.** That is lesson 10.1 again, one floor higher. Give the table in section 1 one more row: the way itself, with an owner and a backup.

## Exercises

**1. Which test?** Which of the ten catches each of these: (a) an input that is taken from the customer's last order in the whole file; (b) `rows.fillna(rows.mean())` inside `predict`; (c) in the call list, both margins of the gate set to 1.0?

<details>
<summary>Answer</summary>

(a) The first: remove the later orders and the input changes. (b) The fourth. The mean depends on who else is in the batch. It shows only if the week has missing values, so plant one. (c) The seventh, and only its second half. Against the baseline the margin is zero whatever you set.
</details>

**2. When is it judged?** A model is wished for on 1 June 2011. Building takes 5 days, and there is no wait for access. The first list goes out on Monday 6 June, and the label takes 30 days. When is it judged, and after how many days? Which part can the way still shorten?

<details>
<summary>Answer</summary>

The label closes on 6 July, a Wednesday. The next Monday is 11 July, 40 days after the wish. Only the 5 days of building are left, and even with 0 days the first Monday would still be 6 June. Nothing would be gained.
</details>

**3. Somebody wants to leave.** A team wants to leave because they need two lists each Monday, not one. What do you ask?

<details>
<summary>Answer</summary>

Does a second model need it? What does leaving cost them: who does the checks, the log and the nights? Is a small extension at the border enough? If only this team needs it, they can call the way twice, with two task files that share their code.
</details>

**4. Harder: the eleventh mistake.** Plant a mistake that all ten tests miss, and write the test for it. Add both to the lab, and run `planted` again.

<details>
<summary>One answer</summary>

Use the customer *number* as an input. It does not look ahead, and it does not change when rows are shuffled or asked alone. Yet it says nothing about a new customer. The test is in lesson 10.16: give every customer another number, ask again, and expect the same answers, row by row.

Our ten miss it because `customer` is one of the three columns that test 5 leaves alone.
</details>

## Check yourself

<details>
<summary>Why does the list come before the shared way?</summary>

It shows what hurts: no owner, a laptop, models that should be switched off. Without it you build for the models you know, mostly your own.
</details>

<details>
<summary>What belongs in the task file?</summary>

What is special about this model: label, inputs, rival, what counts as worse, who is on the list.
</details>

<details>
<summary>A planted copy passes the test that was made for it. What does that mean?</summary>

The test is weak. Repair it, and run it again on all models.
</details>

<details>
<summary>Which days until the first judged list can the way not shorten?</summary>

Those until the label closes, and the wait for the next Monday.
</details>

## Summary

- Begin with a list: model, owner, where it runs, last judged, way back.
- An agreement is one file with a few names. The second model with the same exception moves the border.
- You can test a model without knowing what it predicts: change what must not matter, break what must matter, and compare. Plant mistakes to test the tests.
- A person asks the rest.
- Let people leave, if they say who does the work. Before you change the way, rebuild last Monday's list for every model and explain each difference.

**Next: [10.35 Releasing a Prompt](35-releasing-a-prompt.md).** Some models are not trained by you at all. What do you version, test and approve when the thing that changes is a sentence?

## Further reading

- Breck et al., [*The ML Test Score*](https://research.google/pubs/the-ml-test-score-a-rubric-for-ml-production-readiness-and-technical-debt-reduction/) (2017). 28 tests and monitoring needs. Mark which of them your way does for everybody.
- Google, [*The Evolving SRE Engagement Model*](https://sre.google/sre-book/evolving-sre-engagement-model/), chapter 32 of *Site Reliability Engineering*. From reviews by hand to shared code.
