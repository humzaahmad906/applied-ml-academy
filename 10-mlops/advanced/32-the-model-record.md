# 10.32 The Model's File

The shop has a new operations manager. On the first day they ask three questions about the model that picks customers to call:

1. Who owns it?
2. What may it be used for?
3. Who said yes?

The team looks at each other. The registry says that Kim moved the alias on 5 September. But Kim only ran the command. The person who wanted the list has left. And last week the finance team asked for the scores, "to see which customers are risky". Nobody knew whether that was allowed, so somebody sent the file.

No model failed here. What is missing is a page that says what this model is *for*, and proof that a person read it and agreed.

By the end you will be able to:

- build a **model record** in which people write only what a machine cannot know
- compare mistakes between two groups, and say when the data is too small to tell
- choose how much approval a model needs from the harm it can do
- refuse a promotion when the record is incomplete, old or not approved

**You need:** lessons [10.4](../beginner/04-tracking-experiments.md), [10.16](../intermediate/16-the-model-gate.md) and [10.17](../intermediate/17-the-registry.md). **Time:** about 2 hours.

The code is in [`code/model_record_lab.py`](../code/model_record_lab.py). Its functions were tried on toy input only, so this lesson reports no results.

## 1. The document nobody updates

Somebody fills in a template with 40 headings the night before a review. Three things go wrong:

- **It is typed by hand.** The page says "trained on data up to March". The model was trained again in June.
- **It is not tied to a model.** It describes "the call model". Which version?
- **Nothing depends on it.** You can promote a model with an empty page. So one day, under time pressure, somebody will.

The repairs are the plan for this lesson: copy every fact that a machine knows, store the hash of the model file in the record, and let the promotion command refuse without it.

## 2. What goes in

Split the record by one question: **could a program find this out?**

### Facts: copied, never typed

The registry (10.17) gives the hash of the model file. The tracker (10.4) gives the run id, settings and scores. The run's tags give the code commit, the data key, the training dates and the date of the newest closed label. The gate (10.16) says whether it passed and why. The evaluation in section 3 gives the mistakes in each group.

If one of these is empty, do not type it in. A step did not save what it should. Repair the step.

### The statement: written by people

No program can know these. Here is the statement for our model. (The team and the calls are our invention, as lesson 10.1 says.)

| Field | Our model |
|---|---|
| Owner | Sam, account team lead |
| Backup | Kim, data team |
| Purpose | Pick the 100 customers to call each Monday |
| Decision | A person calls. The call offers help and changes no price |
| **Not for** | Credit or payment terms. Changing prices. Customers who asked for no calls |
| Limits | Knows nothing about customers without an order in the last 90 days |
| Risk, with the reason | Low: a needless call is the worst direct result |
| Next review | 4 December 2011 |

**The owner is a person who can say stop.** "The data team" is not an owner. The owner is usually from the side that *uses* the model, because they know what a wrong call costs.

**"Not for" is the most useful line on the page.** A purpose sounds harmless and gets stretched. The model gives the chance that a customer buys again. Finance may read a low chance as "will not pay". But a customer who paid every bill and moved abroad gets a low score too. To write this list, ask: who would like to have these scores, and what would they wrongly believe about them?

**A limit is something the reader can act on.** "Knows nothing about customers without an order in the last 90 days" tells the account team that their longest lost customers are never on the list.

This kind of page is often called a **model card**, after a [2018 paper by Mitchell and others](https://arxiv.org/abs/1810.03993). Ours has two additions: it is bound to one file, and a program reads it.

## 3. Mistakes by group

Lesson 10.16 used slices to block a release. Here we use them to tell the reader who carries the mistakes. First decide what a mistake is. Our list has 100 places. A place is **wrong** if the customer would have bought again anyway. Then the call was not needed.

### By hand

Say we take one month of lists and count each customer once. (Example numbers, not results.)

| Group | On the list | Wrong | Share |
|---|---|---|---|
| UK | 80 | 12 | 15% |
| Not UK | 30 | 9 | 30% |

Is that difference real, or luck? Use the Wilson range from [lesson 7.5](../../07-llm-applications/beginner/05-build-the-test-first.md):

- UK: 9% to 24%
- Not UK: 17% to 48%

The ranges overlap. That does not prove "no difference". The question is about the *difference*, so give the difference its own range. A simple way, by Newcombe, builds it from the parts we have. The difference is $d = 0.30 - 0.15 = 0.15$. For the low end, take the distance from the second share down to its low end, and from the first share up to its high end:

$$
0.15 - \sqrt{(0.30 - 0.167)^2 + (0.244 - 0.15)^2} = 0.15 - 0.163 = -0.013
$$

For the high end, use the other two distances:

$$
0.15 + \sqrt{(0.479 - 0.30)^2 + (0.15 - 0.088)^2} = 0.15 + 0.189 = 0.339
$$

Zero is just inside. The honest sentence for the record is:

> Needless calls: 15% in the UK, 30% elsewhere. The difference may be anything from -1 to +34 points. We cannot rule out chance, and we cannot rule out a large problem. Count again when we have four times as many customers.

Why four times? The same shares with 320 and 120 customers would give a low end of about +6 points.

What you must not write is "no difference found". As in [lesson 7.15](../../07-llm-applications/intermediate/15-testing-rag.md), "could not tell" is not "safe".

### Which mistake should be equal?

A second trap does not go away with more data. "Treat both groups the same" can mean different things, and they pull against each other.

Take two groups of 1,000 customers. In group A, 400 will stop buying. In group B, only 100 will. Suppose the model is equally good in two ways: it finds 75% of those who stop, and 25% of its list is wrong.

| | Group A | Group B |
|---|---|---|
| Will stop buying | 400 | 100 |
| Found by the model (75%) | 300 | 75 |
| List size, if 25% is wrong | 400 | 100 |
| Wrong places on the list | 100 | 25 |
| Loyal customers | 600 | 900 |
| **Loyal customers called for nothing** | 100 / 600 = **16.7%** | 25 / 900 = **2.8%** |

Two of the measures are equal, and the third differs by a factor of six. The groups have different rates to begin with, and then all three cannot be equal unless the model makes no mistakes. This was [studied for tools that predict crime](https://arxiv.org/abs/1610.07524) (Chouldechova, 2016), where a false alarm costs far more than a phone call. Lesson [4.17](../../04-machine-learning/intermediate/17-explanations-and-fairness.md) proves it in a few lines.

So the record must say **which** measure you compared, and why that one. For us, the wrong share of the list is a fair choice, because it is what the account team pays for. For a model that refuses loans, the person who is wrongly refused matters most, and you would look at the last row.

Our data has no age, sex or health, so we can only check country. Write that down too. "Not checked, because we do not have the data" is a real limit.

## 4. How much approval?

One rule is that people sign every version. If the model is retrained each week and two people need an hour each, that is $52 \times 2 = 104$ hours a year. Soon they sign without reading. Lesson 8.21 (Give it less power) shows the same for agents.

The other rule is that nobody signs, and that is where our story began. So look at the harm. Four questions are enough to start:

1. What is the worst thing that can happen to a **person** if the output is wrong?
2. Can it be undone?
3. Does a person decide, or does the output act by itself?
4. Would the person ever find out, and can they object?

Three worked decisions:

| Model | Worst result for a person | Undo? | Who decides? | Risk |
|---|---|---|---|---|
| Monday call list | A needless call | Nothing to undo | A person | Low |
| Stock forecast | None directly. The shop buys too much | Partly | A person | Low for people. Money needs its own limit |
| Credit limit for a customer | Refused without a reason | Hard | The model | **High** |

The call list and the credit limit could use the *same model file*. Risk belongs to the use, not to the algorithm.

### What does a signature cover?

This settles the weekly problem.

- **High risk: the signature covers everything.** Statement, settings, data key, scores. Any new version needs a new signature.
- **Low risk: it covers the statement and the recipe.** The recipe is the code commit and the settings. New data with the same recipe keeps the signature, *if the gate passes*.

With four changes of recipe a year, low risk now costs $4 \times 2 = 8$ hours, not 104.

This only works because the gate judges each new version. So treat a change to the gate's margins as a change that needs a yes.

For high risk, ask two people: the owner, and somebody who gains nothing from the release. The person who made the version never counts as an approver.

## 5. Build it

`build_record` takes the statement from people and copies the rest. A missing tag becomes `None` and does not crash, on purpose. A crash would tell you about the first gap. The check below lists all of them.

### An approval that notices changes

The approval holds a hash of what Sam read:

```python
def signed_part(record):
    statement, facts = record["statement"], record["facts"]
    if statement.get("risk") == "low":
        return {"statement": statement, "recipe": {"code": facts["code"], "params": facts["params"]}}
    return {"version": record["version"], "statement": statement, "facts": facts}

def approve(record, name, role, on, note=""):
    others = [a for a in record["approvals"] if a["name"] != name]
    record["approvals"] = others + [{"name": name, "role": role, "on": on, "note": note,
                                     "covers": content_hash(signed_part(record))}]
```

Follow three changes through it:

- **Somebody edits the purpose.** The statement is in the signed part, so the hash is new. The old approval no longer counts, and `promote` refuses until the same person says yes again.
- **New data, same recipe, low risk.** The data key is not in the signed part. `carry_over` copies the approval to the new version, and it still counts.
- **Somebody changes the risk from high to low, to need fewer signatures.** The risk is inside the statement, so every approval falls away. The owner has to say yes to the new, lower risk.

This catches accidents and lazy edits. It does not stop a cheat, because anyone who can write the file can also write a new hash.

### The check, and the only door

`problems(record, today, made_by)` returns one plain sentence for each reason to refuse. It asks:

- Is every field of the statement filled in, and every fact present?
- Did the gate pass?
- Is the review date still ahead?
- Is the newest closed label at most 60 days old?
- Is there an approval from each role that the risk asks for, covering this content, and not from the maker?

The 60 days are our setting. The last test label closes on 31 August 2011, so this evidence is good until 30 October. After that, measure again on newer weeks, even if the model did not change. A score describes the weeks it was measured on.

Then promotion goes through one function:

```python
def promote(registry, record, today, made_by, why, alias="champion"):
    found = problems(record, today, made_by)
    if file_hash(registry.path(record["version"])) != record["facts"]["model_sha256"]:
        found.append("the record describes another model file")
    if found:
        raise PermissionError("not promoted: " + "; ".join(found))
    registry.point(alias, record["version"], made_by, why)
```

Without the hash comparison, a perfect record for version 3 could open the door for version 4.

Going back is different. When the list is wrong on Monday morning, `registry.undo` must work at once, without a new signature. The older version was approved when it went live. Check afterwards that its review date has not passed.

### Now answer the manager

A customer asks about a call on 3 October. The prediction log (10.23) gives the model version for that day. The registry's history (10.17) says who moved the alias, when and why. The record of that version says who approved it, for what purpose, and what they read.

Keep a record as long as anyone may ask about a decision the model made, even after the model is gone. Never put customers' names or ids in it, so that a request to delete a person's data does not touch it.

### When a customer asks why

"Why did you call me?" The log line holds the features and the chance. Lesson [4.17](../../04-machine-learning/intermediate/17-explanations-and-fairness.md) shows how to split a chance into parts, one for each feature, and how to turn them into a sentence. Here we need only what the *record* must hold, so that two people give the same answer.

**By hand.** The model gave this customer 0.30. The parts of such an explanation always add up to the difference from a comparison group. So which group?

| Compared with | Their average chance | The parts add up to |
|---|---|---|
| All customers that Monday | 0.50 | $0.30 - 0.50 = -0.20$ |
| Customers just above the list | 0.33 | $0.30 - 0.33 = -0.03$ |

(Example numbers.) The first explains why this customer is unusual. The second explains why they are on the list and their neighbour is not. The largest reason can differ between the two. If nobody wrote down the group, one colleague says "you have not ordered for a while" and another says "you returned a parcel", and both used the same model.

So for a model that decides about people, add four lines to the statement:

- **the method**, with its version
- **the comparison group**, as a data key (lesson [10.5](../beginner/05-data-versions.md)), not as a description
- **who may answer** a customer, and in which words. Raw feature names are not an answer
- **what it does not say**: the parts describe the model, not why the customer stopped buying

Then explain with the model version from the *log line*, never with the one that is live today. And test the path once before you need it: take one old line, load that version, and check that it gives the logged chance again. If it does not, any explanation is about another model.

## 6. The tools, and the law

### In the registry you already have

MLflow's registry can hold [tags on a model version](https://mlflow.org/docs/latest/ml/model-registry/workflow/). Its guide shows this example:

```python
client.set_model_version_tag("example-model", "1", "validation_status", "approved")
```

This is handy for search, but it does not say who approved, for what use, or which content. It can also be set again or deleted. So save the record as a file next to the model, put its hash in a tag, and let your own release job run the checks. Give only that job the right to move the alias. Lesson 9.10 (Who may do what) shows how.

Keep the statement in Git, next to the training code. Then a change of purpose is a pull request, with a reviewer and a date.

### The law, in short

This is a map and not legal advice. All pages were read on 23 December 2026. **Ask a lawyer who knows your country and your use.**

**The EU AI Act** sorts systems by use, as we did. [Annex III](https://artificialintelligenceact.eu/annex/3/) lists high-risk uses, among them hiring, managing workers, and judging whether a person is creditworthy. A list of customers to call is not named there. A credit limit for a person might well be. So the same scores, used by finance, could move you into another class.

For high-risk systems, documentation must exist [before the system is put into service, and be kept up to date](https://artificialintelligenceact.eu/article/11/). The dates moved in 2026. After Regulation (EU) 2026/1744, [in force since 27 July 2026](https://cms.law/en/gbr/publication/the-eu-s-digital-omnibus-streamlined-ai-act-compliance-rules-are-now-in-force), [the duties apply](https://digital-strategy.ec.europa.eu/en/policies/regulatory-framework-ai) from **2 December 2027** for stand-alone systems and from **2 August 2028** for those inside regulated products.

[Annex IV](https://artificialintelligenceact.eu/annex/4/) says what the documents hold. You have built much of it: purpose and version, development and data, testing and why the measures fit, human oversight, changes over the system's life, and how you watch it after release (lessons 10.23 to 10.26). It also asks for things this course does not give you, such as a full risk management system. The provider keeps the documents [for 10 years](https://artificialintelligenceact.eu/article/18/). Whoever uses the system keeps its logs [for at least six months](https://artificialintelligenceact.eu/article/26/), unless another law sets a different time.

**Personal data law** touches low-risk models too. Under [Article 21 of the UK GDPR](https://www.legislation.gov.uk/eur/2016/679/article/21), a person may object to the use of their data for direct marketing at any time, and that includes profiling for it. Whether our call is direct marketing is a question for the lawyer. But "customers who asked for no calls" is on our forbidden list, and it needs code: remove them *before* the 100 are chosen, so that the list still has 100 names.

**Banks in the United States** have their own guidance. [SR 26-2](https://www.federalreserve.gov/supervisionreg/srletters/sr2602.htm) replaced the older SR 11-7 on 17 April 2026. It is aimed mostly at banks with more than \$30 billion in assets. It leaves generative and agentic AI out of its scope, and it says that it sets no enforceable standards. It still advises an inventory of all models, which is a sound habit.

## 7. The lab

**Part 1: does it refuse?** The lab builds one complete toy record and damages a copy in ten ways. Among them: no owner, a purpose changed after approval, a failed gate, another model file. Each copy goes through `promote`.

> Run it yourself: `python code/model_record_lab.py refuse`

- Every damaged copy must be refused, and **the sentence must name the damage**. A refusal for the wrong reason is a bug in the check.
- The undamaged record must be promoted. A check that refuses everything would pass the first test.

**Part 2: who is on the list?** This uses the shop data. It trains the model from lesson 10.1, takes the 100 lowest chances on each of the five test Mondays, and compares customers in the UK with all others.

> Run it yourself: `python code/model_record_lab.py groups`

The same customer can be on several Mondays, so the 500 places are not 500 separate facts. The Wilson range would be too narrow. The lab picks *customers* at random, with all their weeks, as in lesson 10.16.

- First compare each group's share of the customers with its share of the list. A gap is not a fault by itself. One group may simply buy less often.
- Then read the range of the **difference**. If it is entirely above or below zero, write the difference in the record as a limit and look for the cause.
- If it includes zero, look at how wide it is. A wide range means "cannot tell", and the record must say so.

## 8. Where it breaks

**There is a side door.** Anyone who can call `registry.point` does not need `promote`. Only access rights close this: people propose, and the release job moves the alias.

**The approval is text.** Our record believes the name it is given. In real use, take the name from a login, for example from the approved pull request. Lesson 8.21 (Give it less power) ties each yes to one exact action and keeps it out of the reach of the one who asked.

**The page is complete and empty.** "Limits: none known." No program can see that this is lazy. Ask approvers to write one sentence in the `note`: what did you check?

**The use changes and the model does not.** Finance opens the shared folder and uses the list for payment terms. Limit who can read the scores, put the purpose at the top of the list itself, and at each review ask the owner: who uses this today?

## Exercises

**1. A range by hand.** In one group 5 of 50 list places are wrong, in another 10 of 50. The Wilson ranges are 4% to 21% and 11% to 33%. What are the ends of the range of the difference, and what do you write? (Answer: $d = 0.10$. Low: $0.10 - \sqrt{(0.20 - 0.11)^2 + (0.21 - 0.10)^2} = 0.10 - 0.14 = -0.04$. High: $0.10 + \sqrt{(0.33 - 0.20)^2 + (0.10 - 0.04)^2} = 0.10 + 0.14 = 0.24$. Write: 10% and 20%, difference from -4 to +24 points, cannot tell yet.)

**2. Equal in two ways.** Group A has 1,000 customers of whom 500 will stop, and group B has 1,000 of whom 200 will. The model finds 80% in both, and 20% of each list is wrong. What share of loyal customers is called for nothing? (Answer: A finds 400, so its list has 500 places and 100 are wrong: $100/500 = 20\%$. B finds 160, so its list has 200 places and 40 are wrong: $40/800 = 5\%$.)

**3. Does the signature hold?** The model is low risk and approved. Which of these need a new approval: (a) retrained on four more weeks, gate passed; (b) one feature added; (c) the owner leaves and a new one is named; (d) the random seed changes? (Answer: b, c and d. A feature changes the code. The owner is in the statement. The seed is one of the settings. If you think a seed needs no signature, take it out of the signed part on purpose.)

**4. Harder.** Write a function that reads all records and prints the inventory: one line per model in use, with owner, risk, review date, and days until the review. Sort it so that the most urgent line is on top. How would it notice that an owner has left?

## Check yourself

<details>
<summary>The record has no data key. Why not just type it in?</summary>

Because the empty field shows that the training step did not save the key. If you type it, you hide the fault, and you may type the wrong key. Repair the step and make the run again.
</details>

<details>
<summary>The ranges of two groups overlap. Is there no difference?</summary>

You cannot conclude that. Two ranges can overlap a little while the range of the difference stays above zero. Compute the range of the difference.
</details>

<details>
<summary>Why may a low-risk approval survive a weekly retrain?</summary>

The person approved the purpose and the recipe, and neither changed. The gate judges each new version. If the gate, the recipe or the statement changes, a new approval is needed.
</details>

## Summary

- Copy facts from the run, the gate and the registry. People write only the owner, purpose, forbidden uses, limits, risk and review date.
- Compare groups through the range of the difference, and name the measure you chose. Not all measures can be equal at once.
- Set the approval by the harm a wrong output can do to a person. A signature must say what it covers.
- A record matters only when promotion refuses without it, and when there is no second door.

**Next: [10.33 What a Model Costs, and When to Switch It Off](33-cost-and-switching-off.md).** The record names an owner. Next the owner has to answer a harder question: is this model still worth what it costs?

## Further reading

- Mitchell et al., [*Model Cards for Model Reporting*](https://arxiv.org/abs/1810.03993) (2018). The paper behind the idea.
- [EU AI Act, Annex IV](https://artificialintelligenceact.eu/annex/4/). Read it once, even if your system is not high risk.
