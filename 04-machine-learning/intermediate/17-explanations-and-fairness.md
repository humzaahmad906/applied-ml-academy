# 4.17 Why Did the Model Say That? Explanations and Fairness

A lender refuses a loan. The applicant asks why. You look at the model: 300 trees, and a score of 70 risk points. "Your score was too high" is true, and useless. The applicant wants to know what about *them* led to it, and what they could change.

The same week, somebody asks a second question. Are good customers from one group refused more often than those from another?

By the end you will be able to:

- share a score among its columns with Shapley values, by hand and in code
- say which question a permutation test, a partial dependence curve and a Shapley value each answer
- write reasons that a refused person can check
- compare groups with four rates, and prove why they cannot all be equal

**You need:** lessons [4.9](../beginner/09-trees-and-forests.md) (section 9), [4.11](../beginner/11-scores-thresholds-rare-classes.md) and [4.12](../beginner/12-calibration.md). **Time:** about 2.5 hours with the lab.

The code is in [`code/explain_lab.py`](../code/explain_lab.py). All people and loans in this lesson are made up.

## 1. The model we want to explain

We need a model small enough to know completely. It has three columns, each 0 or 1: high **debt**, a **missed** payment, a **new** account.

$$
\text{points} = 10 + 10 \cdot \text{debt} + 20 \cdot \text{missed} + 30 \cdot \text{debt} \cdot \text{new}
$$

The last part is an interaction: a new account adds 30, but only together with high debt. The lender refuses from 40 points up. Our applicant has all three, so the score is $10 + 10 + 20 + 30 = 70$.

How much of the 70 is due to the debt?

**First try: take it away.** Set debt to 0 and the score is 30, so debt is "worth" 40. In the same way, missed is worth 20 and new is worth 30. Together that is 90, but the score is only 60 above the start of 10. The interaction was counted twice.

**Second try: add it alone** to a person with nothing. Debt gives 10, missed 20, new 0. Now the interaction is not counted at all.

We need a rule that shares it exactly once.

## 2. Shapley values: average over all orders

Let the columns arrive one after another, and write down what each adds when it arrives. The total is always 60, but who gets the interaction depends on who comes last. There are six orders. Try **every** one and take the average. These averages are called **Shapley values**, after Lloyd Shapley, who used them to share the winnings of a game among its players.

| Orders | Debt adds | Missed adds | New adds |
|---|---|---|---|
| Debt before new: 3 of 6 | 10 | 20 | 30 |
| New before debt: 3 of 6 | 40 | 20 | 0 |
| **Average** | **25** | **20** | **15** |

If new comes first, it changes nothing, because there is no debt yet. Debt then brings its own 10 and the 30 of the pair.

Now $10 + 25 + 20 + 15 = 70$. The 30 points of the pair were split in half between the two columns that make it.

![The score of 70, built from the start of 10 and the three Shapley values](../images/from-start-to-score.svg)

### The formula

What debt adds depends only on *which* columns came before it, not on their order. So group the orders by that set $S$. With $d$ columns, there are $|S|!$ orders of those before and $(d - |S| - 1)!$ of those after:

$$
\phi_j = \sum_{S \not\ni j} \frac{|S|!\,(d - |S| - 1)!}{d!}\,\big(v(S \cup \{j\}) - v(S)\big)
$$

Here $v(S)$ is the score when only the columns in $S$ are "present". For debt, $S$ may be empty (weight $2/6$), {missed} ($1/6$), {new} ($1/6$) or both ($2/6$). So $\phi = (2 \times 10 + 1 \times 10 + 1 \times 40 + 2 \times 40)/6 = 150/6 = 25$.

## 3. "Compared with whom?"

A tree model cannot run with a column missing. So what does "not present" mean?

Above, a missing column quietly had the value 0. We compared our applicant with a person who has none of the three. That person is the **background**, also called the baseline.

**Take another background:** a person with debt, but no missed payment and an old account. That person scores 20. Debt is the same for both, so it adds 0 in every order. Missed adds 20. New always finds debt already there, so it adds 30.

| Compared with | Start | Debt | Missed | New | Sum |
|---|---|---|---|---|---|
| A person with nothing | 10 | 25 | 20 | 15 | 70 |
| A person with debt | 20 | 0 | 20 | 30 | 70 |
| Half and half | 15 | 12.5 | 20 | 22.5 | 70 |

The top reason moved from debt to the new account. No row is wrong. They answer different questions. In practice the background is a sample of rows, and $v(S)$ is a mean over them: the columns in $S$ come from our applicant, the others from each background row. Choose the sample to fit the question. For "Why was I refused?", people who were just accepted are a good choice.

## 4. Two similar columns

Now column $b$ is a copy of column $a$, both are $+1$ or $-1$ equally often, and the model is $f = a$. A person has $a = b = 1$. How much credit does $b$ get? It depends on how you fill in the missing column.

**Fill it in from any background row.** Present or not, $b$ changes nothing, so $\phi_b = 0$ and $\phi_a = 1$. This is *true to the model*. The price: we asked the model about people with $b = 1$ and $a = -1$, who do not exist.

**Fill it in from rows that fit what we know.** If we know $b = 1$, then $a$ must be 1 as well. Every set has the value 1, except the empty one with 0. So $\phi_b = \tfrac12 (1 - 0) + \tfrac12 (1 - 1) = \tfrac12$. Half the credit goes to a column that the model never reads. This is *true to the data*: $b$ does carry the information.

[Janzing and others](https://arxiv.org/abs/1910.13413) argue for the first way when the question is what the model does. Our code uses it. For a report, a simpler repair is to treat similar columns as **one** player.

## 5. The whole model: three questions that get mixed up

"Which columns matter?" can mean three things.

### Does this model lean on the column?

Permutation importance answers this. In lesson 4.9, two copies hid each other. There is a second trap, which points the other way.

Let $x_1 = x_2 = x$ with variance $s^2$, let the truth be $y = x$, and take the models

$$
f = x_1 + c\,(x_1 - x_2)
$$

On every real row the bracket is zero, so **all of these models give the same, perfect predictions**, whatever $c$ is. Now shuffle $x_2$. The error is $c\,(x_1 - x_2')$, and by the rule of lesson 4.9 its mean square is $2c^2s^2$. Shuffle $x_1$ instead and it is $2(1 + c)^2s^2$.

| $c$ | Importance of $x_1$ | Importance of $x_2$ |
|---|---|---|
| 0 | $2s^2$ | 0 |
| -0.5 | $0.5s^2$ | $0.5s^2$ |
| 5 | $72s^2$ | $50s^2$ |

The models never disagree on a real person, and yet the importance of $x_2$ runs from 0 to $50s^2$. The shuffled rows are the reason. A row with $x_1 = 2$ and $x_2 = -1$ cannot occur, so nobody tested the model there. [Hooker, Mentch and Zhou](https://arxiv.org/abs/1905.03151) give this warning for shuffling and for the curves of section 6.

### Does the task need the column?

Leave it out, **train again**, and compare on held-out rows. Here $x_2$ gets 0 for every $c$, and so does $x_1$, because either can replace the other. Use this test before you delete a column.

### Would the world change if the column changed?

Neither test says anything about this. See section 8.

## 6. Partial dependence: the shape of an effect

How does the score move as debt rises? **Partial dependence** sets the column to one value for *everybody*, takes the average prediction, and repeats this for each value.

**By hand.** Four people. Two of them have a new account. We set debt to 0, then to 1:

| Person | Missed | New | Debt set to 0 | Debt set to 1 | Change |
|---|---|---|---|---|---|
| 1 | 0 | 0 | 10 | 20 | 10 |
| 2 | 1 | 0 | 30 | 40 | 10 |
| 3 | 0 | 1 | 10 | 50 | 40 |
| 4 | 1 | 1 | 30 | 70 | 40 |
| **Average** | | | 20 | 45 | **25** |

"High debt adds 25 points" is true for nobody. Half see 10, half see 40. Worse, if a column adds 10 for one half and takes 10 from the other, the average curve is flat, and the column looks useless.

The repair is to draw one line per person before you average. These are called **ICE** curves, for individual conditional expectation. If the lines are parallel, the average is honest. If they fan out or cross, there is an interaction.

The [scikit-learn guide](https://scikit-learn.org/stable/modules/partial_dependence.html) warns as well: with correlated columns, the method builds "absurd data points".

## 7. Build it

First $v(S)$, then the formula:

```python
def coalition_value(predict, row, background, known):
    mixed = background.copy()
    mixed[:, list(known)] = row[list(known)]
    return float(np.mean(predict(mixed)))

def shapley_values(predict, row, background):
    row, background = np.asarray(row, float), np.asarray(background, float)
    d = len(row)
    sets = [s for size in range(d + 1) for s in combinations(range(d), size)]
    value = {s: coalition_value(predict, row, background, s) for s in sets}
    out = np.zeros(d)
    for j in range(d):
        for s in sets:
            if j not in s:
                weight = factorial(len(s)) * factorial(d - len(s) - 1) / factorial(d)
                out[j] += weight * (value[tuple(sorted(s + (j,)))] - value[s])
    return value[()], out
```

`value[()]` is the average prediction over the background, where the bars start. Always test that the base plus all values equals the prediction.

> Run it yourself: `python code/explain_lab.py check` (tests the code against every table so far)

### Why trees get their own method

Three columns have $2^3 = 8$ sets. Twenty have $2^{20} = 1{,}048{,}576$, and with 100 background rows that is about 105 million predictions for one person. General tools sample some of the sets, which adds noise.

For trees there is a way around. A path in a tree of depth 6 asks at most six questions, so most sets lead to the same few leaves. [Lundberg, Erion and Lee](https://arxiv.org/abs/1802.03888) use this to get exact values quickly. A boosted model is a sum of trees, and the Shapley values simply add up over the trees. This is `TreeExplainer` in the package `shap`:

```python
explainer = shap.TreeExplainer(model, data=background, feature_perturbation="interventional")
explanation = explainer(rows)
shap.plots.waterfall(explanation[0])
```

Two settings decide what the picture means ([documentation](https://shap.readthedocs.io/en/latest/generated/shap.TreeExplainer.html), read on 23 December 2026):

- **`data`** is the background. The page recommends 100 to 1,000 random rows. Without it, the method changes to `tree_path_dependent`, which uses the training counts stored in the tree. That answers another question.
- **`model_output`** is `"raw"` by default. For many boosted classifiers that means **log-odds**. A value of $+1$ moves a person from 50% to 73%, and a person at 2% only to 5%. Do not write "+1 = 1% more risk" under the plot.

For the curves, scikit-learn has `PartialDependenceDisplay.from_estimator(model, X, ["debt"], kind="both")`.

### Or use a model you can read

Do you need the 300 trees? Compare them with logistic regression, or with an [explainable boosting machine](https://interpret.ml/docs/ebm.html): boosting on one column at a time, plus some pairs, so the model *is* a set of curves you can print. If the scores on new rows are about equal, take the readable one.

## 8. Reasons for a person

A **reason code** is a short sentence that tells a person why the decision went against them. In the United States, [Regulation B](https://www.law.cornell.edu/cfr/text/12/1002.9) says that a lender's reasons must be specific and name the principal ones. That somebody "failed to achieve a qualifying score" is not enough. In the EU, the Court of Justice decided in [case C-203/22](https://curia.europa.eu/jcms/upload/docs/application/pdf/2025-02/cp250022en.pdf) (February 2025) that people must be able to understand which of their data were used and how. Handing over the algorithm is not enough. (Read on 23 December 2026. This is not legal advice.)

A recipe:

1. **Fix the background once**, in writing: for example, people who were just accepted.
2. **Group similar columns** and add their values.
3. **Keep only those that pushed towards refusal**, sort them, and take the largest few.
4. **Map each group to a sentence** that a person wrote and tested. "Recent missed payment", not `dlq_cnt_12m`.
5. **Check it by changing the input.** Score the person again with that column improved.

Step 5 finds surprises. For our applicant and the second background, the reasons are: new account 30, missed payment 20, debt 0. Refusal starts at 40 points. Change one thing at a time:

| Change | New score | Decision |
|---|---|---|
| The account is no longer new | 40 | still refused |
| No missed payment | 50 | still refused |
| No high debt | 30 | **accepted** |

The only change that helps is the one with a value of 0. A Shapley value shares out a difference. It does not say what would flip the decision. That answer is called a **counterfactual**, and the court's press release mentions this form as well. For a refused person, give both.

### An explanation is not a cause

A model of leaving customers gives a large value to "called support twice". Somebody proposes to hide the phone number. But people call *because* something is broken, and that is why they leave.

The explanation was right about the **model**: it does use the calls. It says nothing about the **world**. The `shap` documentation has [a page with this warning](https://shap.readthedocs.io/en/latest/example_notebooks/overviews/Be%20careful%20when%20interpreting%20predictive%20models%20in%20search%20of%20causal%20insights.html). For causes you need lessons [4.27](27-predicting-is-not-changing.md) and [4.33](../advanced/33-causes-without-an-experiment.md).

## 9. Is it fair? Four rates

Now the groups. A lender has 1,000 applicants in group A and 1,000 in group B. The model gives everybody one of two chances of paying back: 0.8 or 0.4. It approves the 0.8.

| | A: says 0.8 | A: says 0.4 | B: says 0.8 | B: says 0.4 |
|---|---|---|---|---|
| People | 750 | 250 | 250 | 750 |
| Pay back | 600 | 100 | 200 | 300 |
| Do not | 150 | 150 | 50 | 450 |

The model is perfectly calibrated in both groups, and the rule is the same for everyone. Is it fair?

| Rate | Group A | Group B |
|---|---|---|
| Approved, of all | 750/1000 = 75% | 250/1000 = 25% |
| Approved, of those who would pay | 600/700 = 85.7% | 200/500 = 40% |
| Approved, of those who would not | 150/300 = 50% | 50/500 = 10% |
| Pay back, of those approved | 600/750 = 80% | 200/250 = 80% |

**The good payers of group B are refused 60% of the time, those of group A 14.3%.** And the last row is exactly equal. Each row has a name:

| Equal in... | Name |
|---|---|
| row 1 | **demographic parity** |
| row 2 | **equal opportunity** |
| rows 2 and 3 | **equalised odds** |
| row 4 | **predictive parity** |

A good applicant cares about row 2. The lender cares about row 4. So "the model is fair" is not a complete sentence. Say which row, and why.

## 10. Why you cannot have them all

Let $\pi$ be the share of a group that would pay, $T$ the rate in row 2, $F$ the rate in row 3 and $P$ the rate in row 4. Of $n$ people, $T \pi n$ are approved and pay, and $F (1 - \pi) n$ are approved and do not. Row 4 says that these two stand in the ratio $P : (1 - P)$. So

$$
\frac{F(1-\pi)}{T\pi} = \frac{1-P}{P}
\quad\Longrightarrow\quad
F = \frac{\pi}{1-\pi}\cdot\frac{1-P}{P}\cdot T
$$

Check group A: $\frac{0.7}{0.3} \times 0.25 \times 0.857 = 0.5$.

Now make $P$ and $T$ equal for both groups, with $T$ above 0. If $\pi$ differs, the first fraction differs, so $F$ **must** differ. There are only two ways out: the groups have the same $\pi$, or the model makes no wrong approvals ($P = 1$, so $F = 0$). This is the argument of [Chouldechova](https://arxiv.org/abs/1610.07524). [Kleinberg, Mullainathan and Raghavan](https://arxiv.org/abs/1609.05807) prove a similar result for calibrated scores. It is arithmetic, not a flaw in one model. The choice is about values.

### What does it cost to repair a row?

To make row 2 equal, we must approve 85.7% of B's good payers: $\frac{6}{7} \times 500 = 428.6$ people. We have 200. To find the other 228.6 among those with 0.4, we approve $228.6/0.4 = 571.4$ of these people, chosen by lot, and 342.9 of them will not pay back.

Row 4 for group B then falls from 80% to $428.6/821.4 = 52.2\%$. The lender pays for that, and so do the 343 people who now have a loan they cannot pay back. [Hardt, Price and Srebro](https://arxiv.org/abs/1610.02413) describe this kind of repair after training. Separate rules for each group may be illegal, so ask a lawyer first.

A better question is why 300 good payers of group B sit at 0.4. Perhaps B's records are shorter. Then a new column, such as rent paid on time, can improve several rows at once. A threshold only moves errors around.

### Two easy answers that fail

**"We do not use the group, so it is fair."** Say 90% of B and 10% of A live in the east, and the groups have equal size. Then 90% of the people in the east are from B, and the region gives the group away. And if you never store the group, you cannot make this table at all.

**"The labels are facts."** "Paid back" is known only for people who got a loan. If good people in B were refused for years, the data hold few of their successes. No rate in the table can see that.

### Before you report

Small groups give wide ranges, so put a range on each difference, as [lesson 10.32](../../10-mlops/advanced/32-the-model-record.md) does. Look at combinations too: a model can pass for women and for older people, and fail for older women. `MetricFrame` in [Fairlearn](https://fairlearn.org/main/user_guide/assessment/perform_fairness_assessment.html) builds the table from any scores and a group column.

## 11. The lab: a world where we know the causes

**Data.** The script makes 8,000 loans for training and 8,000 for testing. Hidden trouble causes default and also makes people call support. The calls themselves do nothing. `debt_copy` is almost equal to `debt`, `region` gives the group away in 90% of cases, and `noise` is noise. The models are logistic regression and boosting.

> Run it yourself: `python code/explain_lab.py`

**Part 1: shuffled against left out.** Compare the two tests for each debt column, then for both together. The last is the real worth of debt. The `noise` row shows how much is luck.

**Part 2: one person, two backgrounds.** If the order of the reasons is the same under both, good. If it changes, decide which background is right before you write to anybody.

**Part 3: close the phone line.** The script sets all calls to 0 in a copy of the same world. Compare the change in the predicted default rate with the change in the real one. The gap shows the limit of an explanation.

**Part 4: groups.** The table of section 9, with and without `region`, and a 95% range for each difference. Is it clear of zero? Does dropping the region close the gap, or only shrink it? The share that pays back really differs between these groups, so section 10 tells you not to expect zeros everywhere.

## 12. Where it breaks

**1. Explanations that please.** Write down beforehand which columns *should* matter and in which direction. A surprise is often a leak ([lesson 4.3](../beginner/03-splits-and-leakage.md)).

**2. Explanations that hide.** [Slack and others](https://arxiv.org/abs/1911.02508) built biased models that notice unreal rows and behave well only there, so their explanations look harmless.

## Exercises

**1. By hand.** A model is $f = 5a + 3b + 4ab$, with $a, b$ either 0 or 1. The background is $(0, 0)$. Give the Shapley values for $(1, 1)$. Then change the background to $(1, 0)$. (Answer: $a$ adds 5 or 9, so 7. $b$ adds 3 or 7, so 5. The sum is 12. With the second background, $a$ gets 0 and $b$ gets 7.)

**2. Which test?** You want to stop paying for a data source with four columns. Which test do you use? (Answer: leave all four out together, train again, and compare on held-out rows with a paired range. Shuffling only describes the model you have now.)

**3. By hand.** In two groups, 50% and 20% would pay back. A model has $P = 0.8$ and $T = 0.6$ in both. Work out $F$ for each. (Answer: $1 \times 0.25 \times 0.6 = 0.15$, and $0.25 \times 0.25 \times 0.6 = 0.0375$.)

## Check yourself

<details>
<summary>A column has a Shapley value of zero for this person. Does the model ignore it?</summary>

No. The person may simply have the same value as the background, as with debt in section 3. Or two effects cancel.
</details>

## Summary

- A Shapley value is what a column adds, averaged over all orders. The values add up to the prediction minus the start.
- They always compare with a background. Another background gives other reasons.
- Shuffling asks what this model uses. Refitting asks what the task needs. Neither asks what the world would do.
- When base rates differ, equal error rates and equal precision cannot both hold, unless the model makes no wrong approvals. Choose, and say why.

**Next: [4.18 Clustering](18-clustering.md).** So far we always had labels to check against. Now there are none, and the method gives an answer anyway.

## Further reading

- Lundberg and Lee, [*A Unified Approach to Interpreting Model Predictions*](https://arxiv.org/abs/1705.07874) (2017). The paper behind the name SHAP.
- Kumar and others, [*Problems with Shapley-value-based explanations as feature importance measures*](https://arxiv.org/abs/2002.11097) (2020). The case against.
