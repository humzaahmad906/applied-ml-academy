# 4.8 Cross-Validation and Tuning

So far we checked a model on one validation part. That gives one number, and the number depends on which rows happened to land there. This lesson uses every row for checking, compares two models in a way that sees small differences, and then looks at the price of choosing: the best of many scores is always a little too good.

By the end you will be able to:

- pick the right kind of folds: plain, stratified, grouped or in time order
- compare two models with paired differences and a bootstrap range
- tune settings with random search, and say what the winning score is worth
- show that a search over useless models finds a "good" one
- use nested cross-validation when you need an honest number for the whole procedure (optional)

**You need:** [4.3 Splits and leakage](03-splits-and-leakage.md) and [4.7 Too simple, too flexible](07-overfitting-and-regularization.md). **Time:** about 2.5 hours with the lab.

The code is in [`code/cross_validation_lab.py`](../code/cross_validation_lab.py). Three of its four labs use generated data, where the right answer is known.

## 1. The problem: the winner changes with the seed

You have 300 rows and two models. You hold out 20% and measure both. Model A wins. A colleague runs the same script with another random seed for the split, and model B wins.

Neither of you made a mistake. The validation part has 60 rows. If a model is right 75% of the time, then on 60 rows the accuracy has a standard deviation of

$$
\sqrt{\frac{0.75 \times 0.25}{60}} = 0.056
$$

So scores between 0.70 and 0.80 are ordinary luck for one and the same model. If the two models differ by 0.02, one split will often name the wrong one.

You could hold out more rows, but then fewer are left for training. **Cross-validation** avoids that choice.

## 2. Every row takes a turn

Cut the rows into $k$ equal parts, called **folds**. Five is common. Then do $k$ rounds. In each round, one fold is the validation part and the model is trained from zero on the others. At the end, each row has been used for validation exactly once, by a model that had not seen it.

You get $k$ scores. Their mean is your estimate. With 300 rows it now rests on 300 checked rows, not on 60.

Two things to be clear about:

- **Cross-validation scores a recipe, not a model.** Five different models were trained. None of them is the one you ship. After the check, you train once more, on all the rows, with the same recipe.
- **It replaces the validation part, not the test part.** You will use these scores to choose, so they stop being neutral. A locked test part is still needed for the final number.

More folds mean larger training parts, closer to what the final model gets, but more training runs. Five or ten is the usual compromise.

### Which row goes where?

The folds must copy the situation in which the model will be used. If the live model meets new customers, then each validation fold must hold new customers.

![Three ways to make folds: shuffled, grouped by customer, and in time order](../images/fold-plans.svg)

| Folds | Use when | scikit-learn |
|---|---|---|
| Shuffled | rows have nothing to do with each other | `KFold(shuffle=True)` |
| Stratified | the label is a class. Each fold gets the same share of each class | `StratifiedKFold(shuffle=True)` |
| Grouped | several rows belong to one person, machine or document | `GroupKFold` |
| Time order | you will predict the future | `TimeSeriesSplit` |

Stratified folds matter when a class is rare. With 10 positives in 1,000 rows, a given shuffled fold of 200 gets none with a chance of about $0.8^{10} = 0.11$, and then its recall cannot be computed.

With time folds, each round trains only on rows before the validation part. With 12 months and three rounds: train on months 1 to 3 and check 4 to 6, train on 1 to 6 and check 7 to 9, train on 1 to 9 and check 10 to 12. The first rounds train on little data, so their scores can be worse for that reason alone. `gap` leaves out rows between the two parts, for labels that arrive late.

One trap: `cv=5` does **not** shuffle. [The documentation](https://scikit-learn.org/stable/modules/cross_validation.html) says so. If your file is sorted by city or by class, plain folds then hold different cities. Pass the splitter yourself and give it a seed.

### Build it

```python
def make_folds(n_rows, k=5, groups=None, seed=0):
    """List of (train, valid) row positions. With groups, a whole group goes to one fold."""
    labels = np.arange(n_rows) if groups is None else np.asarray(groups)
    names, code = np.unique(labels, return_inverse=True)
    if len(names) < k:
        raise ValueError(f"{len(names)} groups cannot fill {k} folds")
    order = np.random.default_rng(seed).permutation(len(names))
    fold_of_group = np.empty(len(names), dtype=int)
    fold_of_group[order] = np.arange(len(names)) % k      # deal the groups out like cards
    fold = fold_of_group[code]
    return [(np.flatnonzero(fold != f), np.flatnonzero(fold == f)) for f in range(k)]
```

Without groups, each row is its own group, so the same few lines do both jobs. The groups are put in random order and dealt out to the folds like cards. With groups of very different sizes, the folds will be unequal too. `GroupKFold` tries to balance them.

In daily work, [`cross_validate`](https://scikit-learn.org/stable/modules/cross_validation.html) does the rounds. Give it a pipeline, a splitter and a score, and it returns one score per fold.

## 3. Comparing two models

Two models, five folds, the same folds for both:

| Fold | 1 | 2 | 3 | 4 | 5 | Mean | SD |
|---|---|---|---|---|---|---|---|
| A | 0.80 | 0.84 | 0.78 | 0.86 | 0.82 | 0.820 | 0.032 |
| B | 0.82 | 0.85 | 0.80 | 0.87 | 0.84 | 0.836 | 0.027 |
| B - A | 0.02 | 0.01 | 0.02 | 0.01 | 0.02 | **0.016** | **0.0055** |

A common way to read the first two rows is: "0.820 ± 0.032 and 0.836 ± 0.027 overlap, so the difference is noise". **That is wrong.** Look at the third row. B is better in every fold, by nearly the same amount.

Where did the noise go? Fold 3 is hard for both models and fold 4 is easy for both. That moves A and B up and down together. When you subtract, it cancels. What is left is the only thing you asked about: the difference.

So the rule is: **same folds for all models, and look at the differences.** This is the same idea as the paired comparison in [lesson 7.5](../../07-llm-applications/beginner/05-build-the-test-first.md).

Overlapping spreads do not show that two models are equal. And the spread of the scores is not the uncertainty of the mean either. It mostly tells you how different the folds are.

### Do not turn five folds into a proof

It is tempting to divide 0.0055 by $\sqrt 5$, get 0.0025, and report a tiny p-value. That treats the five differences as independent. They are not. With five folds, any two training parts share three of their four folds, so 75% of their rows.

> Optional, go deeper: how large the mistake is. The rule for daily work is in the last paragraph of this part.

What does that do? If each difference has variance $s^2$ and any two have correlation $\rho$, the mean of $k$ of them has variance

$$
s^2\left(\rho + \frac{1 - \rho}{k}\right)
$$

With $\rho = 0$ and $k = 5$ that is $0.2\,s^2$. With $\rho = 0.5$, as an example, it is $0.6\,s^2$: three times as much, so the true standard error is $\sqrt 3 = 1.7$ times the one you reported. And you cannot simply estimate $\rho$ from the folds. [Bengio and Grandvalet](https://www.jmlr.org/papers/v5/grandvalet04a.html) proved that no estimator of this variance is unbiased for all kinds of data.

Use the fold differences as a guide: same sign in every fold is encouraging, mixed signs are a warning. For a claim, compare the two final models on test rows that neither has seen.

## 4. A range for the difference

On a test set, both models predict the same rows. So we have a loss per row for each model, and we can subtract them row by row. The bootstrap (lesson 2.14, Confidence intervals and the bootstrap) then gives a range: draw rows with repeats, take the mean difference, do it 2,000 times, and keep the middle 95%.

There is one catch. Rows are often not independent either. If a rainy week was hard for the model, its seven days are seven copies of one story. So we draw whole **groups**: whole weeks, or whole customers.

```python
def paired_range(old_loss, new_loss, groups=None, rounds=2000, seed=0):
    """Mean of new_loss - old_loss with a 95% bootstrap range. Below zero: the new method is better."""
    diff = np.asarray(new_loss, dtype=float) - np.asarray(old_loss, dtype=float)
    labels = np.arange(len(diff)) if groups is None else np.asarray(groups)
    if len(labels) != len(diff):
        raise ValueError("groups needs one label per row")
    names, code = np.unique(labels, return_inverse=True)
    if len(names) < 2:
        raise ValueError("need at least two groups to resample")
    total = np.bincount(code, weights=diff)               # summed difference per group
    rows = np.bincount(code)                              # rows per group
    rng = np.random.default_rng(seed)
    means = np.empty(rounds)
    for r in range(rounds):
        pick = rng.integers(len(names), size=len(names))  # whole groups, with repeats
        means[r] = total[pick].sum() / rows[pick].sum()
    low, high = np.percentile(means, [2.5, 97.5])
    return float(diff.mean()), float(low), float(high)
```

It works on losses, where lower is better, so a range fully below zero means that the new method wins. We use it for the rest of the course.

**By hand.** Four days in two weeks. The old model's losses are 4, 6, 5, 9 and the new one's are 3, 6, 3, 8. The differences are -1, 0, -2, -1, with mean **-1**. Week 1 sums to -1 and week 2 to -3. Drawing two weeks with repeats gives:

| Weeks drawn | Mean difference | Chance |
|---|---|---|
| 1, 1 | (-1 - 1)/4 = -0.5 | 1/4 |
| 1, 2 or 2, 1 | (-1 - 3)/4 = -1 | 1/2 |
| 2, 2 | (-3 - 3)/4 = -1.5 | 1/4 |

So the range runs from -1.5 to -0.5. It also shows the limit of the method. Two groups can only produce three different answers, and such a range promises far more than it knows. Count your groups before you believe a range. With only a handful, treat it as a rough sign.

## 5. Tuning

A **hyperparameter** is a setting that you choose before training, such as $\lambda$ in ridge or $k$ in k-NN. **Tuning** means trying several values, scoring each by cross-validation, and keeping the best.

**Grid search** tries every combination on a list. **Random search** draws combinations at random. Suppose you can afford nine trials for two settings, and only one of them matters. A 3 x 3 grid tests just *three* different values of the one that matters. Nine random trials test *nine*. You rarely know in advance which setting matters, and [Bergstra and Bengio](https://www.jmlr.org/papers/v13/bergstra12a.html) argue for random search on these grounds.

A small sum tells you how many trials to buy. If 5% of the space is good enough, a random trial misses it with a chance of 0.95. All of 60 trials miss it with a chance of $0.95^{60} = 0.046$. So 60 trials hit it at least once with a chance of about 95%, however many settings there are.

**Draw penalties on a log scale.** Between 0.001 and 100, a plain uniform draw lands below 1 only 1% of the time, so small penalties are almost never tried. On a log scale, three of the five powers of ten lie below 1, so 60% of the draws do. In SciPy that is `loguniform(1e-3, 1e2)`.

**Plan the cost.** 30 settings with 5 folds are 150 training runs, plus one to refit the winner on all rows.

When several settings score nearly the same, take the simplest. The order among them is mostly luck.

## 6. The winner's score is too good

Take a model that knows nothing: its true accuracy is 0.5. On 100 validation rows, the chance that it gets 60 or more right by luck is 2.8%.

Now try 50 such models, and suppose their scores are independent. The chance that *at least one* reaches 0.60 is

$$
1 - (1 - 0.028)^{50} = 0.76
$$

You would probably report 60% accuracy for a coin.

Real settings are not independent and not useless, but the effect stays. The score of a setting is its true quality plus luck. When you take the maximum, you pick settings that are good **and** settings that were lucky. The luck does not come along to new data. The more settings you try, the fewer rows you have, and the closer the settings are in quality, the larger the part that is luck. [Cawley and Talbot](https://jmlr.org/papers/v11/cawley10a.html) call this over-fitting in model selection, and show that it can be as large as the differences between learning algorithms.

Your choice is not wrong because of this. The winner may well be the best setting. Only its *score* is too good to report.

**Two honest ways to get a number:**

1. **A locked test part.** Tune with cross-validation on the rest, refit the winner, score it once.
2. **Nested cross-validation.** When you have too few rows to lock some away, put the whole search inside another cross-validation. The outer loop holds out a fold. The inner loop runs the complete search on the remaining rows. The winner is scored on the outer fold, which played no part in choosing it.

> Optional, go deeper. You need this only when you have too few rows to lock some away.

Nested cross-validation scores the *procedure* "search like this, then refit". Each outer round may choose a different setting. If the choices jump around, the data cannot tell those settings apart. It is expensive: with 5 outer folds, 5 inner folds and 30 settings, you train $5 \times (30 \times 5 + 1) = 755$ models, against 151 for the plain search. And if you then compare several procedures and report the best one, you have started a new competition, with the same problem one level up.

## 7. The labs

**Lab A: does the ranking survive?** Generated data with 300 rows. Logistic regression and k-NN are compared 50 times, each time with a new seed, once with a single 80/20 split and once with five folds. How to read it: compare the two standard deviations of the gap, and how often each model is ahead. A wide spread means that the seed decides. If one model is ahead nearly every time even with a single split, the gap is large and you did not need the folds. Note that all 50 seeds share the same 300 rows. So this shows the luck of the *split*, and not the luck of having collected these 300 rows.

**Lab B: a search on pure noise.** The features are random and the labels are coin flips, so the true accuracy of every setting is 0.5. The script draws up to 500 random settings (which columns to use, how strong the penalty), and scores each with five folds on 200 rows. It then takes the best of the first 1, 10, 100 and 500, and tests that winner on 20,000 new rows. How to read it: the best fold score can only stay or go up from line to line. The score on new rows should stay near 0.5. The distance between them is pure luck that a careless report would call skill.

**Lab C: preparation outside the pipeline.** Again pure noise: 100 rows and 2,000 columns. We pick the 10 columns that go best with the label, and then cross-validate a logistic regression on those ten.

```python
chosen = SelectKBest(f_classif, k=keep).fit_transform(X, y)      # the mistake: sees every label
wrong = cross_val_score(LogisticRegression(), chosen, y, cv=cv)
right = cross_val_score(make_pipeline(SelectKBest(f_classif, k=keep), LogisticRegression()), X, y, cv=cv)
```

In the first version, the validation rows helped to pick the columns. Among 2,000 noise columns, some will match all 100 labels fairly well by accident, *including* the labels in the validation folds. In the second version, the picking is repeated inside each round, without the validation fold. How to read it: the honest version should be near 0.5. Whatever the first one shows above that is leak. The models are the same. Only the place of one line has changed.

> Run it yourself: `python code/cross_validation_lab.py`

**Lab D: Bike Sharing.** The [daily rentals](https://archive.ics.uci.edu/dataset/275/bike+sharing+dataset) (CC BY 4.0, page checked 2026-12-23) with calendar columns only, as in lesson 4.7. The last 20% of the days are locked. On the rest, we tune ridge and k-NN with 30 random settings each, once with shuffled folds and once with time folds. Then we compare the mean absolute error in the folds with the one on the locked days. The baseline is the mean for the same month and weekday, and the range for the difference comes from resampling weeks.

> Run it yourself: `python code/cross_validation_lab.py --bike data/day.csv`

How to read it:

- **Fold error against locked error.** Which of the two fold plans came closer to the truth? With shuffled folds, the days before and after each validation day are in training, which will never be so in real use. If the shuffled folds promise much more than the locked days deliver, that is the reason to use time folds here.
- **If neither is close,** the locked period differs from the past. Rentals grew over the two years, and no way of folding the past can show a future that behaves differently.
- **Against the baseline.** A range fully below zero is a win. If it includes zero, the tuning has not bought anything you can show.
- **The nested scores** (optional) come one per outer fold, with the penalty chosen in each. Look at whether the choices agree.

The locked days are used four times here, because the lab wants to show you all four numbers. In a real project, you would pick one model from the fold scores and open the test once.

## 8. Where it breaks

**Anything outside the pipeline.** Filling gaps, scaling, choosing columns, target encoding, removing outliers: if a step looks at the data, it belongs inside the folds. Lab C shows how bad it can get. Put it in the `Pipeline` from [lesson 4.6](06-preparing-features.md), and `cross_validate` repeats it in each round.

**Decisions made by you.** You look at the scores, drop a column, look again, try another model. That is a search too, run by hand, and nobody counts the trials. Write down how many things you tried.

**Shuffled folds with repeated people.** If a customer has rows on both sides, a flexible model can recognise the customer. The tuning then prefers settings that memorise.

**A score that does not match the decision.** Tuning will faithfully maximise whatever you ask for. If accuracy is the wrong measure, you get the best model for the wrong job. Lesson [4.11](11-scores-thresholds-rare-classes.md) is about that.

## Exercises

**1. By hand.** Model A scores 0.70, 0.75, 0.65 and model B scores 0.71, 0.77, 0.68 on the same three folds. Give both means, and the mean and standard deviation of the differences. (Answer: 0.70 and 0.72. The differences are 0.01, 0.02, 0.03, with mean 0.02 and standard deviation 0.01.)

**2. By hand.** You try 10 useless settings, each with a 2.8% chance of reaching 0.60. How likely is it that at least one does, if they are independent? (Answer: $1 - 0.972^{10} = 0.25$.)

**3. Choose the folds.** (a) X-ray images, several per patient. (b) Next month's sales per shop. (c) 5,000 survey answers from different people, 3% positive. (Answer: (a) grouped by patient. (b) Time order. (c) Stratified and shuffled.)

**4. In code.** In lab B, change the number of rows from 200 to 2,000. What should happen to the best fold score of 500 settings, and why? (Answer: it should move closer to 0.5. The luck in each score shrinks with the square root of the number of rows, so by about 3.2 times.)

**5. Harder (optional).** Add nested cross-validation to lab B: put the search over 100 settings inside five outer folds. What should the outer score be? (Answer: near 0.5, give or take the noise of 200 rows, which is $\sqrt{0.25/200} = 0.035$. If it is far above that, some step still sees the outer fold.)

## Check yourself

<details>
<summary>Which of the five models from cross-validation do you ship?</summary>

None. You train a new one on all the rows with the same recipe.
</details>

<details>
<summary>Two models have overlapping score ranges over the folds. Are they equally good?</summary>

You cannot tell from that. Look at the difference in each fold, and then at the paired range on test rows.
</details>

<details>
<summary>Why is the best score of a search too good, when each single score is fair?</summary>

Each score contains luck. Taking the maximum prefers the lucky ones.
</details>

<details>
<summary>(Optional.) What does nested cross-validation measure?</summary>

The whole procedure, search included. It does not give you a single best setting.
</details>

## Summary

- Cross-validation lets each row be checked once, by a model that has not seen it. The folds must copy the real use: grouped for new people, in time order for the future.
- Compare models on the same folds and look at the differences. Folds share training rows, so do not make an exact test out of them.
- `paired_range` gives a range for the difference on test rows. Resample whole groups when rows belong together.
- The best of many scores is partly luck. Report a locked test or a nested score.
- Every step that looks at the data belongs inside the folds.

**Next: [4.9 Trees and Forests: Models That Ask Questions](09-trees-and-forests.md).** You can now judge a model fairly. It is time for models that find combinations of columns on their own.

## Further reading

- scikit-learn, [Cross-validation](https://scikit-learn.org/stable/modules/cross_validation.html), with pictures of all the splitters.
- scikit-learn, [Nested against non-nested cross-validation](https://scikit-learn.org/stable/auto_examples/model_selection/plot_nested_cross_validation_iris.html). A small worked example.
- Cawley and Talbot, [On Over-fitting in Model Selection](https://jmlr.org/papers/v11/cawley10a.html) (2010).
