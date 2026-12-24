# 4.12 Can You Trust the Probability?

Two models look at the same ten customers. Both split them into the same two groups of five. In the first group, 3 of 5 really leave. In the second, 1 of 5 leaves.

| | First group | Second group |
|---|---|---|
| Model A says | 0.8 | 0.2 |
| Model B says | 0.6 | 0.2 |
| Really leaves | 3 of 5 | 1 of 5 |

Both models put everybody in the same order, so their ROC AUC is identical. Now use them. An offer costs 7, and it saves 10 if the customer was about to leave. So we send it when $p > 0.7$.

- Model A sends five offers. That costs 35 and saves $3 \times 10 = 30$. **We lose 5.**
- Model B sends none. We lose nothing.

*(All numbers in this example are made up.)*

Same ranking, different money. In lesson [4.11](11-scores-thresholds-rare-classes.md) the threshold came from a formula that needs a real probability. In this lesson we check whether we have one.

By the end you will be able to:

- read a reliability table, and say when its gaps are only luck
- say what the Brier score rewards, and which constant belongs beside it
- repair probabilities with Platt scaling, isotonic regression and temperature
- undo the shift that undersampling causes, with one formula

**You need:** lessons [4.5](05-logistic-regression.md) (log-odds) and [4.11](11-scores-thresholds-rare-classes.md). **Time:** about 2 hours with the lab.

The code is in [`code/calibration_lab.py`](../code/calibration_lab.py). **We have not run its experiment**, so this lesson states no results from it.

## 1. What an honest probability is

One customer either leaves or stays. You can never see that "0.8" was right for one person. You can only check it for a group.

A model is **calibrated** if, among all the people to whom it gives the probability $p$, a share $p$ is really positive. Of all the days with "70% chance of rain", it should rain on 70%.

Being calibrated is not enough. Say to everyone the overall share, 0.4 in our example. That is perfectly calibrated, and useless, because it treats all customers alike. We want both things: **calibrated**, and **able to separate** people. AUC measures the second and does not see the first.

### The reliability table

Cut the line from 0 to 1 into ten equal **bins**. Put each row in the bin of its predicted probability. For each bin, compare two numbers: the average prediction and the real share of positives.

For model A:

| Bin | Rows | Average prediction | Real share | Gap |
|---|---|---|---|---|
| 0.2 to 0.3 | 5 | 0.2 | 0.2 | 0 |
| 0.8 to 0.9 | 5 | 0.8 | 0.6 | 0.2 |

Draw the last two columns against each other, and you have a **reliability diagram**. An honest model lies on the diagonal.

![Reliability diagram of model A, with the repair of one group](../images/reliability.svg)

A point *below* the diagonal means that the model says more than happens. A point *above* means that it says less. If the high points are below and the low points above, the model is **over-confident**: too close to 0 and 1. The opposite pattern is **under-confident**.

## 2. One number for it

### Calibration error

The **expected calibration error** (ECE) is the average gap, weighted by the rows in each bin:

$$
\text{ECE} = \sum_b \frac{n_b}{n}\,\big|\,\text{prediction}_b - \text{share}_b\,\big| = 0.5 \times 0 + 0.5 \times 0.2 = 0.10
$$

It is easy to explain, and it has two weak spots.

**It can hide errors inside a bin.** Ten customers get 0.71, and 8 leave. Ten others get 0.79, and 7 leave. Both groups are wrong. But they share a bin. Its average prediction is 0.75, its real share is $15/20 = 0.75$, and the gap is zero.

**It is above zero even for a perfect model.** Take a bin with 10 people whose true chance is 0.5. The real share will move around 0.5 by about $\sqrt{0.5 \times 0.5/10} = 0.16$, by luck. A gap of 0.16 means nothing there. The more bins you use, the fewer rows are in each, and the larger the lucky gaps.

So never read an ECE alone. Our code has `error_by_luck`. It takes your predictions as if they were perfect, draws random outcomes from them many times, and returns the error that 95% of those draws stay under. If your error is below that, you have no evidence of a problem.

### The Brier score

The **Brier score** is the mean squared distance between the probability and the outcome, which is 0 or 1. Lower is better, and there are no bins:

$$
\text{Brier} = \frac{1}{n}\sum_i (p_i - y_i)^2
$$

**Model A.** In the first group, three people have $(0.8 - 1)^2 = 0.04$ and two have $(0.8-0)^2 = 0.64$. That makes 1.40. In the second, one has $(0.2-1)^2 = 0.64$ and four have $0.04$. That makes 0.80. The total is 2.2, and the Brier score is $2.2/10 = \mathbf{0.22}$.

**Model B.** The first group is now $3 \times 0.16 + 2 \times 0.36 = 1.20$. The second is still 0.80. The Brier score is $2.0/10 = \mathbf{0.20}$. It is better, although the ranking has not changed.

### Why it rewards honesty

> Optional, go deeper: the proof. The result: the best thing to say is the truth. A model that separates people better also gets a lower score. Read the last paragraph of this part in any case, because it gives the constant that belongs beside each Brier score.

Take a group where the true share is $q$ and we say $p$. The average squared distance is

$$
q(1-p)^2 + (1-q)p^2 = \underbrace{(p-q)^2}_{\text{our mistake}} + \underbrace{q(1-q)}_{\text{luck that remains}}
$$

(Multiply out both sides: each gives $q - 2pq + p^2$.) The second part does not depend on $p$. So the best thing to say is $p = q$, the truth. You cannot win by exaggerating. A score with this property is called **proper**. Log loss from lesson 4.5 is proper too, and it punishes a confident mistake much harder.

Check it on model A. First group: $0.2^2 + 0.6 \times 0.4 = 0.28$. Second: $0 + 0.2 \times 0.8 = 0.16$. The mean is 0.22.

The second part shows a trap. It becomes small when the groups are close to 0 or 1, so when the model separates people well. **A lower Brier score can come from better separation, not from better calibration.** Read it together with the reliability table.

It also depends on the base rate. Saying the overall share $\pi$ to everybody scores $\pi(1-\pi)$. With 40% positives that is 0.24, and with 5% it is only 0.0475. So a Brier score of 0.05 is a poor result for a rare class. Always print this constant beside it.

## 3. Where bad probabilities come from

**You changed the training data.** Class weights and undersampling multiply the odds, as we derived in 4.11. This cause is the easiest to repair.

**The model averages.** A random forest averages many trees. Suppose the truth is 0. The forest can say 0 only if *every* tree says 0. One noisy tree pulls the average up, and nothing can pull it below zero. The same happens near 1. So forests tend to avoid both ends, which makes them under-confident there. [Niculescu-Mizil and Caruana](https://www.cs.cornell.edu/~alexn/papers/calibration.icml05.crc.rev3.pdf) explain this, and also found that forests were well calibrated on some of their problems. So it is a tendency, not a law.

**The model fitted too closely.** A flexible model pushes its training rows towards 0 and 1, because that lowers the training loss. New rows do not deserve such certainty.

**The world changed.** A model that was honest in spring can be wrong in autumn, when more people leave.

**Logistic regression** starts with an advantage. If the intercept is not penalised, its gradient $\sum (p - y)$ is zero at the end of training. So the average prediction on the training rows equals the real share. That holds for the average only. If the true curve is not a straight line in the log-odds, single regions can still be off.

## 4. Three repairs

All three learn a function from the old probability to a new one. The model itself is not touched. Write $z = \ln\frac{p}{1-p}$ for the log-odds and $\sigma$ for the sigmoid that turns them back.

### Platt scaling: a slope and a shift

$$
p_{\text{new}} = \sigma(a\,z + c)
$$

This is logistic regression with one feature, the old log-odds. The **slope** $a$ repairs confidence: below 1, it pulls everything towards the middle. The **shift** $c$ moves everything up or down.

**By hand, for model A.** Two groups and two unknowns, so we can hit both shares exactly.

- The old log-odds are $\ln(0.8/0.2) = 1.386$ and $-1.386$.
- We need $\ln(0.6/0.4) = 0.405$ and $\ln(0.2/0.8) = -1.386$.
- Slope: $a = (0.405 + 1.386)/(1.386 + 1.386) = 0.646$.
- Shift: $c = 0.405 - 0.646 \times 1.386 = -0.490$.

(Real implementations also soften the labels 0 and 1 a little, so that a small sample cannot force extreme answers. Ours does too.)

As long as $a$ is positive, the order of the customers stays the same, and so does the AUC.

### Temperature: only a slope

$$
p_{\text{new}} = \sigma(z / T)
$$

One number. $T$ above 1 pulls everything towards 0.5. It is popular for neural networks with many classes, where [Guo et al.](https://arxiv.org/abs/1706.04599) found it surprisingly effective, because it leaves the winning class as it is.

It cannot shift. A prediction of 0.5 stays 0.5 for every $T$. **On model A,** both groups keep the same distance from 0.5, so we get some $s$ for the first and $1 - s$ for the second. The rows on the "right" side are 3 in the first group and 4 in the second, 7 of 10. So log loss picks $s = 0.7$, which means $T = 1.386/0.847 = 1.64$. The new values are 0.7 and 0.3. Both are wrong. For two classes with a rare positive, use Platt.

### Isotonic regression: any curve that goes up

**Isotonic regression** assumes one thing: a higher score never means a lower chance. It finds the best staircase that never goes down.

The method is called *pool adjacent violators*. Sort by score. Whenever a value is higher than the next one, merge the two and give them their average.

**By hand.** Scores 0.1, 0.3, 0.5, 0.7, 0.9 with labels 0, 1, 0, 1, 1. The labels go up, then *down* from 1 to 0, so we merge the second and third into 0.5:

$$
0,\ 1,\ 0,\ 1,\ 1 \quad\rightarrow\quad 0,\ 0.5,\ 0.5,\ 1,\ 1
$$

Now it never falls, and we stop. Look at the ends. It says "certain" for the top two customers, because both happened to leave. **With few rows, isotonic regression learns the noise.** It also creates ties: 0.3 and 0.5 now have the same probability, so the AUC can change.

| | Learns | Choose it when |
|---|---|---|
| Temperature | 1 number | Many classes, a neural network |
| Platt | 2 numbers | Little data, or a rare class. The safe default |
| Isotonic | A whole staircase | Thousands of rows, and Platt leaves a visible bend |

The [scikit-learn guide](https://scikit-learn.org/stable/modules/calibration.html) puts the border for isotonic at roughly 1,000 rows (checked 23 December 2026). With a rare class, count the positives as well. A thousand rows with 20 positives is little data.

### Use rows the model has not seen

Never fit the repair on the training rows. The model is more certain and more right on those than it will ever be again, so there seems to be nothing to repair. You need separate data for each job: train the model, fit the repair, and test the result.

## 5. Undo undersampling with a formula

If you know why the probabilities are off, you do not need to learn a repair. Say you kept all positives and a share $\beta$ of the negatives.

Odds are positives divided by negatives. With only $\beta$ times as many negatives, the odds in the training sample are too high by a factor $1/\beta$. So multiply by $\beta$:

$$
\frac{p_{\text{true}}}{1 - p_{\text{true}}} = \beta\,\frac{p}{1-p}
\quad\Longrightarrow\quad
p_{\text{true}} = \frac{\beta p}{\beta p + 1 - p}
$$

**By hand.** With $\beta = 0.1$, a predicted 0.5 is really $0.05/(0.05 + 0.5) = 0.091$. That is our threshold from 4.11, for a miss ten times as costly as a false alarm.

A class weight $w$ is the same with $\beta = 1/w$. In both cases this is exact only for a model that could fit the true odds. In log-odds it is just a shift by $\ln \beta$, so it is Platt scaling with $a = 1$ and a shift that you know in advance.

The same idea helps when the base rate changes. If only the share of positives moved, and positives and negatives each still look the same, multiply the odds by (new base odds)/(old base odds). That "if" is a strong one. When a crisis changes *who* buys, no single factor repairs it.

## 6. Build it

The check is short. Later lessons import `brier` and `reliability_table`:

```python
def reliability_table(y, p, bins=10):
    y, p = np.asarray(y, float), np.asarray(p, float)
    which = np.minimum((p * bins).astype(int), bins - 1)          # p = 1 belongs to the last bin
    return [(float(p[which == b].mean()), float(y[which == b].mean()), int((which == b).sum()))
            for b in np.unique(which)]
```

And the core of isotonic regression:

```python
blocks = []                                                   # [share, rows, how many values]
for share, n in zip(shares, rows):
    blocks.append([share, n, 1])
    while len(blocks) > 1 and blocks[-2][0] >= blocks[-1][0]:
        share_b, n_b, k_b = blocks.pop()
        share_a, n_a, k_a = blocks.pop()
        blocks.append([(share_a * n_a + share_b * n_b) / (n_a + n_b), n_a + n_b, k_a + k_b])
```

It is a `while` and not an `if`, because a merged block can be lower than the block *before* it, and then those two must merge as well.

One detail matters for forests. They can say exactly 0 or 1, and the log-odds of those are infinite. `log_odds` first moves them to 0.0001 and 0.9999. The file's `check()` compares all three repairs with scikit-learn on made-up data.

### At work

```python
from sklearn.calibration import CalibratedClassifierCV
from sklearn.frozen import FrozenEstimator

repaired = CalibratedClassifierCV(FrozenEstimator(model), method="sigmoid")   # or "isotonic", "temperature"
repaired.fit(X_calibration, y_calibration)
```

`FrozenEstimator` says that the model is already trained and must stay as it is. You must make sure yourself that the calibration rows are new. Without it, the class trains the model again on five folds and calibrates each copy on the part left out. That uses the data well, but the folds are not in time order. The option `"temperature"` needs version 1.8 or later.

## 7. The lab: repair on the past, test on the future

**Data.** Bank Marketing, with the columns of lesson 4.11 and without `duration`. The rows are in time order.

**Split.** The first 60% train the model. The last 20% are the "later" rows. The 20% between them are cut at random into two halves: one to fit the repair, and one to test it on the *same period*.

This gives two tests. The same-period half asks: does the repair work at all? The later rows ask: does it survive when the world moves on?

**Compared.** Three models: plain logistic regression, logistic regression with balanced weights, and a random forest. Each one raw, and with the three repairs. The weighted model also gets the formula from section 5.

**Score.** Brier score, with a paired 95% range against the raw model over blocks of neighbouring rows. Beside it: the average prediction, the calibration error with its luck level, the AUC, and the Brier score of a constant.

> Run it yourself: `python code/calibration_lab.py data/bank-additional-full.csv`

**Begin with the average prediction against the real share.** It is the simplest check, and it finds the largest problems. For the weighted model, theory says that the raw average is far too high, and that both the formula and Platt bring it down.

**Then the same period:**

- **A repair lowers the Brier score, and the range is clear of zero.** It works. If the AUC did not move, all of the gain is calibration.
- **The range includes zero, and the raw error is below its luck level.** There was nothing to repair. This may well be the plain logistic model. Leave it alone.
- **Isotonic is worse than Platt.** Suspect too few positives in the fitting half.

**Then the later rows:**

- **The gain is still there.** Good, for this stretch of time.
- **The average prediction is far from the real share again.** The base rate moved. The repair learned the old one. No method in this lesson can prevent that, because the information was not in the data.
- **A repaired model is worse than the raw one.** Possible, if the repair fitted a period that was unlike what came after. Then fit it on more recent rows, and refit it often.

Our main comparison, chosen in advance, is Platt against raw for the forest, on the same period.

## 8. Where it breaks

**1. Right on average, wrong for a group.** A model says 0.3 to 100 people in the north and 100 in the south. In the north 20 leave, in the south 40. Overall that is 60 of 200, exactly 0.3. The reliability table is perfect, and the model is wrong for everyone. Make the table again for each group that matters. The lab does it for the two contact types. A repair on $p$ alone cannot fix this, since both groups have the same $p$. The model needs the region as a feature.

**2. Isotonic with few rows.** It can say exactly 0 or 1. If a threshold formula or log loss uses that number, one surprise is very expensive.

**3. A repair that hides a broken model.** Calibration cannot add knowledge. A model with an AUC of 0.5 can be repaired into a perfect constant. Check the ranking first.

**4. Calibrated once.** A repair ages like a model. Compare the average prediction with the real share each month, as soon as the true labels arrive. Lesson 10.25 (Is it still right?) builds on this.

## Exercises

**1. By hand.** Four people get 0.9, and 3 are positive. Six people get 0.1, and none is. Work out the Brier score and the calibration error. (Answer: $3 \times 0.01 + 0.81 + 6 \times 0.01 = 0.90$, so Brier is 0.09. The gaps are 0.15 and 0.1, so the error is $0.4 \times 0.15 + 0.6 \times 0.1 = 0.12$.)

**2. By hand.** A model was trained with 1 of every 20 negatives. It says 0.8. What is the true probability? (Answer: $\beta = 0.05$, so $0.04/(0.04 + 0.2) = 0.167$.)

**3. By hand.** Run pool adjacent violators on the labels 1, 0, 0, 1, sorted by score. (Answer: 1 and 0 merge into 0.5. The next 0 is lower, so all three merge into 1/3. Then 1. The result is 1/3, 1/3, 1/3, 1.)

**4. Explain.** You multiply every probability by 0.5. What happens to the AUC, the Brier score and the best threshold from a search? (Answer: the AUC stays, because the order stays. The Brier score changes, and gets worse if the model was calibrated. The threshold found by a search is also halved, so the decisions stay the same.)

**5. Harder.** Change `reliability_table` so that each bin holds the same number of rows. When is that better? (Answer: for a rare class, where nearly all predictions fall in the first equal-width bin and one row of the table hides everything.)

## Check yourself

<details>
<summary>When do you not need calibration?</summary>

When only the order matters, for example when you always call the top 100. Also when the threshold was searched on validation data and nothing else uses the number.
</details>

<details>
<summary>Model X has a lower Brier score than Y. Is X better calibrated?</summary>

Not necessarily. It may separate people better and still be further from the diagonal. Look at both reliability tables.
</details>

<details>
<summary>The calibration error is 0.03. Is that good?</summary>

You cannot say yet. Compare it with the error a perfect model would show by luck, with the same predictions and the same number of rows.
</details>

## Summary

- Calibrated means: of the people who get 0.3, three in ten are positive. AUC cannot see it.
- The Brier score rewards the truth, and also good separation. Compare it with a constant.
- Platt learns a slope and a shift, temperature only a slope, isotonic a whole staircase. Fit them on rows the model has not seen.
- Undersampling and class weights multiply the odds. One formula undoes it.
- A repair holds for the period and the groups it was fitted on. Check it on later rows, and for each group.

**Next: [4.13 Project 1: Who Should We Call?](13-project-who-to-call.md)** You can now trust the number. A bank has the label, the costs and a phone, and asks you who to call.

## Further reading

- Niculescu-Mizil and Caruana, [*Predicting Good Probabilities With Supervised Learning*](https://www.cs.cornell.edu/~alexn/papers/calibration.icml05.crc.rev3.pdf) (2005). Which models are off, in which direction, and how much data a repair needs.
- Guo et al., [*On Calibration of Modern Neural Networks*](https://arxiv.org/abs/1706.04599) (2017). Temperature scaling.
- scikit-learn, [*Probability calibration*](https://scikit-learn.org/stable/modules/calibration.html).
