# 4.6 Preparing Features

A model does arithmetic. It cannot multiply "Lahore" by a weight, and it cannot add a missing value. So every table has to be turned into numbers first. Each choice you make here tells the model something about the world, and some of those statements are false.

By the end you will be able to:

- say which models need scaling, and show why the others do not
- turn categories into numbers without inventing an order
- treat a missing value as information, not only as a hole
- use target encoding on a column with many categories without leaking the answer
- put all of it in one pipeline that is fitted on training rows only

**You need:** [4.3 Splits and leakage](03-splits-and-leakage.md) and [4.5 Logistic regression](05-logistic-regression.md). **Time:** about 2.5 hours with the lab.

The code is in [`code/features_lab.py`](../code/features_lab.py). The data for the lab is [Bank Marketing](https://archive.ics.uci.edu/dataset/222/bank+marketing) from UCI (licence CC BY 4.0, page checked 2026-12-23): 41,188 phone calls by a bank, in date order, each with the answer to "did the customer say yes?". Put `bank-additional-full.csv` in `data/`.

## 1. The problem: a city is not an amount

A shop has customers in three cities. As an example, say 20% of the customers in city A buy again, 60% in B and 10% in C, with equally many customers in each. We want to predict that rate from the city.

The quick way is to number the cities: A = 1, B = 2, C = 3. Now fit a straight line, as in [lesson 4.4](04-linear-regression.md). The mean of the codes is 2 and the mean of the rates is 0.3, so:

$$
\text{slope} = \frac{(-1)(0.2 - 0.3) + 0\,(0.6-0.3) + (1)(0.1 - 0.3)}{(-1)^2 + 0^2 + 1^2} = \frac{0.1 - 0.2}{2} = -0.05
$$

The predictions are 0.35, 0.30 and 0.25. City B, by far the best, is predicted as average.

Now a colleague numbers them differently: C = 1, A = 2, B = 3. The slope becomes $(0.6 - 0.1)/2 = 0.25$ and the predictions are 0.05 for C, 0.30 for A and 0.55 for B. Same customers, same model.

In the first numbering, the code 3 told the line that C is "three times A" and that B lies exactly between them. We never meant to say that.

**Every way of preparing a column is a claim.**

## 2. Categories: one column each

The honest way to say "these are just names" is **one-hot encoding**: one new column per category, holding 1 if the row is in that category and 0 if not. City B becomes (0, 1, 0).

The model now has a separate weight for each city, so it can predict 0.2, 0.6 and 0.1 exactly.

**The columns are redundant.** They always add up to 1, which is what the intercept column is too. Add 5 to the intercept, take 5 off each city weight, and the predictions are the same. With a penalty on the weights (lesson [4.7](07-overfitting-and-regularization.md)) this is harmless, because the penalty picks one set. Without a penalty, drop one column. The dropped city becomes the reference, and each weight then means "compared with that city".

**A new category will arrive.** One day a customer from city Z appears. By default scikit-learn stops with an error. With `handle_unknown="ignore"`, all three columns become 0. That is reasonable when no column was dropped. But if you dropped city A, then all zeros already means "city A", and every unknown city is treated as A. scikit-learn prints a warning, but it still makes the prediction. Use one of the two, not both.

**Rare categories give shaky weights.** `min_frequency=50` puts all categories with fewer than 50 rows in one shared column.

### When the order is real

Sizes small, medium, large do have an order. Then 1, 2, 3 is a fair start. But it still claims that both steps are equally big. If you are not sure, use one-hot. If you do use codes, write the order out yourself, because `OrdinalEncoder` sorts text alphabetically and puts "large" before "small".

### When the order is a circle

Month 12 and month 1 are neighbours, but as numbers they are 11 apart. One-hot solves that with 12 columns. The other way is to place the months on a circle with two columns, $\sin(2\pi m/12)$ and $\cos(2\pi m/12)$. All neighbouring months are then equally far apart. For a linear model, the pair makes a strong claim: the year is one smooth wave with one peak.

## 3. Scaling: who needs it, and why

Take three people. Who is most like P?

| | Age | Income |
|---|---|---|
| P | 30 | 50,000 |
| Q | 70 | 50,500 |
| R | 31 | 51,000 |

A method such as k-nearest neighbours (next lesson) uses the plain distance:

- P to Q: $\sqrt{40^2 + 500^2} = 501.6$
- P to R: $\sqrt{1^2 + 1{,}000^2} = 1{,}000.0$

Q wins, although Q is 40 years older. Income decides everything, only because its numbers are larger. With income in thousands, R would have won. The unit made the decision.

**Standardising** removes the unit. From each column, subtract the mean and divide by the standard deviation:

$$
z = \frac{x - \text{mean}}{\text{sd}}
$$

Say the standard deviations are 10 years and 20,000. The means cancel in a distance, so P to Q becomes $\sqrt{4^2 + 0.025^2} = 4.00$ and P to R becomes $\sqrt{0.1^2 + 0.05^2} = 0.11$. Now R is nearest. This too is a claim: one standard deviation of age matters as much as one of income.

Which models care? Ask: **if I multiply a column by 1,000, does the prediction change?**

| Model | Changes? | Why |
|---|---|---|
| Linear regression, no penalty | no | the weight becomes 1,000 times smaller, and $wx$ stays the same |
| Ridge, lasso, logistic with a penalty | yes | the penalty looks at the size of $w$, and a column of small numbers needs a large one |
| k-nearest neighbours, k-means | yes | the distance is dominated by the large column |
| Trees, forests, boosting | no | the question "income > 50,000?" becomes "income > 50,000,000?" and splits the same rows |

Unequal scales also make gradient descent slow, even where the final answer would be the same: see lesson 2.8 (Gradient descent and the learning rate).

### One extreme value spoils it

Standardising does not handle outliers. Take 1, 2, 3, 4, 100. The mean is 22. The squared deviations add up to 441 + 400 + 361 + 324 + 6,084 = 7,610, so the standard deviation is $\sqrt{7610/5} = 39.0$. The scaled values are

$$
-0.54,\; -0.51,\; -0.49,\; -0.46,\; 2.00
$$

The four normal values are squeezed into a strip 0.08 wide.

`RobustScaler` uses the median (3) and the distance between the quarter points (4 - 2 = 2) instead. That gives -1, -0.5, 0, 0.5 and 48.5. The outlier is still there, so first find out whether 100 is a typing mistake or a very good customer.

## 4. A missing value is information

Most scikit-learn models stop when they meet an empty cell. The usual repair is to fill in the median of the training rows. But that hides something. In our bank data, "no previous contact" is not an accident. It describes the customer. So we add a second column, a **missing flag**, with 1 where the value was missing.

With both columns, a linear model computes, for a row with a missing value,

$$
w \cdot \text{median} + v \cdot 1
$$

where $v$ is the weight of the flag. Nothing else uses $v$, so the model can set it to make this sum right for the missing rows. So with a flag and no penalty, **it no longer matters what you fill in.** Fill in 0 in place of the median, and $v$ moves to make up for it. Without the flag, the fill value is a claim: "the missing ones are like the person in the middle".

### A number that means "none"

Many files mark a missing value with a strange number. In `bank-additional-full.csv`, the column `pdays` is the number of days since the customer was last contacted in an earlier campaign, and [999 means that there was no earlier contact](https://search.r-project.org/CRAN/refmans/nlpred/html/bank.html) (checked 2026-12-23). No tool will warn you.

What does a linear model do with it? It has one weight for two jobs. Say it learns -0.005 per day (an example value). Twelve days then change the log-odds by $12 \times 0.005 = 0.06$. For the people who were never contacted, it takes off $999 \times 0.005 = 5$, which multiplies their odds by $e^{-5} = 0.007$. Any weight that describes the days is absurd for the 999s.

The description is not the whole truth either. In [a public copy of the file](https://huggingface.co/datasets/cestwc/bank-marketing-additional), 4,110 rows have 999 although `previous` counts at least one earlier contact (counted 2026-12-23). So read 999 as "number of days not known".

The repair takes two steps: turn 999 into a real missing value, then fill it and add the flag. Always look at the smallest and largest values of every number column.

The bank's text columns use the word `unknown`. Keep it as its own category. One-hot encoding then does the job of the flag.

**A warning.** A flag can leak. If the field "reason for leaving" is filled in only after a customer has left, then "it is not empty" *is* the answer. Ask the question from lesson 4.3 for the flag too: would I have known, at the moment of the decision, that this was missing?

## 5. Making better columns

Sometimes you know something true about the problem, and you can hand it to the model.

**Logs, when ratios matter.** Going from an income of 30,000 to 60,000 changes more than going from 500,000 to 530,000, although both add 30,000. After taking the log, each doubling adds the same amount, $\ln 2 = 0.693$. Use it for positive values with a long tail, such as incomes and prices. With zeros, `log1p` computes $\ln(1 + x)$.

**Ratios.** A debt of 5,000 is a quarter of an income of 20,000 and a twentieth of an income of 100,000. No sum of a debt term and an income term behaves like that division for all rows. If the ratio matters, compute it.

**Dates.** A raw date is only a growing number. Split it into parts that come back, such as weekday and month, and into time since an event that had already happened.

**Products.** "A discount helps, but only new customers" needs a column `discount x new` in a linear model. Trees can find such combinations themselves, as [lesson 4.9](09-trees-and-forests.md) shows.

Each of these is a guess. Keep it if the validation score gets better by more than luck ([lesson 4.8](08-cross-validation.md)).

## 6. Too many categories: target encoding

A column with 5,000 postcodes becomes 5,000 columns, most of them with a handful of ones.

**Target encoding** uses one column instead. It replaces each category by the average label of its training rows. The claim: everything that matters about a postcode is its average.

In a small category, one customer who bought gives an average of 100%, and nobody believes that. So we mix in the overall average. Pretend that each category has $m$ extra rows that behave like everybody else:

$$
\text{encoding} = \frac{\text{sum of labels} + m \times \text{overall}}{\text{rows} + m}
$$

This is called **smoothing**. With many real rows, the $m$ pretend rows hardly count.

**By hand, with $m = 2$.** City A has labels 1, 1, 0. City B has 0, 0. City C has 1. Overall, 3 of 6 are positive, so 0.5.

| City | Plain average | Smoothed |
|---|---|---|
| A | 0.667 | (2 + 2 x 0.5) / (3 + 2) = 3/5 = **0.6** |
| B | 0 | (0 + 1) / (2 + 2) = 1/4 = **0.25** |
| C | 1 | (1 + 1) / (1 + 2) = 2/3 = **0.667** |

### The leak inside it

Look at C again. Its only row was positive, and that made the encoding high. Now this number becomes a *feature* for that same row. The model is looking at a blurred copy of the answer.

How strong is the copy? Changing a row's own label from 0 to 1 raises the encoding by

$$
\frac{1}{\text{rows} + m}
$$

(leaving aside its tiny effect on the overall average). For city A that is $1/5 = 0.2$. For a category with 3,000 rows it is about 0.0003. **So the leak lives in the small categories.** Even a column of random codes, with three rows each, will look useful on the training rows.

The model learns to trust that column. On new rows, the encoding cannot contain their labels, so the trust is misplaced and the predictions get worse.

### Leave the row out

The repair: when you compute the encoding for a row, do not use that row. For C nothing is left, so it gets the overall average of the other five rows, $2/5 = 0.4$. Its answer is no longer visible.

That sounds finished, but do the same for city A:

- for a row with label 1, the rest of A is 1 and 0: $(1 + 2 \times 0.4)/(2 + 2) = 0.45$
- for the row with label 0, the rest of A is 1 and 1: $(2 + 2 \times 0.6)/(2 + 2) = 0.80$

Within A, the positive rows now have the *lower* value. The label still shines through, upside down.

What works better is leaving out a whole block. Split the training rows into five folds. The rows in fold 1 get encodings learned from folds 2 to 5, and so on. All rows of one category in the same fold then share one value, so the value cannot tell them apart. This is called **cross-fitting**. New rows use a table learned from all training rows.

scikit-learn's `TargetEncoder` does this. `fit_transform(X, y)` gives the training rows their cross-fitted values. `fit(X, y).transform(X)` gives each row a value that contains its own label. [The documentation](https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.TargetEncoder.html) says that the two are not equal. Inside a `Pipeline`, the right one is called for you.

## 7. Build it

Here is target encoding from scratch. (`one_hot` is in the script too.)

```python
def smoothed_means(categories, y, weight):
    """Target encoding table: {category: (sum of labels + weight * overall) / (rows + weight)}."""
    categories, y = np.asarray(categories), np.asarray(y, dtype=float)
    overall = y.mean()
    names, code = np.unique(categories, return_inverse=True)
    totals, rows = np.bincount(code, weights=y), np.bincount(code)
    return dict(zip(names.tolist(), (totals + weight * overall) / (rows + weight))), overall


def encode_in_folds(categories, y, weight, folds):
    """Each row gets a value learned without its own fold."""
    categories, y = np.asarray(categories), np.asarray(y, dtype=float)
    out = np.empty(len(y))
    for fit_rows, fill_rows in folds:
        table, overall = smoothed_means(categories[fit_rows], y[fit_rows], weight)
        out[fill_rows] = [table.get(c, overall) for c in categories[fill_rows]]
    return out
```

`np.unique` gives the sorted names and, for each row, the position of its name. `np.bincount` then adds up the labels per position. `table.get(c, overall)` handles a category that was not in the training part: it gets the overall average.

Without the data file, the script puts our table next to the one from `TargetEncoder(smooth=2.0)`. They should agree with each other and with the table above.

> Run it yourself: `python code/features_lab.py`

## 8. One object for all of it

Every number learned on the way (medians, means, category lists, encodings) must come from training rows only. So we put the preparation and the model in one object.

```python
def make_preprocessor(numeric, categorical):
    """Unfitted transformer: median fill with a missing flag, scaling, one-hot with unknowns ignored."""
    numbers = Pipeline([("fill", SimpleImputer(strategy="median", add_indicator=True)),
                        ("scale", StandardScaler())])
    names = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    return ColumnTransformer([("num", numbers, numeric), ("cat", names, categorical)])


model = Pipeline([("prep", make_preprocessor(["age"], ["job"])), ("model", LogisticRegression())])
```

`ColumnTransformer` sends each list of columns through its own branch and joins the results. `model.fit(X_train, y_train)` learns the medians, the scales, the categories and the weights, all from the training rows. `model.predict_proba(X_new)` only applies them. When you save the model, the preparation is saved with it.

We use this function again in the projects. Its quiet choices:

- **Columns you do not name are dropped.** Check the result with `get_feature_names_out()`.
- **`add_indicator=True` only makes flags for columns that had a missing value in training.** If the first gap appears in live data, it is filled and nobody is told.
- **`sparse_output=False` gives an ordinary table.** Some models, such as the boosting model in [lesson 4.10](10-gradient-boosting.md), do not accept a sparse one. With thousands of categories, this needs a lot of memory.

## 9. The lab: what does each choice cost?

**The data.** All rows of `bank-additional-full.csv`, without `duration`, because the length of a call is only known after the call. We add two columns with many categories:

- `profile`: job, education, marital status and weekday joined together. It could hold a real pattern, and it has many combinations.
- `noise_code`: random codes, about three rows each. It holds nothing at all.

**The methods.**

| Method | What it does |
|---|---|
| base rate | the share of yes in training, for everybody |
| codes | alphabetical numbers for all categories |
| one-hot | `make_preprocessor`, without the two extra columns |
| target in folds | one-hot, plus the two extra columns, cross-fitted by `TargetEncoder` |
| own label in table | the same, but each training row's encoding contains its own label |
| test labels in table | the same, but the table was made from **all** rows, test included |

**Keeping it honest.** The first 80% of the calls are for training and the last 20% for testing, in date order. The score is the log loss from lesson 4.5 on the test rows. For each method, we take the difference from one-hot *row by row*, and `paired_range` gives a 95% range for the mean difference. It resamples blocks of 200 neighbouring calls, because calls from the same days are alike. Lesson [4.8](08-cross-validation.md) builds that function.

> Run it yourself: `python code/features_lab.py --bank data/bank-additional-full.csv`

**How to read it.**

- **First look at the two shares of yes.** If they are very different, every method has a handicap, because it learned the old share. Compare the methods with each other.
- **codes against one-hot.** A range above zero means that the invented order did damage. If the range includes zero, then on this data the order did not matter much. That is luck, as the cities showed.
- **target in folds against one-hot.** Below zero: the profiles hold something that the separate columns miss. Including zero: the extra columns earned nothing, so leave them out.
- **own label in table.** Compare it with "target in folds". If it is worse, you see the price of misplaced trust.
- **test labels in table.** This is the dangerous one. If it beats the rest, remember that one of its extra columns is pure noise. The score is good because each test row's own answer is in its encoding.

The last two fail differently. One gives you a poor model and a true score. The other gives you a false score, and you only find out after launch.

## 10. Where it breaks

**A category changes its meaning.** The encoding is a memory of the past. A shop code stays the same while the shop moves to a busy street. The model keeps applying the old average, and no error is raised. Before you trust such a column, compare its average label per category in an early and a late part of your data.

**Many unknowns at once.** `handle_unknown="ignore"` keeps the service running when one new city appears. It also hides it when a supplier renames all the cities, and every row turns to zeros. Count unknown categories in live data and raise an alarm when the share jumps.

**Time inside target encoding.** Shuffled folds let a row be encoded with labels from later rows. When the average per category moves over time, use only rows from before the moment of prediction.

## Exercises

**1. By hand.** Using the cities in section 6, work out the smoothed encoding of A, B and C with $m = 6$. (Answer: A = (2 + 3)/9 = 0.556, B = (0 + 3)/8 = 0.375, C = (1 + 3)/7 = 0.571. All of them move towards 0.5.)

**2. By hand.** A column holds 2, 4, 4, 6, and 6 values are missing. What are the median and the mean of the known values? What does the standard deviation become after filling all gaps with the median? (Answer: both are 4. The known values have a standard deviation of $\sqrt{8/4} = 1.41$. After filling, it is $\sqrt{8/10} = 0.89$.)

**3. Harder, in code.** Set `weight` and `smooth` to 0, 2, 20 and 200 in the lab, for the row "own label in table" and for "target in folds". Before you run it, say which of the two should react more, and why. (Answer: the first. Its leak is 1/(rows + m) per row, so a larger $m$ shrinks it directly. Choose the final value on validation rows, not on the test rows.)

## Check yourself

<details>
<summary>Why can a tree use an unscaled column without harm?</summary>

A tree only asks whether a value is above a limit. Multiplying the column moves the limit too, and the same rows go left and right.
</details>

<details>
<summary>What goes wrong if you drop the first category and also ignore unknown ones?</summary>

All zeros then has two meanings: the dropped category, and "never seen". Every unknown category is treated as the dropped one. You get a warning, which is easy to miss in a log, and the prediction is made anyway.
</details>

<details>
<summary>You fitted the scaler on all rows and then ran cross-validation. What is wrong?</summary>

Each fold's validation rows helped to set the mean and the standard deviation. For scaling the effect may be small. For target encoding it can be large. Put every step in the pipeline.
</details>

## Summary

- Each way of preparing a column makes a claim. Codes claim an order and equal steps. One-hot does not.
- Scale for models that use distances or penalties. Trees and unpenalised linear models give the same predictions without it. Scaling does not repair outliers.
- Add a flag when you fill a gap, and look for numbers such as 999 that mean "none".
- Target encoding turns many categories into one column. A row's own label must never be in its own encoding.
- Put every step in one pipeline, fitted on training rows only.

**Next: [4.7 Too Simple, Too Flexible](07-overfitting-and-regularization.md).** We now have many columns. What happens when a model has more freedom than the data can support?

## Further reading

- scikit-learn, [Preprocessing data](https://scikit-learn.org/stable/modules/preprocessing.html). Read the parts on data with outliers and on the target encoder. These pages describe version 1.10. Our code is written for 1.8. There, `LogisticRegression` uses `C`. From 1.10 on, `alpha` (equal to 1/C) replaces it, and `TargetEncoder` takes a shuffled splitter in place of `random_state`.
- scikit-learn, [Pipelines and composite estimators](https://scikit-learn.org/stable/modules/compose.html).
