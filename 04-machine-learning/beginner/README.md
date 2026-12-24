<p align="center">
  <img width="100%" src="../images/banner.svg" alt="Machine Learning cover">
</p>

<h1 align="center">4. Machine Learning: Beginner</h1>

<p align="center">From ten parcels on paper to a list of people to call, with its worth in money.</p>

<p align="center">
  <a href="#lessons">Lessons</a> · <a href="#check">Check yourself</a> · <a href="../README.md">The whole course</a> · <a href="../../README.md">All courses</a>
</p>

| | |
| --- | --- |
| Start here | [4.1 The Job: From a Question to a Decision](01-the-job.md) |
| Size | 13 lessons, 1 of them a project. About 27 hours for the lessons and 1 day for the project |
| Before you start | Python with NumPy, up to lesson [1.12](../../01-python-software-engineering/beginner/12-broadcasting.md). Pandas and some maths a little later, see below |
| Tools used | scikit-learn, NumPy, pandas, SciPy |
| Install | [Set up once](../README.md#setup) |
| Next level | [Intermediate](../intermediate/README.md) |

## Who this is for

You write small Python programs, and you have never trained a model, or you trained one and did not know whether to believe it. This level is the same for future data scientists and future ML engineers.

**Start here if you can** write a function, work with a NumPy array, and say what an average hides.

If you already test models on rows they have not seen and choose a threshold from costs, look at the check on the [Intermediate page](../intermediate/README.md#check). You may be able to start there.

**You need a little more before these lessons:**

| Before lesson | Do this first |
| --- | --- |
| 4.2 | [2.5 Derivatives](../../02-maths-for-ml/beginner/05-derivatives.md) |
| 4.3 | pandas: lessons [3.8](../../03-data-engineering/beginner/08-dataframes.md), [3.9](../../03-data-engineering/beginner/09-look-then-clean.md), [3.10](../../03-data-engineering/beginner/10-group-merge-reshape.md) and [3.11](../../03-data-engineering/beginner/11-dates-and-time-series.md) |
| 4.5 | [2.6 The Chain Rule, Exp, Log and Sigmoid](../../02-maths-for-ml/beginner/06-chain-rule-exp-log.md) and [2.13 Maximum Likelihood](../../02-maths-for-ml/beginner/13-maximum-likelihood.md) |
| 4.8 | [2.14 Confidence Intervals and the Bootstrap](../../02-maths-for-ml/beginner/14-confidence-intervals.md) |
| 4.9 | [2.11 Expectation, Variance and Covariance](../../02-maths-for-ml/beginner/11-expectation-and-variance.md) |
| 4.10 | [2.8 Gradient Descent and the Learning Rate](../../02-maths-for-ml/beginner/08-gradient-descent.md) |

<a id="lessons"></a>
## Lessons

- 4.1 [The Job: From a Question to a Decision](01-the-job.md). Ten parcels, one rule found by hand, and a decision with a price. *1 hour*
- 4.2 [What a Model Has to Beat](02-what-a-model-has-to-beat.md). Why a single number on a sticky note is hard to beat, and which number to choose. *2 hours*
- 4.3 [Splits and Leakage](03-splits-and-leakage.md). Set rows aside so that no answer gets through, and find columns that know the future. *2 hours*
- 4.4 [Linear Regression](04-linear-regression.md). Fit a line by hand, read its weights, and see where it breaks. *2 hours*
- 4.5 [Logistic Regression](05-logistic-regression.md). Yes or no questions: log-odds, log loss, and weights you can put into words. *2 hours*
- 4.6 [Preparing Features](06-preparing-features.md). Empty cells, categories, scales and dates, prepared without cheating. *2.5 hours*
- 4.7 [Too Simple, Too Flexible](07-overfitting-and-regularization.md). Why a perfect training score proves nothing, and how a penalty helps. *2.5 hours*
- 4.8 [Cross-Validation and Tuning](08-cross-validation.md). Use every row for checking, compare two models with a range, and tune without fooling yourself. *2.5 hours*
- 4.9 [Trees and Forests: Models That Ask Questions](09-trees-and-forests.md). Models that ask questions, and why many shaky trees make one steady forest. *3 hours*
- 4.10 [Gradient Boosting: Fit What Is Left](10-gradient-boosting.md). Each new tree repairs what the others left over. *3 hours*
- 4.11 [Scores, Thresholds and Rare Classes](11-scores-thresholds-rare-classes.md). Precision, recall and AUC by hand, and the best cut from two prices. *2 hours*
- 4.12 [Can You Trust the Probability?](12-calibration.md) Check that 0.3 means 3 in 10, and repair it if not. *2 hours*
- 4.13 **[Project 1: Who Should We Call?](13-project-who-to-call.md)** A bank, a phone and little time: a model against three plans without one, in money. *1 day*

The times include the lab. Parts marked **optional** are proofs and extras. Skip them on a first reading. Nothing later in this level needs them. Links to lessons 4.14 and higher lead to the next levels, and you can leave them for later.

<a id="check"></a>
## Are you ready to start?

Answer in your head, then open the answer. Questions 1 to 4 matter now. Questions 5 to 10 matter from the lesson that is named.

<details>
<summary>1. What does <code>[r["km"] for r in rows if r["late"]]</code> give?</summary>

A list with the distance of each row that was late. Gap: lesson [1.5](../../01-python-software-engineering/beginner/05-collections.md).
</details>

<details>
<summary>2. What is the difference between <code>print</code> and <code>return</code> in a function?</summary>

`return` gives a value back to the caller. `print` only shows it on the screen. Gap: lesson [1.6](../../01-python-software-engineering/beginner/06-functions-and-modules.md).
</details>

<details>
<summary>3. <code>x = np.array([2, 4, 9])</code>. What is <code>x - x.mean()</code>?</summary>

The mean is 5, so the array is -3, -1, 4. Gap: lesson [1.11](../../01-python-software-engineering/beginner/11-numpy-arrays.md).
</details>

<details>
<summary>4. <code>X</code> has 100 rows and 3 columns. What does <code>X - X.mean(axis=0)</code> do?</summary>

It takes the mean of each column away from that column. The result has 100 rows and 3 columns again. Gap: lesson [1.12](../../01-python-software-engineering/beginner/12-broadcasting.md).
</details>

<details>
<summary>5. (From lesson 4.2.) What is the slope of (x - 3)² at x = 5, and where is it zero?</summary>

The slope is 2(x - 3), so 4 at x = 5. It is zero at x = 3, at the bottom of the curve. Gap: lesson [2.5](../../02-maths-for-ml/beginner/05-derivatives.md).
</details>

<details>
<summary>6. (From lesson 4.3.) How do you get the mean price per city from a DataFrame?</summary>

`df.groupby("city")["price"].mean()`. Gap: lesson [3.10](../../03-data-engineering/beginner/10-group-merge-reshape.md).
</details>

<details>
<summary>7. (From lesson 4.5.) What are e⁰ and ln(e²)?</summary>

1 and 2. The logarithm undoes the exponential. Gap: lesson [2.6](../../02-maths-for-ml/beginner/06-chain-rule-exp-log.md).
</details>

<details>
<summary>8. (From lesson 4.5.) A bent coin shows heads 7 times in 10. Which chance of heads makes this result most likely?</summary>

0.7. Choosing the value that makes the data most likely is called maximum likelihood. Gap: lesson [2.13](../../02-maths-for-ml/beginner/13-maximum-likelihood.md).
</details>

<details>
<summary>9. (From lesson 4.8.) The 95% range for "new minus old" goes from -1 to 4. Is the new one better?</summary>

You cannot say. Zero lies inside the range, so no difference at all is still possible. Gap: lesson [2.14](../../02-maths-for-ml/beginner/14-confidence-intervals.md).
</details>

<details>
<summary>10. (From lesson 4.9.) Which list has the larger variance: 4, 5, 6 or 1, 5, 9?</summary>

The second. Both have the mean 5, and its values lie farther away from it. Gap: lesson [2.11](../../02-maths-for-ml/beginner/11-expectation-and-variance.md).
</details>

## What you can do at the end

- say which simple method a model has to beat, and measure both on the same rows
- split a table so that no answer slips into the training rows, and find a column that knows the future
- train a line, a logistic regression, a forest and a boosted model, and say when the simple one is enough
- prepare empty cells, categories and dates without cheating
- compare two models with a range, and not with one lucky split
- turn a probability into a decision with two prices, and check that the probability is honest
- write one page for a manager: what to do, what it earns, how sure you are

You will have one project to show: a list of people to call, tested against three plans without a model.

## What this level does not make you ready for

- **Most jobs with the title.** We read 276 job adverts for data scientists, ML engineers and applied scientists on 24 December 2026. Only 13 were for juniors, and all of them were internships or early-career programmes. 54 had no word such as Senior or Staff in the title. 39 of those gave a number of years, and the middle value was 3.
- **Work without a finished table.** Here you always get the rows and the label. At work you build them yourself. That is the first lesson of [Intermediate](../intermediate/README.md).
- **Saying what causes what.** You can predict who leaves. Whether a voucher keeps them is another question, also in Intermediate.

It does help with internships and trainee roles, with work as an analyst, and with predictions inside a job that you already have. It is also enough machine learning to start [Deep Learning, Vision and Reinforcement Learning](../../05-deep-learning-vision-rl/README.md).
