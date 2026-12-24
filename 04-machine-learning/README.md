<p align="center">
  <img width="100%" src="images/banner.svg" alt="Machine Learning cover">
</p>

<h1 align="center">4. Machine Learning</h1>

<p align="center">Three levels, from your first honest model to decisions that you can defend.</p>

<p align="center">
  <a href="#levels">Choose a level</a> · <a href="#lessons">Lessons</a> · <a href="../README.md">All courses</a> · <a href="../docs/faq.md">FAQ</a>
</p>

| | |
| --- | --- |
| Start here | [Choose a level](#levels) |
| Size | 41 lessons in 3 levels, 4 of them projects |
| Level | Beginner, Intermediate, Advanced |
| Before you start | Beginner needs Python with NumPy, a little pandas and some maths. The page of each level says what it needs |
| Tools used | scikit-learn, pandas, statsmodels, SciPy, NumPy |
| Code | [code/](code/) |

This course is about tables, forecasts and tests: who will cancel, how much will be sold, did the change help. Two jobs do this work. A **data scientist** finds out what is true and what to do about it. A **machine learning engineer** (ML engineer) makes sure that a model runs every day and stays right. In a small team one person does both.

Both jobs start in the same place, and they grow in the same way. First you answer a question that somebody else has framed: one table, one model, one honest test. Then you frame it yourself: you decide what a row is, find out why a model fails, and read a live test. As a senior you choose which number decides, answer for causes, and review the work of others.

<a id="levels"></a>
## Choose a level

| | [Beginner](beginner/README.md) | [Intermediate](intermediate/README.md) | [Advanced](advanced/README.md) |
| --- | --- | --- | --- |
| Start here if you can | write Python and group a table in pandas | train a model and test it on rows it has not seen | build the table, repair the model and read an A/B test |
| You learn to | build a model, test it honestly, and give its worth in money | turn a vague question into a table, a forecast or a test | choose the number that decides, and defend the decision |
| Lessons | 4.1 to 4.13 | 4.14 to 4.31 | 4.32 to 4.40 |
| Time | about 27 hours and a 1-day project | about 38 hours and 3 days of projects | about 22 hours and a project of 2 to 3 days |
| At the end | a list of people to call, and what it earns | a load forecast, and a project of your own from raw bookings to a decision | three decisions for one shop, and a defence three months later |

**Not sure?** The page of each level has a short check. Each question names the lesson that closes the gap. You may start at any level, and stop at the end of any level.

**Is this enough for a job?** Beginner alone is not enough for most jobs with the title "Data Scientist" or "Machine Learning Engineer". We read 276 adverts for data scientists, ML engineers and applied scientists on 24 December 2026. 54 had no word such as Senior or Staff in the title. 39 of those gave a number of years, and the middle value was 3. Each page says what its level makes you ready for, and what it does not.

**Where the two jobs part.** This course has the shared part and most of what a data scientist adds: forecasts, tests, causes. For the other half of the ML engineer, go on to [Deep Learning, Vision and Reinforcement Learning](../05-deep-learning-vision-rl/README.md), and to [MLOps](../10-mlops/README.md) for running models. A data scientist also needs the SQL of [Data Engineering](../03-data-engineering/README.md).

## How to take the course

1. Take the check on the page of a level, and start where you miss only a few questions.
2. Read the lessons of a level in order. In Beginner, skip what is marked optional.
3. Do the sums on paper before you read the answer.
4. Run the scripts yourself. A lesson gives the command and says how to read the result.
5. Build the projects. Write the plan before the first run, and open the locked rows once. Put each project in a repository of your own.

<a id="setup"></a>
### Set up once

Make one environment for the whole course. In a terminal, go to the folder `04-machine-learning/` and type:

```bash
uv venv
source .venv/bin/activate        # on Windows: .venv\Scripts\activate
uv pip install numpy pandas scipy scikit-learn statsmodels matplotlib
python code/first_model_lab.py
```

Type the `activate` line again in each new terminal. All commands in the lessons run from this folder. If a lesson uses a data file, it says where to download it. Put it in a folder `data/` here.

A few lessons show one more library in one part, for example `shap` or PyMC. They name it there, and you can read on without it. What an environment is: lesson [1.18](../01-python-software-engineering/beginner/18-packages-and-environments.md).

<a id="lessons"></a>
## Lessons

### [Beginner](beginner/README.md)

- 4.1 [The Job: From a Question to a Decision](beginner/01-the-job.md)
- 4.2 [What a Model Has to Beat](beginner/02-what-a-model-has-to-beat.md)
- 4.3 [Splits and Leakage](beginner/03-splits-and-leakage.md)
- 4.4 [Linear Regression](beginner/04-linear-regression.md)
- 4.5 [Logistic Regression](beginner/05-logistic-regression.md)
- 4.6 [Preparing Features](beginner/06-preparing-features.md)
- 4.7 [Too Simple, Too Flexible](beginner/07-overfitting-and-regularization.md)
- 4.8 [Cross-Validation and Tuning](beginner/08-cross-validation.md)
- 4.9 [Trees and Forests: Models That Ask Questions](beginner/09-trees-and-forests.md)
- 4.10 [Gradient Boosting: Fit What Is Left](beginner/10-gradient-boosting.md)
- 4.11 [Scores, Thresholds and Rare Classes](beginner/11-scores-thresholds-rare-classes.md)
- 4.12 [Can You Trust the Probability?](beginner/12-calibration.md)
- 4.13 **[Project 1: Who Should We Call?](beginner/13-project-who-to-call.md)**

### [Intermediate](intermediate/README.md)

- 4.14 [From a Question to a Training Table](intermediate/14-question-to-training-table.md)
- 4.15 [Where Does the Model Fail?](intermediate/15-where-the-model-fails.md)
- 4.16 [Support Vector Machines and Kernels](intermediate/16-support-vector-machines.md)
- 4.17 [Why Did the Model Say That? Explanations and Fairness](intermediate/17-explanations-and-fairness.md)
- 4.18 [Clustering](intermediate/18-clustering.md)
- 4.19 [Odd Ones Out, and Maps of Data](intermediate/19-odd-ones-and-maps.md)
- 4.20 [Trend, Season and the Naive Forecast](intermediate/20-time-series-basics.md)
- 4.21 [Testing a Forecast](intermediate/21-testing-a-forecast.md)
- 4.22 [Exponential Smoothing](intermediate/22-exponential-smoothing.md)
- 4.23 [ARIMA](intermediate/23-arima.md)
- 4.24 [Forecasting with Boosting](intermediate/24-boosting-for-forecasts.md)
- 4.25 [How Sure Is the Forecast?](intermediate/25-forecast-ranges.md)
- 4.26 **[Project 2: Plan Next Month's Load](intermediate/26-project-load-forecast.md)**
- 4.27 [Predicting Is Not Changing](intermediate/27-predicting-is-not-changing.md)
- 4.28 [Designing an A/B Test](intermediate/28-designing-an-ab-test.md)
- 4.29 [Reading an A/B Test](intermediate/29-reading-an-ab-test.md)
- 4.30 [How A/B Tests Go Wrong](intermediate/30-ab-test-traps.md)
- 4.31 **[Project 3: Which Bookings Will Fall Through?](intermediate/31-project-hotel-bookings.md)**

### [Advanced](advanced/README.md)

- 4.32 [The Number That Decides](advanced/32-the-number-that-decides.md)
- 4.33 [Causes Without an Experiment](advanced/33-causes-without-an-experiment.md)
- 4.34 [Difference in Differences](advanced/34-difference-in-differences.md)
- 4.35 [Who Should Get It?](advanced/35-uplift.md)
- 4.36 [Bayesian Models: Keeping the Whole Belief](advanced/36-bayesian-models.md)
- 4.37 [Bandits: Learn While You Choose](advanced/37-bandits.md)
- 4.38 [Deep Learning for Forecasts](advanced/38-deep-learning-for-forecasts.md)
- 4-NEW-1 [Tables Without Training: TabPFN and Its Family](advanced/NEW-1-tables-without-training.md)
- 4.39 [Reviewing the Work of Others](advanced/39-reviewing-the-work-of-others.md)
- 4.40 **[Final Project: Predict, Forecast, Decide](advanced/40-final-project.md)**
