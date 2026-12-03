# Homework: Module 16, Time Series & Forecasting

One block per lesson. Read the lesson first, then do the task.

## 01. Time Series Fundamentals

Lesson: [01-time-series-fundamentals.md](01-time-series-fundamentals.md)

Take a daily series you have or synthesize one with a weekly pattern (e.g. add a `+15` bump every 7th day to a slow upward trend plus small random noise). Then:

1. Print the lag-1 and lag-7 autocorrelation. Which is larger, and what does that tell you about the dominant pattern?
2. Run `seasonal_decompose` with `period=7` and describe what the trend and seasonal components look like.
3. Run the ADF test, then difference the series once and run it again. Did the p-value drop below 0.05? Write one sentence explaining what differencing did to the trend.

## 02. Classical Methods

Lesson: [02-classical-methods.md](02-classical-methods.md)

Using a daily series with a weekly pattern:

1. Fit a 7-day moving average and record its one-step forecast — this is your baseline.
2. Fit a Holt-Winters `ExponentialSmoothing` with `seasonal_periods=7` and forecast 7 days ahead. Does it capture the weekly shape the moving average flattened?
3. Fit an `ARIMA(1,1,1)` and print `get_forecast(7).conf_int()`. How wide are the intervals, and do they widen as you forecast further out? Explain in one sentence why they should.

## 03. Feature Engineering for Time Series

Lesson: [03-feature-engineering-for-time-series.md](03-feature-engineering-for-time-series.md)

Starting from a daily sales series:

1. Build `lag_1`, `lag_7`, and a **correctly shifted** 7-day rolling mean. Print the first 10 rows and confirm no row's rolling feature includes its own `y`.
2. Deliberately create the *buggy* rolling mean without the `shift(1)`, and compute its correlation with `y` versus the correct version's correlation with `y`. The buggy one will be suspiciously higher — explain why that higher number is a red flag, not good news.
3. Add `dayofweek` and an `is_weekend` flag. Group `y` by `is_weekend` and confirm the pattern the flag is meant to capture actually exists.

## 04. Machine Learning for Forecasting

Lesson: [04-ml-for-forecasting.md](04-ml-for-forecasting.md)

Using your feature table from lesson 03:

1. Do a chronological train/test split and fit a `LGBMRegressor` to predict the next day. Report its test MAE and compare it to the 7-day moving-average baseline from lesson 02. Did the ML model earn its complexity?
2. Implement a 7-day **recursive** forecast and plot it against the actuals. Where along the horizon does the error start to grow, and why?
3. Build a **direct** target with `shift(-3)` and train a model for the 3-step-ahead forecast. Compare its 3-step error to the recursive model's 3-step error. Which strategy won on your series?

## 05. Deep Learning for Time Series

Lesson: [05-deep-learning-for-time-series.md](05-deep-learning-for-time-series.md)

1. Install `neuralforecast`, format a series into its `unique_id`/`ds`/`y` layout, and fit both `NHITS` and `PatchTST` for a 7-day horizon. Compare their test errors to your LightGBM model from lesson 04.
2. Try a zero-shot foundation model (e.g. Chronos via its pipeline) on the *same* series with no training. How does its zero-shot forecast compare to your trained models — and how long did each take to produce a forecast?
3. Write a short paragraph arguing either for or against using a deep model on *your* specific dataset, citing the "when is it worth it?" criteria. Be honest about series count, covariates, horizon, and data volume.

## 06. Evaluation and Backtesting

Lesson: [06-evaluation-and-backtesting.md](06-evaluation-and-backtesting.md)

Using your best model from lesson 04 or 05:

1. Compute MAE, RMSE, and MASE on a chronological hold-out (build the naive baseline as "predict last week's value" for MASE). Is your MASE below 1? If not, your model loses to naive — say what that means.
2. Run a 5-fold `TimeSeriesSplit` backtest and report both the mean and the standard deviation of the error. Is the model consistent across folds, or does one period drag it down?
3. Train two LightGBM quantile models (`alpha=0.1` and `alpha=0.9`) to form an 80% interval, then over your backtest compute what fraction of actuals fell inside it. How close is the empirical coverage to 80%, and are your intervals over- or under-confident?

## 07. Project: Forecasting Retail Demand

Lesson: [07-project.md](07-project.md)

Take a real daily series (retail sales, energy demand, or website traffic from a public dataset) and run this whole pipeline end to end:

1. Build the seasonal-naive and ETS baselines and record their backtested MASE.
2. Engineer leak-free features and train a LightGBM model; backtest it on the same folds. Report the full results table (MAE, MASE, spread) for all three models.
3. Make the deployment decision *in writing*: which model would you ship, and why? Justify it with your backtest numbers, the complexity tradeoff, and whether you need the prediction intervals — exactly as you'd defend it to a skeptical manager.
