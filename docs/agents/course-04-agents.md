# Course 4 build plan: Machine Learning

Read `docs/agents/writer-rules.md` first. It wins over this plan if they disagree. Lessons show **no outputs**: no output blocks, no result comments, no result tables. Hand-worked sums and exercise answers stay. Each experiment ends with `> Run it yourself: <command>` and words on how to read each possible result.

## 1. Goal and size

The story: **predict, predict over time, decide what to change**. At the end the reader can frame a prediction with a baseline and an honest split, build the main classical methods from scratch, choose a threshold from costs, check probabilities, forecast with a tested range, run an A/B test, and say what can be claimed without one.

28 lessons, 4 parts, 3 projects (4.13, 4.20, 4.28). Two questions return in every lesson: *would I have known this at the moment of the decision?* and *what does the simplest honest method score?*

Part 1, honest prediction: 4.1 to 4.7. Part 2, stronger models and better decisions: 4.8 to 4.13. Part 3, predict over time: 4.14 to 4.20. Part 4, decide what to change: 4.21 to 4.28.

**Merged:** 12/05 with imbalance from 05b (4.10); regression metrics with linear regression (4.3); 17/05 with propensity scores (4.25).

**Dropped:** the tour of deep forecasting models in 16/05 (names without teaching; course 5 owns neural networks; a short section on pretrained forecasters stays in 4.18). PCA (course 2 owns SVD). k-NN as a topic (now the flexibility example in 4.6). Instruments and synthetic control as full methods (short sections in 4.25 and 4.26). X-learner, do-calculus, routine ADF tests.

## 2. Writers

All start together. Code against the signatures in section 4, even if the file does not exist yet.

A: 4.1, 4.2 (start). B: 4.3, 4.4 (linear models). C: 4.5, 4.6, 4.7 (features and fit). D: 4.8, 4.9 (trees). E: 4.10, 4.11 (scores, probabilities). F: 4.12, 4.13 (clusters, project 1). G: 4.14, 4.15, 4.16 (time basics). H: 4.17, 4.18 (forecasting models). I: 4.19, 4.20 (ranges, project 2). J: 4.21, 4.22 (experiment design). K: 4.23, 4.24 (experiment analysis). L: 4.25, 4.26 (no experiment). M: 4.27, 4.28 (targeting, final project).

Lesson files go in `04-machine-learning/`, code in `04-machine-learning/code/`, figures in `images/` (lesson number first).

### Data

Scripts take a path and never download. Each lesson names the official page, the licence and the place for the file (`code/data/`).

- **Bank Marketing**, `bank-additional-full.csv`: 4.2, 4.5, 4.10, 4.11, 4.13. Rare positives, a real leak, change over time.
- **Bike Sharing**, `day.csv`: 4.3, 4.6, 4.7, 4.9, 4.14 to 4.19. Weekly and yearly pattern, growth.
- **ElectricityLoadDiagrams20112014**: 4.18, 4.20. Many related series.
- **Generated data, true answer known**: 4.1, 4.4, 4.8, 4.12, all of part 4. The reader can check the method.

All three files are from UCI under CC BY 4.0 (section 7). Bank data is semicolon separated. Bike data: never use `casual` or `registered` as features for `cnt`. The weather of the day itself is not known in advance: either leave it out or say that a weather forecast stands in for it.

## 3. Which lesson owns which idea

- **4.1** framing, baselines, best constant. **4.2** splits, leakage. **4.3** least squares, MAE, RMSE, R², MAPE. **4.4** sigmoid, log loss, odds.
- **4.5** scaling, encoding, missing values, pipelines. **4.6** bias, variance, ridge, lasso, k-NN. **4.7** cross-validation, paired differences, search.
- **4.8** Gini, bagging, permutation importance. **4.9** boosting, early stopping. **4.10** precision, recall, ROC, PR, cost threshold, class weights. **4.11** reliability, Brier score, recalibration. **4.12** k-means, silhouette, stability.
- **4.14** trend, season, autocorrelation, seasonal naive. **4.15** rolling origins, MASE. **4.16** exponential smoothing. **4.17** AR, MA, differencing. **4.18** lag tables, recursive and direct, many series. **4.19** quantile loss, conformal ranges, coverage.
- **4.21** potential outcomes, selection bias, randomisation. **4.22** test metrics, unit, power, sample size. **4.23** reading ranges, CUPED. **4.24** peeking, many tests, sample ratio mismatch.
- **4.25** causal graphs, adjustment, propensity weights, instruments. **4.26** difference in differences, synthetic control. **4.27** uplift, Qini, policy.

**Owned elsewhere, link in one line:** gradient descent, SVD and PCA, maximum likelihood, cross-entropy, what a confidence interval means (course 2); SQL windows, pandas, data quality (course 3); neural networks (course 5); test sets, bootstrap ranges, McNemar and judges for language models (lesson 7.3); model tracking, feature stores and drift alarms (course 10); design cases (course 11).

## 4. Shared code

Importing a file must not start its experiment. All arrays are 1-D NumPy arrays unless stated.

**`leakage_lab.py` (A)**
- `time_split(n_rows, test_share=0.2, gap=0) -> tuple[np.ndarray, np.ndarray]`: row positions for train and test. Rows must already be in time order. `gap` rows before the test are dropped. The test part has `round(n_rows * test_share)` rows.
- Example: `train, test = time_split(100, 0.2)`

**`features_lab.py` (C)**
- `make_preprocessor(numeric, categorical) -> ColumnTransformer`: takes two lists of column names; returns an **unfitted** transformer (median fill with missing flag, scaling, one-hot with unknowns ignored).
- Example: `Pipeline([("prep", make_preprocessor(["age"], ["job"])), ("model", LogisticRegression())])`

**`cross_validation_lab.py` (C)**
- `paired_range(old_loss, new_loss, groups=None, rounds=2000, seed=0) -> tuple[float, float, float]`: mean of `new_loss - old_loss` with a 95% bootstrap range (mean, low, high). Below zero means the new method is better. `groups` holds one label per row; whole groups are resampled.
- Example: `mean, low, high = paired_range(loss_a, loss_b, groups=week)`

**`thresholds_lab.py` (E)**
- `total_cost(y, p, threshold, cost_fp, cost_fn) -> float`: flags rows with `p >= threshold` and adds up the cost of both errors. `y` is 0 or 1.
- `best_threshold(y, p, cost_fp, cost_fn) -> tuple[float, float]`: cheapest threshold on the data given, and its cost. Call it on validation data only.

**`calibration_lab.py` (E)**
- `brier(y, p) -> float`
- `reliability_table(y, p, bins=10) -> list[tuple[float, float, int]]`: for each non-empty equal-width bin: mean predicted, share of positives, rows.

**`time_series_lab.py` (G)**
- `seasonal_naive(history, horizon, season) -> np.ndarray`: repeats the last full season; returns `horizon` values.

**`backtest_lab.py` (G)**
- `rolling_origins(n_rows, first_train, horizon, step) -> list[tuple[int, int]]`: pairs `(cut, end)`: train on rows `0:cut`, test on rows `cut:end`. Only full horizons.
- `mase(y_true, y_pred, y_train, season) -> float`: MAE divided by the mean absolute seasonal difference inside `y_train`.
- Example: `rolling_origins(20, 8, 4, 4)` gives cuts 8, 12 and 16, each with 4 test rows.

**`lag_model_lab.py` (H)**
- `lag_table(series, lags, windows, horizon) -> tuple[np.ndarray, np.ndarray, np.ndarray]`: returns `X`, `y`, `target_rows`. Each row predicts `series[t]` from values known at `t - horizon`. `lags` count back from the origin (`0` is the last known value). `windows` are lengths of means that end at the origin. Rows without full history are left out. Columns are the lags, then the windows, in the order given.
- Example: `X, y, rows = lag_table(sales, lags=[0, 6], windows=[7], horizon=7)`

**`intervals_lab.py` (I)**
- `conformal_width(errors, coverage=0.8) -> float`: from absolute errors, the value at rank `ceil((n + 1) * coverage)`; infinity if that rank is above `n`.
- `coverage(y, low, high) -> float`: share of values inside the range.

**`ab_design_lab.py` (J)**
- `sample_size(p_a, p_b, alpha=0.05, power=0.8) -> int`: people **per arm** for two rates, two-sided, equal arms.

**`ab_analysis_lab.py` (K)**
- `diff_in_rates(x_a, n_a, x_b, n_b) -> tuple[float, float, float]`: B minus A with a 95% range, unpooled standard error.
- `diff_in_means(a, b) -> tuple[float, float, float]`: B minus A with a 95% Welch range.
- `cuped(y, x) -> np.ndarray`: adjusted outcome, with one `theta` from both arms together.

**`ab_traps_lab.py` (K)**
- `srm_pvalue(counts, shares) -> float`: chi-square check of the split. `shares` add up to 1.

**`uplift_lab.py` (M)**
- `t_learner(X, treated, y, X_new) -> np.ndarray`: predicted effect for each row of `X_new`; two gradient boosting models; `treated` is 0 or 1.
- `policy_value(y, treated, treat_prob, policy, cost) -> float`: mean outcome minus treatment cost per person under `policy` (0 or 1 per row), estimated by inverse weighting from a randomised test. `treat_prob` is the known chance of treatment.

## 5. The lessons

**Code in every lesson:** write the method from scratch, then the library version, and compare them on the same input. Libraries:
4.1 `DummyRegressor` · 4.2 `GroupShuffleSplit`, `TimeSeriesSplit` · 4.3 `LinearRegression` · 4.4 `LogisticRegression` (`C=np.inf` for no penalty), plus a gradient check · 4.5 `ColumnTransformer`, `TargetEncoder` · 4.6 `Ridge`, `Lasso` (its `alpha` is λ/n here) · 4.7 `cross_validate`, `RandomizedSearchCV` · 4.8 trees and forests · 4.9 `HistGradientBoostingRegressor`; say when LightGBM or XGBoost · 4.10 `precision_recall_curve` · 4.11 `CalibratedClassifierCV` · 4.12 `KMeans` · 4.14 `STL` · 4.15 `statsforecast` or `sktime` · 4.16 `ExponentialSmoothing` · 4.17 `ARIMA` · 4.18 `mlforecast` · 4.19 quantile boosting, MAPIE · 4.22 to 4.24 statsmodels, SciPy · 4.25 DoWhy · 4.26 statsmodels, clustered errors · 4.27 EconML.

### Part 1. Honest prediction

**4.1 What a model has to beat** · `01-what-a-model-has-to-beat.md`, `code/baselines_lab.py` · sources 12/01, 12/08
- Open with a demand model reported as "off by 5 units a day" with no simple rule beside it.
- Cover: rows, features and labels; number or category; moment of prediction; the workflow; when no model is the right answer.
- Main idea: the best constant depends on the error. Show why the mean minimises squared error (derivative) and the median minimises absolute error (count points on each side).
- By hand: demand 2, 3, 3, 4, 18. Mean 6, median 3. MAE: mean 24/5 = 4.8, median 17/5 = 3.4. MSE: mean 182/5 = 36.4, median 227/5 = 45.4.
- Lab: generated demand with a weekday effect. Compare constant, weekday mean and a linear model on later days.
- Breaks: a baseline that secretly uses the future. Done when the reader can write a one-page problem statement.

**4.2 Splits and leakage** · `02-splits-and-leakage.md`, `code/leakage_lab.py` · sources 12/02, 16/01 (golden rule), 16/03 (point in time)
- Open with Bank Marketing: `duration`, the length of the call, is only known after the call, when the answer is known too.
- Cover: train, validation, test; five leaks (feature from the future, same person on both sides, time, preparation fitted on all rows, choosing on the test set); joins as of a date.
- By hand: 5 customers with 2 rows each, 10 rows. With 8 random training rows, the chance that a test row has its twin in training is 8/9; with a group split, 0. Also scaling: train 2, 4, 6 and test 20: train mean 4, mean of all rows 8.
- Lab: the same logistic model with and without `duration`, on random and on time splits. A second lab plants duplicate rows. Say which leak each gap reveals.
- Breaks: a time split does not fix a leaking feature; a gap may be needed when labels arrive late.

**4.3 Linear regression** · `03-linear-regression.md`, `code/linear_regression_lab.py` · sources 12/03, 12/05b
- Open with the mean baseline missing a clear slope.
- Derive slope and intercept from squared error, then the normal equations; say why solvers use QR or SVD (link course 2). A coefficient is not a cause (link 4.25).
- By hand: x = 1, 2, 3; y = 2, 3, 7. Slope 5/2 = 2.5, intercept -1. Predictions 1.5, 4, 6.5. Residuals 0.5, -1, 0.5. SSE 1.5, SST 14, R² = 1 - 1.5/14 = 0.893, MAE 0.667, RMSE 0.707.
- Metrics: what each one rewards, MAPE near zero and its bias towards low forecasts, negative R² on new data.
- Lab: Bike Sharing `cnt` against the mean and a weekday-month mean, on a time split. Show the `casual + registered` leak and residual plots.
- Breaks: one extreme point; two nearly equal columns, where coefficients swing but predictions do not.

**4.4 Logistic regression** · `04-logistic-regression.md`, `code/logistic_regression_lab.py` · source 12/03
- Open with a straight line that predicts a probability above 1.
- Derive: odds, log-odds, sigmoid, log loss from the likelihood, and the gradient `(p - y)x`, step by step.
- By hand: rows (x = 1, y = 1) and (x = -1, y = 0), start at w = 0, b = 0. Both p = 0.5, loss 0.693, gradient of w is -0.5, of b is 0. With step 1, w = 0.5, p = 0.622 and 0.378, loss 0.474. A weight of 0.5 multiplies the odds by 1.65.
- Lab: generated data with known weights, growing sample size; do the weights approach the truth? Baseline: the base rate.
- Breaks: perfectly separated classes make the weights grow without end (the hand example is one).

**4.5 Preparing features** · `05-preparing-features.md`, `code/features_lab.py` · source 12/02b
- Open with city codes 1, 2, 3 that a linear model reads as an amount.
- Cover: scaling and who needs it; one-hot and ordered codes; missing values as information; logs, ratios, dates; unseen categories; one pipeline fitted per fold.
- By hand, target encoding with smoothing weight 2: city A labels 1, 1, 0; B 0, 0; C 1. Overall 0.5. A = (2 + 1)/5 = 0.6; B = 1/4 = 0.25; C = 2/3 = 0.667. Then leave one out: C falls back to 0.5, because its only label was its own answer.
- Lab: Bank Marketing without `duration`: raw codes, one-hot, target encoding inside folds, and target encoding fitted on all rows (the trap). `pdays = 999` means "never contacted", so it needs its own flag.
- Breaks: a category whose meaning changes later.

**4.6 Too simple, too flexible** · `06-overfitting-and-regularization.md`, `code/regularization_lab.py` · sources 12/06, 12/07b (k-NN)
- Open with 1-nearest-neighbour: zero training error when no two rows share the same features, useless as evidence.
- Cover: training against validation curves; bias and variance; k in k-NN as a dial; ridge and lasso derived for one feature; learning curves.
- By hand: centred x = -1, 0, 1 and y = -2, -1, 3, so Sxy = 5, Sxx = 2. Ridge (SSE + λw²): w = 5/(2 + λ): 2.5, 1.25 and 0.5 for λ = 0, 2, 8. Lasso (half SSE + λ|w|): w = max(5 - λ, 0)/2: 1.5 for λ = 2, exactly 0 for λ = 5. Explain why only lasso reaches zero.
- Lab: a polynomial on generated data with a known curve; decompose error into bias, variance and noise. Then ridge on Bike Sharing.
- Breaks: lasso picks one of two twin columns almost at random.

**4.7 Cross-validation and tuning** · `07-cross-validation.md`, `code/cross_validation_lab.py` · source 12/07
- Open with two models whose ranking flips when the split seed changes.
- Cover: plain, stratified, grouped and time folds; same folds for all models; grid and random search; why the winner's score is too good; nested cross-validation.
- By hand: A = 0.80, 0.84, 0.78, 0.86, 0.82 and B = 0.82, 0.85, 0.80, 0.87, 0.84. Means 0.820 and 0.836. Spreads (sample SD) 0.032 and 0.027, which overlap. Yet the paired differences 0.02, 0.01, 0.02, 0.01, 0.02 have mean 0.016 and SD 0.0055. Overlap does not show equality. But folds share training rows, so this is no exact test.
- Lab: tune many random settings on labels that are pure noise; compare the best validation score with a fresh test.
- Breaks: preparation outside the pipeline.

### Part 2. Stronger models and better decisions

**4.8 Trees and forests** · `08-trees-and-forests.md`, `code/trees_lab.py` · source 12/04
- Open with "discount helps only new customers": a plain linear model cannot hold it without a hand-made column.
- Cover: Gini, greedy search, stopping rules; unstable trees; bootstrap rows and random columns; out-of-bag score; permutation importance and correlated columns.
- By hand: ages 20, 25, 30, 35, 40, 45 with labels 0, 0, 1, 1, 0, 1. Root Gini 0.5. Weighted Gini after each cut: 0.400, 0.250, 0.444, 0.500, 0.400. The cut at 27.5 wins with a gain of 0.25.
- Forest maths: variance of a mean of B trees = ρσ² + (1 - ρ)σ²/B. With σ² = 4 and B = 100: 2.02 for ρ = 0.5, 0.832 for ρ = 0.2.
- Lab: generated data with an interaction. Linear, linear plus the right column, tree, forest.
- Breaks: a leaf cannot predict above its training labels (used in 4.18); greedy search misses XOR.

**4.9 Gradient boosting** · `09-gradient-boosting.md`, `code/boosting_lab.py` · source 12/04
- Open with a stump that is right on average and wrong everywhere.
- Derive: residuals are the negative gradient of half the squared error; the same recipe for log loss gives `y - p`. Learning rate, depth, rows and columns sampled, early stopping on data that is not the test set.
- By hand: x = 1, 2, 3, 4; y = 2, 4, 8, 10. Start at 6, SSE 40. Stump at 2.5 gives -3 and +3. With rate 0.5: 4.5, 4.5, 7.5, 7.5, SSE 13. Second stump, same cut, -1.5 and +1.5: 3.75, 3.75, 8.25, 8.25, SSE 6.25.
- Lab: Bike Sharing, time split: ridge, forest and boosting, with `paired_range` on weekly groups. Ridge may win.
- Breaks: outliers under squared error; growth beyond the training range; early stopping on a random slice of time data.

**4.10 Scores, thresholds and rare classes** · `10-scores-thresholds-rare-classes.md`, `code/thresholds_lab.py` · sources 12/05, 12/05b
- Open with the hand example: accuracy prefers a model that does nothing.
- By hand: 1,000 customers, 50 leave. The model flags 100 and catches 40. Precision 0.40, recall 0.80, F1 0.533, accuracy 0.93. "Nobody leaves" has accuracy 0.95. With 5 for a false alarm and 50 for a miss (example costs): model 60 x 5 + 10 x 50 = 800, nobody 2,500, everybody 950 x 5 = 4,750.
- ROC AUC as pairs: positives 0.9, 0.4; negatives 0.6, 0.3, 0.1: 5 of 6 pairs right, 0.833. Then the PR curve; its baseline is the positive share.
- Derive the cost threshold: flag when `p > cost_fp / (cost_fp + cost_fn)` = 5/55 = 0.091. It needs calibrated p, link 4.11. With fixed capacity, use precision at k.
- Weights and resampling change the predicted probabilities. Moving the threshold often does the same job. SMOTE: training folds only, not a default.
- Lab: Bank Marketing without `duration`: plain, weighted and undersampled, each with a threshold picked on validation, scored by cost on the later test rows.
- Breaks: costs differ per person.

**4.11 Can you trust the probability?** · `11-calibration.md`, `code/calibration_lab.py` · source 12/05b
- Open with two models that rank equally well, one saying 0.8 where 0.6 is true: the same AUC, different money.
- Cover: reliability table, Brier score, calibration error and its bins; Platt, isotonic, temperature; separate data for fitting them; why forests avoid 0 and 1.
- By hand: five rows at 0.8 with 3 positives, five at 0.2 with 1. Brier = 2.2/10 = 0.22. Gap 0.5 x 0.2 = 0.10. Move 0.8 to 0.6: Brier 0.20, ranking unchanged.
- Prior correction: keep a share β = 0.1 of negatives. The true p is βp/(βp + 1 - p): a predicted 0.5 means 0.05/0.55 = 0.091. Derive it from odds.
- Lab: calibrate on earlier rows, test on later rows of Bank Marketing; does it still hold after the base rate moved?
- Breaks: calibrated overall, wrong for a group. Isotonic with few rows.

**4.12 Clustering** · `12-clustering.md`, `code/clustering_lab.py` · source 12/07b
- Open with k-means splitting pure noise into neat "segments". It always answers.
- Cover: why each step lowers inertia; k-means++; scaling as a choice; elbow and silhouette; stability on resampled data; DBSCAN for other shapes.
- By hand: points 1, 2, 3, 10, 11, 12, start centres 1 and 2. Round 1: {1} and the rest, centres 1 and 7.6. Border 4.3, so round 2: {1, 2, 3} and {10, 11, 12}, centres 2 and 11, inertia 4. Silhouette of point 3: a = 1.5, b = 8, score 6.5/8 = 0.8125.
- Lab: generated blobs, uniform noise and stretched groups. Compare silhouette and the agreement (adjusted Rand index) between two resamples. Baseline: a split on one obvious column.
- Done when a segment is only kept if it is stable and changes a decision.

**4.13 Project 1: who should we call?** · `13-project-who-to-call.md`, `code/project_calls/` · source 12/08
- Bank Marketing, time-ordered split into train, calibration, validation and test. No `duration`. Example values: a call costs 5, a sale is worth 100, so call when p > 0.05; a second case with room for only 1,000 calls.
- Uses `time_split`, `make_preprocessor`, `best_threshold`, `reliability_table`, `paired_range`.
- Steps: baselines (call everyone, call nobody, one simple rule), logistic, boosting, calibration, decision by profit. Report profit per 1,000 customers and a range by blocks of rows in time order.
- Pass mark: beats the best baseline on the locked test, or an honest report that it does not. Include a leak checklist, a blank report form, and the limits: old data, a financial crisis inside the period, and a high score does not mean the call *caused* the sale (link 4.21).

### Part 3. Predict over time

**4.14 Trend, season and the naive forecast** · `14-time-series-basics.md`, `code/time_series_lab.py` · source 16/01
- Open with a random split that puts Tuesday in training and asks for Monday.
- Cover: trend, season, cycle, noise; adding or multiplying; missing dates; autocorrelation; stationarity in plain words; naive, seasonal naive and drift forecasts.
- By hand: 10, 14, 11, 15. Mean 12.5, deviations -2.5, 1.5, -1.5, 2.5, sum of squares 17. Lag 1: -9.75/17 = -0.574. Lag 2: 7.5/17 = 0.441. Season 2, so the naive forecast is 11, 15. pandas `autocorr` uses another formula (correlation of the overlap).
- Lab: `day.csv`: compare the three naive forecasts.
- Breaks: a centred average uses future values, so it describes the past and must not be a feature.

**4.15 Testing a forecast** · `15-testing-a-forecast.md`, `code/backtest_lab.py` · source 16/06
- Open with a one-day-ahead score used to sell a 28-day plan.
- Cover: rolling origins, growing and sliding windows, a gap for late data, error by horizon step, MASE, percentage errors and zeros, bias.
- By hand: train 10, 14, 11, 15, season 2. In-sample seasonal differences 1, 1, so the scale is 1. Truth 13, 16. Seasonal naive 11, 15 has MAE 1.5 and MASE **1.5**. A model saying 12, 17 has MAE 1, MASE 1.0, yet beats naive by a third. MASE under 1 is not the same as beating naive. Report both ratios.
- Lab: naive, seasonal naive and weekday mean on Bike Sharing at horizons 1, 7 and 28. Range over origins; overlapping test windows are not independent.
- Breaks: too few origins to cover a season; one holiday.

**4.16 Exponential smoothing** · `16-exponential-smoothing.md`, `code/smoothing_lab.py` · source 16/02
- Open with a 7-day mean that treats last week and yesterday alike.
- Derive the weights by unrolling the recursion; error-correction form; Holt trend, damped trend; additive Holt-Winters.
- By hand, α = 0.5: start level 10, then 14 and 16: levels 12, 14. Check by unrolling: 0.5 x 16 + 0.25 x 14 + 0.25 x 10 = 8 + 3.5 + 2.5 = 14. Holt with α = β = 0.5, level 10, trend 2, new value 14: level 13, trend 2.5, forecasts 15.5 and 18.
- Lab: Bike Sharing against seasonal naive with rolling origins at 7 and 28 days.
- Breaks: two seasons at once (week and year); a level shift.

**4.17 ARIMA** · `17-arima.md`, `code/arima_lab.py` · source 16/02
- Open with smoothing errors that still follow a pattern.
- Cover: AR as regression on the past; differencing; MA as past errors; reading autocorrelation and partial autocorrelation; choosing by AICc then backtest; season.
- By hand: AR(1), y = 2 + 0.6 x last. Long-run mean 2/0.4 = 5. From 10: 8, 6.8, 6.08. With error variance 1: 1, 1.36, 1.4896, so the range widens and levels off. ARIMA(1,1,0) with 0.5 and no constant after 10, 14: change 4, then 2, then 1: 16, 17.
- Lab: first generated AR(1) with known 0.6 (is it recovered?), then Bike Sharing against 4.16.
- Breaks: differencing too often; ranges ignore uncertainty in the fitted numbers.

**4.18 Forecasting with boosting** · `18-boosting-for-forecasts.md`, `code/lag_model_lab.py` · sources 16/03, 16/04, 16/05
- Open with a model that uses "yesterday" to forecast day 28.
- Cover: lags at least as old as the horizon; rolling means that end at the origin; calendar columns; recursive against direct; one model over many scaled series.
- By hand: forecast = 0.5 x last + 0.5 x the one before. After 10, 14: 12, then (12 + 14)/2 = 13, built on a forecast. Trees cannot grow: a last leaf holding 18 and 20 says 19 when the truth is 30. Fix by predicting the change or a ratio.
- Lab: Bike Sharing at 1, 7 and 28 days against seasonal naive and Holt-Winters. Add a deliberately leaking table. Second part: 20 electricity clients, one model each against one shared model.
- Short optional section on pretrained forecasters (such as small Chronos models): same origins, and test data that may have been in their training.

**4.19 How sure is the forecast?** · `19-forecast-ranges.md`, `code/intervals_lab.py` · source 16/06
- Open with a single number for tomorrow's stock when running out costs four times as much as a leftover.
- Derive: the order that minimises cost is the quantile `under/(under + over)` = 4/5 = 0.8. Quantile (pinball) loss and why it finds the quantile.
- By hand: quantile 0.9, truth 50. Forecast 40 costs 0.9 x 10 = 9; forecast 60 costs 0.1 x 10 = 1. Conformal: absolute errors 1, 2, 2, 3, 3, 4, 5, 6, 9, coverage 80%: rank ceil(10 x 0.8) = 8, width 6. Forecast 40 becomes 34 to 46.
- Cover: errors per horizon step; coverage **and** width; the promise needs exchangeable errors, which time series break.
- Lab: ARIMA ranges, quantile boosting and conformal on the same origins; coverage per step and per season. Baseline: seasonal naive plus its past errors.
- Breaks: right on average, wrong every December; crossing quantiles.

**4.20 Project 2: plan next month's load** · `20-project-load-forecast.md`, `code/project_load/` · source 16/07
- Electricity data, about 20 clients with full history, daily kWh (sum of 96 values divided by 4), next 28 days, forecast made once a week. Handle zeros before a client existed and the clock-change days. Pick clients before seeing scores.
- Uses `seasonal_naive`, `rolling_origins`, `mase`, `lag_table`, `conformal_width`, `coverage`, `paired_range` (groups = origins).
- Compare seasonal naive, Holt-Winters and one shared boosting model. Lock the last three months. Report by horizon week and by client, then turn the forecast into a decision: capacity to buy when a shortage costs four times a surplus.
- Pass mark: lower error than seasonal naive with a range below zero on locked origins, and coverage near target; otherwise ship the simple model and say so. Blank report form.

### Part 4. Decide what to change

**4.21 Predicting is not changing** · `21-predicting-is-not-changing.md`, `code/potential_outcomes_lab.py` · source 17/01
- Open with a good churn model that is asked "should we give everyone the feature?" and cannot answer.
- Cover: two possible outcomes, one seen; average effect; selection bias derived; why a coin flip removes it on average; interference between people.
- By hand: outcomes without and with treatment: A 8, 9; B 7, 8; C 3, 4; D 2, 3. True effect 1. If A and B choose treatment: 8.5 - 2.5 = 6, which is 1 + bias 5. All six ways to treat two people give 6, 2, 1, 1, 0, -4. Their mean is exactly 1. Right on average; one small test can be far off.
- Lab: vary self-selection and watch which estimate depends on it.
- Breaks: people who skip their assigned treatment. Compare as assigned.

**4.22 Designing an A/B test** · `22-designing-an-ab-test.md`, `code/ab_design_lab.py` · source 17/02
- Open with a two-week test that never had a real chance to see the effect the team wanted.
- Cover: main metric, guardrails, unit to randomise, smallest effect worth having, two kinds of error, whole weeks. Derive the sample size.
- By hand: 10% to 11%, 5% two-sided, 80% power: (1.960 + 0.842)² = 7.849; variances 0.09 + 0.0979 = 0.1879; divided by 0.0001 gives 14,749 per arm. At 5,000 people a week in total: 29,498/5,000 = 5.9, so six weeks. For 10% to 12%: 3,839.
- Lab: simulated tests with no effect and with the planned effect; false alarms and hits. Then clustered users treated as independent.
- Breaks: "power after the fact"; relative and absolute lifts mixed up.

**4.23 Reading an A/B test** · `23-reading-an-ab-test.md`, `code/ab_analysis_lab.py` · sources 17/03, 17/04 (CUPED)
- Open with 10.0% against 10.8% and a team ready to celebrate.
- By hand: 500 of 5,000 against 540 of 5,000. Difference 0.8 points, pooled z = 1.31, p = 0.19. Unpooled 95% range: -0.40 to +2.00 points. It allows a small loss and a large win, so it is "not enough data", not "no effect".
- Cover: Welch, heavy tails, a decision table from the range and the smallest useful effect.
- CUPED derived: choose `theta` to minimise variance; what remains is 1 - r². With r = 0.8, 36% remains, so 10,000 users do the work of about 27,800. Only data from **before** the test.
- Lab: many simulated tests with a known effect: coverage of the range, and width with and without CUPED.
- Breaks: CUPED with a column that the treatment changed.

**4.24 How A/B tests go wrong** · `24-ab-test-traps.md`, `code/ab_traps_lab.py` · source 17/04
- Open with an A/A test, no difference at all, that "wins" because someone looked every day.
- Cover: peeking, planned looks, always-valid ranges (idea only); many metrics; sample ratio mismatch; novelty; Simpson's paradox.
- By hand: 20 tests: 1 - 0.95^20 = 0.64. Benjamini-Hochberg at 5% on 0.001, 0.008, 0.02, 0.04, 0.06, 0.3: limits 0.0083, 0.0167, 0.025, 0.033, 0.042, 0.05: keep the first three. Split 51,200 to 48,800: chi-square 2 x 1,200²/50,000 = 57.6, far above 3.84.
- Lab: false alarms for 1, 5 and 20 looks, naive and with Bonferroni limits; then the cost of the repair when an effect exists.
- Breaks: picking the segment that won.

**4.25 Causes without an experiment** · `25-causes-without-an-experiment.md`, `code/adjustment_lab.py` · sources 17/05, 17/06
- Open with a drug whose patients die more often because the sickest get it.
- By hand (deaths/patients): severe: drug 32/80, none 10/20. Mild: drug 1/20, none 8/80. Raw: 33% against 18%, the drug looks 15 points worse. Within groups it is 10 and 5 points better. Averaged over the 200 patients (half severe): 7.5 points better.
- Same answer by weights: chance of the drug 0.8 (severe), 0.2 (mild). Drug: (32/0.8 + 1/0.2)/200 = 0.225. None: (10/0.2 + 8/0.8)/200 = 0.300.
- Cover: graphs with confounder, mediator, collider; which columns to adjust for and which never; overlap; balance after weighting. The strong assumption: nothing important is unmeasured.
- Lab: generated data with a known effect: raw, adjusted, weighted, adjusted for a collider, and with the confounder hidden. Real data would not warn you about the last one.
- Short section, instruments: a random invitation raises use by 50 points and the outcome by 2: effect on those who respond 2/0.5 = 4. State the conditions.

**4.26 Difference in differences** · `26-difference-in-differences.md`, `code/did_lab.py` · source 17/06
- Open with a feature launched in one city: before-after mixes in the season, city against city mixes in size.
- Derive from group effect + time effect + treatment; then the same number by regression.
- By hand: treated 20 to 26, control 30 to 33: 6 - 3 = 3. Check on earlier periods: treated 18 to 20, control 27 to 30: 2 - 3 = -1. So the paths were not quite parallel.
- Cover: parallel paths cannot be proved; placebo dates; cluster errors by group; staggered launches need newer estimators.
- Lab: generated panel with a known effect: parallel paths, diverging paths, and correlated noise. Compare coverage of plain and clustered ranges.
- Short section on synthetic control: a weighted mix of untouched units, judged by its fit before launch.
- Breaks: with two groups there is no honest way to measure group-level noise.

**4.27 Who should get it?** · `27-uplift.md`, `code/uplift_lab.py` · source 17/07
- Open with a voucher sent to the likeliest buyers, who would have bought anyway.
- By hand, 100 people each, purchase rate with and without a voucher: new 0.30, 0.20; loyal 0.80, 0.80; easily annoyed 0.10, 0.15. A sale is worth 20 and a voucher sent costs 1 (examples). Gain per person: +1, -1, -2. Everyone: -200. New only: +100. A response model picks loyal first.
- Cover: S- and T-learner, bucket checks, uplift and Qini curves, `policy_value`, treat when effect x value > cost.
- Lab: generated randomised test with known effects. Policies: nobody, everybody, top by response, top by uplift. Learn on one half, score on the other. Also a world with the **same** effect for all: uplift should find nothing useful.
- Breaks: small groups, noisy ranking; training on data that was not randomised.

**4.28 Final project: predict, forecast, decide** · `28-final-project.md`, `code/final_project/` · new
- A subscription shop made by `world.py` with a fixed seed. The true effects sit in one file that the reader opens only at the end.
- Three questions, one report: who will leave next month (4.10, 4.11), how much support staff the next 28 days need (4.15, 4.19), and who should get a retention offer (4.22 to 4.27).
- The world contains planted traps: a column filled in after a customer left, two rows per customer, a growing trend, a broken split in one of two experiments, and an old campaign that was not randomised.
- Uses `make_preprocessor`, `best_threshold`, `reliability_table`, `seasonal_naive`, `rolling_origins`, `mase`, `conformal_width`, `coverage`, `sample_size`, `srm_pvalue`, `diff_in_rates`, `cuped`, `t_learner`, `policy_value`.
- Pass mark, written before opening the truth: traps found, a baseline beside every model, a decision with cost and range, one thing the data cannot tell.
- `world.py` must offer `make_world(seed) -> dict` of data frames; state when each column becomes known.

## 6. Mistakes in the old material

- `12-ml-foundations/05b`: printed metrics do not fit its arrays. Correct: MAE 50, MSE 8,140, RMSE 90.2, R² 0.593, MAPE 12.7%. Offers weights and SMOTE without saying that they distort probabilities. Calls tree ensembles over-confident; forests often err the other way.
- `12-ml-foundations/07-cross-validation`: reads overlapping spreads as "probably noise". Look at paired differences.
- `12-ml-foundations/02b`: says `StandardScaler` handles outliers gracefully. Outliers pull both mean and SD.
- `16-time-series-forecasting/01`: autocorrelations 0.71 and 0.94 are wrong (0.49 and 1.00). Runs a stationarity test on 14 points.
- `16-time-series-forecasting/06` and `07-project`: "MASE < 1 beats naive" is false when the scale comes from training data (4.15).
- `16-time-series-forecasting/07-project`: uses `lag_1` over 28 days, so it scores one-day forecasts as 28-day ones. Interpolates before the split. Shows a result table with no data behind it.
- `17-experimentation-causal/01`, `04`, `05`: one gap is 0.247 in code and 0.28 in the text; peeking is 24% in code and 29% in the summary.
- `17-experimentation-causal/03`: a range without zero and p < 0.05 do not always agree for rates; the test pools, the range does not.
- `17-experimentation-causal/04`: the CUPED example adds 0.6 to everyone, so it has no control group.
- `17-experimentation-causal/07`: scores the ranking on training rows with the true effects, yet says it needed none.

## 7. Facts to check

Checked while planning, on 2026-12-23. Open them again before you quote them.

- [Bank Marketing](https://archive.ics.uci.edu/dataset/222/bank+marketing): CC BY 4.0, 41,188 rows in `bank-additional-full.csv`, ordered by date. Look in the file's own notes for the warning about `duration`.
- [Bike Sharing](https://archive.ics.uci.edu/dataset/275/bike+sharing+dataset): CC BY 4.0, 2011 to 2012, `cnt` = `casual` + `registered`.
- [Electricity](https://archive.ics.uci.edu/dataset/321/electricityloaddiagrams20112014): CC BY 4.0, 370 clients, kW per 15 minutes (divide by 4 for kWh), zeros before a client existed.
- [scikit-learn 1.8](https://scikit-learn.org/stable/whats_new/v1.8.html): deprecates `penalty` in `LogisticRegression` (use `l1_ratio` and `C`) and adds temperature scaling. The header showed 1.10, so read the current pages.
- [Chronos](https://github.com/amazon-science/chronos-forecasting): Apache-2.0; now recommends Chronos-3, whose small sizes suit a CPU.

Not checked, so the writer must:
- calibrating an already fitted model in current scikit-learn (4.11); `TargetEncoder` arguments (4.5); lasso scaling (4.6)
- current names and licences: LightGBM, XGBoost, statsforecast, mlforecast, sktime, MAPIE, DoWhy, EconML
- statsmodels calls for `STL`, `ETSModel`, `ARIMA`, clustered errors and `NormalIndPower`
- MASE definition from Hyndman and Koehler (2006), and Card and Krueger (1994) if 4.26 mentions it.
