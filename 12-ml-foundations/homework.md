# Homework: Course 12, Machine Learning Foundations

One block per lesson. Read the lesson first, then do the task.

## 01. What Machine Learning Is

Lesson: [01-what-is-ml.md](01-what-is-ml.md)

Load the built-in iris dataset with `from sklearn.datasets import load_iris`. Print how many examples and how many features it has (hint: `X.shape`). Then answer on paper: is predicting the flower species a regression or a classification problem, and why? What would the features and the label be?

## 02. Data Splits and Leakage

Lesson: [02-data-splits-and-leakage.md](02-data-splits-and-leakage.md)

Take any dataset and deliberately create a leak: add a new feature that's just the label plus a tiny bit of noise (`y + small_random`). Train a model with and without that feature and compare the test scores. Watch the leaky version score near-perfectly. Then write one sentence explaining why that "great" score is a lie.

## 02b. Feature Engineering

Lesson: [02b-feature-engineering.md](02b-feature-engineering.md)

Take the small dataframe above and add a categorical `plan` column with values `"basic"`, `"pro"`, `"enterprise"` (an *ordered* tier). Route it through an `OrdinalEncoder` with the correct order instead of one-hot, adding a third branch to the `ColumnTransformer`. Then deliberately put a brand-new city (e.g. `"Quetta"`) only in the test set and confirm the pipeline still predicts without error — that's `handle_unknown="ignore"` earning its keep.

## 03. Linear and Logistic Regression

Lesson: [03-linear-and-logistic-regression.md](03-linear-and-logistic-regression.md)

Fit a `LogisticRegression` on the built-in breast cancer dataset (`from sklearn.datasets import load_breast_cancer`). Use `predict_proba` to get the probabilities for the test set. Then count how many predictions change if you move the threshold from 0.5 to 0.3 instead of using `predict`. What kind of problem would justify that lower threshold?

## 04. Decision Trees and Ensembles

Lesson: [04-trees-and-ensembles.md](04-trees-and-ensembles.md)

On any classification dataset, train three models: a single `DecisionTreeClassifier` with no depth limit, a `RandomForestClassifier`, and a `GradientBoostingClassifier`. For the single tree, also print its training accuracy alongside its test accuracy. What do you notice about the gap between train and test for the unpruned tree, and how do the two ensembles compare on the test set?

## 05. Evaluation Metrics

Lesson: [05-evaluation-metrics.md](05-evaluation-metrics.md)

Build a deliberately imbalanced dataset where 95% of labels are class 0. Train any classifier, then print both its accuracy and its `classification_report`. Compare the accuracy to the recall on the rare class. Write one sentence explaining why accuracy alone would have fooled you here.

## 05b. Regression Metrics and Class Imbalance

Lesson: [05b-regression-metrics-and-class-imbalance.md](05b-regression-metrics-and-class-imbalance.md)

Take the imbalanced synthetic dataset above and swap `LogisticRegression` for `RandomForestClassifier`. Train it plain, then again with `class_weight='balanced'`. Print recall on the positive class, ROC-AUC, and PR-AUC for both. Then plot a reliability curve for the plain random forest and one for a `CalibratedClassifierCV`-wrapped version. Write two sentences: one on which lever moved recall the most, and one on whether the random forest needed calibration more than logistic regression did.

## 06. Overfitting and Regularization

Lesson: [06-overfitting-and-regularization.md](06-overfitting-and-regularization.md)

Fit a `DecisionTreeClassifier` at several `max_depth` values (say 1, 3, 5, 10, and unlimited). For each, print both the training and test accuracy. Plot or eyeball the two curves as depth increases. At what depth does the test score stop improving while the train score keeps climbing? That crossover point is overfitting starting.

## 07. Cross-Validation

Lesson: [07-cross-validation.md](07-cross-validation.md)

Run `cross_val_score` with `cv=5` on a model, then again with `cv=10`. Compare the mean and standard deviation. Then take a single `train_test_split` and score the same model on it three times using three different `random_state` values. How much does that single-split score bounce around compared to the cross-validated mean? Which would you trust to decide between two models?

## 07b. Unsupervised Learning and k-NN

Lesson: [07b-unsupervised-and-knn.md](07b-unsupervised-and-knn.md)

Generate a synthetic dataset with `make_blobs(n_samples=500, centers=4, random_state=42)`. First, run k-means for `k` from 2 to 7 and confirm the silhouette score peaks at 4. Then treat the blob assignments as labels and train a `KNeighborsClassifier` on a train/test split — once on the raw features and once after `StandardScaler` — and compare the test accuracy. How much did scaling matter, and what happens to the k-NN accuracy as you crank `n_neighbors` up toward the size of the training set?

## 08. A First End-to-End Project

Lesson: [08-end-to-end-project.md](08-end-to-end-project.md)

Pick any tabular dataset with a categorical target — the built-in wine or breast cancer datasets work, or a Kaggle CSV. Run all eight steps end to end in a single notebook, writing one comment above each step naming which step it is. Compare your tuned model's test F1 against your logistic-regression baseline. Did the extra complexity earn its keep? If not, that's a real and valuable result — the simple model wins.
