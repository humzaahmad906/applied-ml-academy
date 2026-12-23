"""Not run yet. Compare simple rules with a linear model on generated bakery demand."""
import numpy as np
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression

SEED = 0
WEEKS = 60
TEST_WEEKS = 12
WEEKDAY_RATE = np.array([20, 22, 24, 26, 38, 55, 45])   # Monday to Sunday
OFFER_EFFECT = 1.3        # an offer multiplies expected demand by this
BULK_CHANCE = 0.03        # share of days with one very large order
BULK_SIZE = 80


# ---------- 1. The world: we know the truth, the methods do not ----------
def make_demand(weeks, rng):
    weekday = np.tile(np.arange(7), weeks)
    offer = rng.random(len(weekday)) < 0.2       # planned a week ahead, so known in time
    expected = WEEKDAY_RATE[weekday] * np.where(offer, OFFER_EFFECT, 1.0)
    bulk = rng.random(len(weekday)) < BULK_CHANCE
    demand = rng.poisson(expected) + BULK_SIZE * bulk
    true_mean = expected + BULK_CHANCE * BULK_SIZE
    return weekday, offer.astype(int), true_mean, demand


# ---------- 2. Baselines from scratch ----------
def best_constant(y, error):
    return float(np.mean(y)) if error == "squared" else float(np.median(y))


def weekday_table(weekday, y, summary=np.mean):
    return np.array([summary(y[weekday == day]) for day in range(7)])


# ---------- 3. Features for the linear model ----------
def make_features(weekday, offer):
    one_column_per_day = np.eye(7)[weekday]
    return np.column_stack([one_column_per_day, offer])


# ---------- 4. Scores ----------
def mae(y, prediction):
    return float(np.mean(np.abs(y - prediction)))


def mse(y, prediction):
    return float(np.mean((y - prediction) ** 2))


def weekly_range(old_loss, new_loss, rounds=2000, seed=SEED):
    """Mean of new minus old, with a 95% bootstrap range that keeps weeks whole."""
    by_week = (new_loss - old_loss).reshape(-1, 7).mean(axis=1)
    rng = np.random.default_rng(seed)
    picks = rng.integers(0, len(by_week), size=(rounds, len(by_week)))
    low, high = np.percentile(by_week[picks].mean(axis=1), [2.5, 97.5])
    return float(by_week.mean()), float(low), float(high)


def main():
    weekday, offer, true_mean, y = make_demand(WEEKS, np.random.default_rng(SEED))
    cut = (WEEKS - TEST_WEEKS) * 7               # later days are the test
    y_train, y_test = y[:cut], y[cut:]
    day_train, day_test = weekday[:cut], weekday[cut:]

    X = make_features(weekday, offer)
    # The seven weekday columns already act as seven intercepts.
    linear = LinearRegression(fit_intercept=False).fit(X[:cut], y_train)

    ones = np.ones(len(y_test))
    predictions = {
        "mean": best_constant(y_train, "squared") * ones,
        "median": best_constant(y_train, "absolute") * ones,
        "weekday mean": weekday_table(day_train, y_train)[day_test],
        "weekday median": weekday_table(day_train, y_train, np.median)[day_test],
        "linear model": linear.predict(X[cut:]),
        "true mean": true_mean[cut:],
    }

    for name in ("mean", "median"):              # our constants against the library
        dummy = DummyRegressor(strategy=name).fit(X[:cut], y_train)
        assert np.allclose(dummy.predict(X[cut:]), predictions[name])

    print(f"{'method':22} {'MAE':>8} {'MSE':>10}")
    for name, prediction in predictions.items():
        print(f"{name:22} {mae(y_test, prediction):8.2f} {mse(y_test, prediction):10.2f}")

    old = predictions["weekday mean"]
    new = predictions["linear model"]
    for label, loss in (("absolute", lambda p: np.abs(y_test - p)),
                        ("squared", lambda p: (y_test - p) ** 2)):
        mean, low, high = weekly_range(loss(old), loss(new))
        print(f"linear minus weekday mean, {label} error: "
              f"{mean:.2f}, 95% range {low:.2f} to {high:.2f}")


if __name__ == "__main__":
    main()
