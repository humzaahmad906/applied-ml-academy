"""Lesson 2.6: chain rule, exp, log and sigmoid. Run on 24 December 2026: all checks passed.

Usage: python code/exp_log_lab.py
Checks the sums in the lesson, compares two losses on one bad score, and
compares the obvious loss code with a stable version. Needs only NumPy.
"""
import numpy as np


def log_sigmoid(z):
    return np.minimum(z, 0) - np.log1p(np.exp(-np.abs(z)))


def sigmoid(z):
    return np.exp(log_sigmoid(z))


def log_loss(z, y):
    return -(y * log_sigmoid(z) + (1 - y) * log_sigmoid(-z))


def log_loss_slope(z, y):
    """Prediction minus label, without subtracting nearly equal numbers."""
    return (1 - y) * sigmoid(z) - y * sigmoid(-z)


def squared_loss(z, y):
    return (sigmoid(z) - y) ** 2


def squared_loss_slope(z, y):
    return 2 * (sigmoid(z) - y) * sigmoid(z) * sigmoid(-z)


def central(f, x, h=1e-5):
    return (f(x + h) - f(x - h)) / (2 * h)


def obvious_log_loss(z):
    """Label 1, straight from the formula. Breaks for extreme scores."""
    with np.errstate(over="ignore", divide="ignore"):
        return -np.log(1 / (1 + np.exp(-z)))


def check_lesson():
    """Stop with an error if the text and the code disagree."""
    # Section 1: label 1, score -8.
    assert np.isclose(sigmoid(-8.0), 0.000335, atol=1e-6)
    assert np.isclose(squared_loss_slope(-8.0, 1), -0.00067, atol=1e-6)
    assert np.isclose(log_loss_slope(-8.0, 1), -0.99966, atol=1e-5)

    # Section 3: the constant for bases 2, 3 and e.
    bases = np.array([2.0, 3.0, np.e])
    constants = (bases**0.001 - 1) / 0.001
    assert np.allclose(constants, [0.6934, 1.0992, 1.0005], atol=1e-4)

    # Section 6: label 1, score -2.
    by_hand = [0.1192, 0.7758, -0.1850, 2.1269, -0.8808]
    by_code = [
        sigmoid(-2.0),
        squared_loss(-2.0, 1),
        squared_loss_slope(-2.0, 1),
        log_loss(-2.0, 1),
        log_loss_slope(-2.0, 1),
    ]
    assert np.allclose(by_code, by_hand, atol=1e-4)

    # Every derived slope against an estimate that does not use it.
    z = np.array([-8.0, -2.0, 0.0, 0.5, 3.0])
    assert np.allclose(sigmoid(z) * sigmoid(-z), central(sigmoid, z), atol=1e-8)
    for y in (0, 1):
        assert np.allclose(
            log_loss_slope(z, y), central(lambda t: log_loss(t, y), z), atol=1e-8
        )
        assert np.allclose(
            squared_loss_slope(z, y), central(lambda t: squared_loss(t, y), z), atol=1e-8
        )

    # Section 7: our stable version against NumPy's.
    extreme = np.array([-800.0, -40.0, -2.0, 0.0, 2.0, 40.0, 800.0])
    assert np.allclose(log_sigmoid(extreme), -np.logaddexp(0, -extreme), atol=0)


def steps_to_zero(slope, start, rate, limit=100_000):
    """Steps until the score passes 0 for label 1, or None at the limit."""
    z = start
    for step in range(1, limit + 1):
        z -= rate * slope(z, 1)
        if z >= 0:
            return step
    return None


def escape_table():
    print(f"{'start':>6} {'rate':>6} {'squared error':>14} {'log loss':>10}")
    for start in (-2.0, -4.0, -8.0):
        for rate in (0.1, 1.0, 10.0):
            squared = steps_to_zero(squared_loss_slope, start, rate)
            log = steps_to_zero(log_loss_slope, start, rate)
            print(f"{start:6.0f} {rate:6.1f} {str(squared):>14} {str(log):>10}")


def extreme_table():
    print(f"{'score':>6} {'obvious loss':>14} {'stable loss':>14}")
    for z in (-800.0, -40.0, -2.0, 2.0, 40.0):
        print(f"{z:6.0f} {obvious_log_loss(z):14.6g} {log_loss(z, 1):14.6g}")


if __name__ == "__main__":
    check_lesson()
    print("All sums from the lesson agree with the code.\n")
    print("Steps until the score passes 0 (label 1):")
    escape_table()
    print("\nLog loss for label 1 at extreme scores:")
    extreme_table()
