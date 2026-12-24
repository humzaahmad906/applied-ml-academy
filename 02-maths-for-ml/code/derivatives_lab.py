"""Lesson 2.5: derivatives from chords. Run on 24 December 2026: all checks passed.

Usage: python code/derivatives_lab.py
Checks the sums in the lesson, then shows how the error of a finite
difference depends on the step h. Needs only NumPy.
"""
import numpy as np


def loss(w):
    """Squared error of the prediction w * x for one example, x = 2 and y = 6."""
    return (2 * w - 6) ** 2


def loss_slope(w):
    return 8 * w - 24


def cube(x):
    return x**3


def forward(f, x, h):
    return (f(x + h) - f(x)) / h


def central(f, x, h=1e-5):
    return (f(x + h) - f(x - h)) / (2 * h)


def check_lesson():
    """Stop with an error if the text and the code disagree."""
    # Section 2: the chords from w = 1.
    steps = [1, 0.5, 0.1, 0.01, -0.1]
    chords = [forward(loss, 1.0, h) for h in steps]
    assert np.allclose(chords, [-12, -14, -15.6, -15.96, -16.4])

    # Section 5: the slope formula against an estimate that does not use it.
    for w in (1.0, 2.0, 3.0, 4.0):
        assert np.isclose(loss_slope(w), central(loss, w), atol=1e-6)

    # Section 6: x cubed at 2 with h = 0.1.
    assert np.isclose(forward(cube, 2.0, 0.1), 12.61)
    assert np.isclose(central(cube, 2.0, 0.1), 12.01)

    # Section 9: a corner inside the step.
    assert np.isclose(central(abs, 0.0), 0.0)
    assert np.isclose(central(abs, 1e-6), 0.1)


def step_size_table():
    """Error of both versions for x cubed at 2, where the true slope is 12."""
    print(f"{'h':>8}  {'forward error':>14}  {'central error':>14}")
    for power in range(1, 16):
        h = 10.0**-power
        forward_error = abs(forward(cube, 2.0, h) - 12)
        central_error = abs(central(cube, 2.0, h) - 12)
        print(f"{h:8.0e}  {forward_error:14.2e}  {central_error:14.2e}")


if __name__ == "__main__":
    check_lesson()
    print("All sums from the lesson agree with the code.\n")
    step_size_table()
