"""Your alarms for the incident of the final project (lesson 6.44, section 12).

Tried on a CPU on 25 December 2026 only with `incident.py --tiny` (the small model and made-up data of
lesson 6.40); not yet on the project's own model and tokens.

Write your rules here before you plant a fault. incident.py calls alarms(log) on every run.

The log is a list of rows, one per step, written by logged_train of lesson 6.40. Every value is from
before the update of that step, except update_ratio. The columns:

    step             the step number, from 1
    loss             the training loss on this step's batch
    grad_norm        the norm of all gradients, before they are clipped to 1.0
    grad_norm_embed  the norm of the embedding's gradient alone
    update_ratio     the size of this step's update over the size of the weights
    max_attn_logit   the largest attention score before the softmax, on two texts of the batch
    lr               the learning rate used at this step
    batch_index      the position in the data: 1 for the first batch, one more each step

Rules: at most five, and they read only these columns.
"""
import numpy as np

WINDOW = 50


def alarms(log):
    """Return a list of (step, text), one for each time a rule starts to ring."""
    found = []
    norms = [row["grad_norm"] for row in log]
    ringing = False
    for i in range(WINDOW, len(log)):
        # Rule 1, the example: the gradient norm is above 5 times its middle value of the last 50 steps.
        middle = float(np.median(norms[i - WINDOW:i]))
        now = norms[i] > 5 * middle
        if now and not ringing:                    # report the start of a spell, not every step of it
            found.append((log[i]["step"], f"gradient norm {norms[i]:.3g} is above 5 x {middle:.3g}, "
                                          f"its middle value of the last {WINDOW} steps"))
        ringing = now
    # Warning: this one rule does not find every fault of lesson 6.40. Several of them leave the gradient
    # norm alone and show only in another column. Add your own rules here, at most four more.
    return found
