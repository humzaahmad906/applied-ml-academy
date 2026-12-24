# Report: a classifier for my own pictures

## Before training (fill this in before step 6)

| | |
|---|---|
| Date | |
| Three classes | |
| Photos, or pictures made with `draw`? | |
| Agreement with myself on 20 pictures | |
| Problems that `check` found, and what I did | |

**My pass mark.** The classifier names things that it has never seen better than the nearest mean colour does. And I can write one sentence about the new place that another person could check.

**What I expect in the new place, and why:**

| Floors, on validation | Right | Of |
|---|---|---|
| Always the most common class | | |
| Nearest mean colour | | |

Does the mean colour give one class away? What did I do about it?

## Training

| | |
|---|---|
| One batch: loss, and how many of 8 right | |
| Weights (`imagenet` or `none`) | |
| Chosen rate. Is it the smallest or largest of the three? | |
| Validation: right, of, range | |
| Limit for "not sure", and the rule that I used to choose it | |

## Every mistake on validation

| Photo | True | Named | Share | Cause: wrong label / bad photo / unlike all others / no idea | Repair |
|---|---|---|---|---|---|
| | | | | | |

How often did I go back to step 2 after this table?

## The test

| | Test things, known places | Test things, new place |
|---|---|---|
| Photos | | |
| Right | | |
| Range | | |
| Mean colour, right | | |
| Answered with the limit | | |
| Wrong among the answered | | |

How often was the test opened (see `test.json`)?

## In words

- Pass mark reached? Yes or no, and why:
- One sentence about the new place that another person could check:
- What this classifier must not be used for:
- What I would do next, and what would show that it helped:
