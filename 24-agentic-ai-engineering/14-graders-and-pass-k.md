# 14: Graders, LLM-as-Judge and pass@k

Stanford slides: [Lecture 15, LLM-as-Judge and Evaluation Infrastructure](https://web.stanford.edu/class/cs329z/slides/lecture15.pdf)

## Why this matters

A benchmark is only as good as its grader. Unit tests miss valid answers and reward bad ones. LLM judges have biases. And because agents are random, one run per task tells you very little.

## Why code checks are not enough

Code graders work great when there is one right answer: find a fact, fix a bug, place an order. But many agent tasks have many good answers, care about *how* the work was done, or deserve partial credit. Wrong graders distort scores both ways:

- **False negative:** an agent found a better solution than the reference, and the test failed it.
- **False positive:** a patch passed the targeted tests but broke other behavior that no test covered.

## Three kinds of grader

| Grader | Cost and speed | Strength | Weakness | Examples |
|---|---|---|---|---|
| Code | Cheap, fast | Reliable, repeatable | Rigid. Anything untested passes | SWE-bench, Terminal-Bench, OSWorld |
| Human | Expensive, slow | Most nuance | Hard to rerun, raters disagree | Chatbot Arena, GDPval |
| LLM judge | Medium, fast | Flexible, scales | Random, biased, must be calibrated | MT-Bench, AlpacaEval |

Any grader can look at the **final state** or at the **whole trajectory**.

**Combine them.** Use code where it works, an LLM judge where you must, and humans to spot-check and calibrate. You can require all checks to pass, or weight them against a threshold.

## How LLM judges evolved

1. **Replacing text metrics.** G-Eval asked GPT-4 to score with criteria and reasoning. It agreed with humans better than BLEU-style metrics, but preferred LLM-written text.
2. **Predicting human preference.** Reward models learned from human comparisons powered RLHF. MT-Bench found GPT-4 agreed with humans over 80% of the time, about as often as humans agree with each other. Prometheus showed an open model trained for rubric grading could get close to GPT-4.
3. **Judging actions.** Vision models judged web agents from screenshots. **Agent-as-a-Judge** lets the judge explore the workspace like an agent, and reached about 90% agreement with experts versus about 70% for a plain LLM judge.

**Pointwise** judging scores one answer alone. **Pairwise** asks which of two is better, which is often more stable.

## Judge biases, and fixes

- **Position bias:** favors the first (or second) answer. Fix: judge both orders and average. This bias is systematic, so more samples in the same order will not cancel it.
- **Length bias:** favors longer answers. Length-controlled AlpacaEval adjusts for length and matches human rankings better.
- **Self-preference:** favors its own model family's style. Use a different model as the judge.
- **Calibrate:** label 50 to 100 items yourself and check the judge's agreement before trusting it.

```text
You are grading a customer-support reply.
Rubric (score each 0 or 1):
1. Answers the customer's actual question.
2. Follows the refund policy below.
3. Does not promise anything the policy does not allow.
Policy: <policy text>
Reply: <reply>
Return JSON: {"scores": [..], "reason": "..."}
```

Short, checkable rubric items beat "rate quality from 1 to 10".

## Randomness: pass@k vs. pass^k

Agents give different results on each run, so report more than an average.

- **pass@k:** the chance that **at least one** of k tries succeeds. Use it when you can retry and a checker picks the winner (generate 5 patches, keep the one that passes tests).
- **pass^k:** the chance that **all** k tries succeed. Use it when every attempt touches a real user or the world (customer service, sending emails, buying things).

From n trials with c successes, unbiased estimates are:

```python
from math import comb

def pass_at_k(n, c, k):        # at least one of k succeeds
    return 1 - comb(n - c, k) / comb(n, k)

def pass_hat_k(n, c, k):       # all k succeed
    return comb(c, k) / comb(n, k)
```

Example: two agents both succeed 50% of the time. Agent A solves half the tasks every time and fails the rest every time. Agent B is a coin flip on every task. Their averages match, but B looks better on pass@k and worse on pass^k. Averages hide this. **Always report k and the number of trials n.**

## Key takeaways

- Code graders where possible, LLM judges where needed, humans to calibrate.
- Check every LLM judge against human labels and for position and length bias.
- Choose pass@k or pass^k based on how the agent will be deployed, and report both n and k.

## Try it

Take 30 outputs from any agent or chatbot you use. Write a 3-item rubric. Grade them yourself, then with an LLM judge, then with the judge again with the answer order swapped (for pairwise). Report agreement between you and the judge, and how often the swap flipped the verdict.
