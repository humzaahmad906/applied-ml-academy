# 12: Data Selection and Quality

Stanford slides: [Lecture 12, Data Selection and Quality](https://web.stanford.edu/class/cs329z/slides/lecture12.pdf)

## Why this matters

Making agent tasks and trajectories is now cheap. Deciding **which ones to keep** is the hard part. A good pipeline throws most of its data away, on purpose.

## The funnel

Candidate tasks → valid tasks → learnable tasks → rollouts → kept trajectories → final training mix.

Two targets:

- **Trajectories** feed SFT (the model imitates them).
- **Environments** (task + verifier) feed RL (the model practices).

Training data fails in three ways:

1. **Wrong signal:** a broken verifier, or a "success" that was really a hack.
2. **No signal:** the task is so easy or so hard that every attempt gets the same score.
3. **Redundant signal:** more of the same thing.

## Which tasks are worth training on?

A loop: filter broken tasks, run them to check they work, keep the ones the model *sometimes* solves, and re-select as the model gets better.

- **Fix broken tasks first.** When people reviewed SWE-bench, they flagged many tasks as unclear or with unfair tests. On the cleaned set (SWE-bench Verified), the same model scored about twice as high. Broken tasks hide ability and hand out wrong rewards.
- **Validate by running.** A task must fail on the starting code and pass with the reference solution, every time, in fresh containers. CodeMidas found a filtered 3,000-task set beat an unfiltered 8,000-task set.
- **Keep the "sometimes" tasks.** In GRPO, if every rollout for a prompt gets the same reward, the group advantage is zero and nothing is learned. DAPO's **dynamic sampling** drops those prompts. LEGO-RL kept only tasks solved 1 to 3 times out of 4. Without this screen, training did not improve.
- **Refresh the pool.** As the model gets better, more tasks become always-solved. WebRL generates new tasks from the agent's own failures, a self-growing curriculum.

```python
def learnable(task, policy, n=4):
    wins = sum(task.verify(policy.attempt(task)) for _ in range(n))
    return 0 < wins < n        # not always failing, not always passing
```

## Which trajectories are worth imitating?

Passing the tests does not make a trajectory a good example.

- **Audit successes for shortcuts.** Agents read solution files, edit tests, or dig in git history. A study found these hacks were rare but almost always "worked". Monitoring for them cut hacked successes to near zero and *raised* clean performance.
- **Judge the process, not just the outcome.** A successful run can include wasteful or risky steps. Scoring segments for usefulness and risk let a 10% subset beat training on every successful run.
- **Keep failures, labeled.** Failed runs often start well. Tag them as failures so the model learns the good early steps without copying the mistakes.
- **Blame the right steps.** In a failure, the last few steps are usually where it went wrong, not every step.

## More data or better data?

Two results seem to disagree:

- **LIMI:** 78 hand-picked trajectories beat 10,000 samples on a small agent benchmark. (Caveats: only 10 test tasks, and the gap shrank in other settings.)
- **Orchard:** with the model and recipe fixed, simply adding more trajectories helped more than any clever selection method.

They fit together: **filtering matters most when your pool is small. At large scale, a bigger, diverse set often wins.** And **diversity is what generalizes**: training on many environments and repos beats many examples from one.

## Checklist

1. Verify every task runs and its checker is fair.
2. Screen for difficulty. Keep the "sometimes solved".
3. Audit successes for hacks.
4. Keep failures, labeled.
5. Scale across diverse sources.

## Key takeaways

- The skill is in throwing data away well.
- Zero-variance tasks teach nothing in GRPO-style RL.
- A pass is not proof of a good trajectory.
- Small pools need careful filtering. Big pools need diversity.

## Try it

Take 20 tasks you can check automatically (for example 20 small coding problems with tests). Run a cheap model 4 times on each. Sort the tasks into "always fail", "sometimes", "always pass". Read two "always fail" tasks: is the task broken, or just hard? Read two passing trajectories: was any pass a shortcut?
