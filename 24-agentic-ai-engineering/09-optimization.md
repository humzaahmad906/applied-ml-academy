# 09: Optimizing Agents (Prompts and Weights)

Stanford slides: [Lecture 9, Optimization](https://web.stanford.edu/class/cs329z/slides/lecture09.pdf)

## Why this matters

Changing a few words in a prompt can move accuracy by several points. Tuning by hand is slow and you overfit to the examples you happen to look at. Optimization does this tuning automatically, from data and a metric.

## When to optimize

You need all three pillars:

1. **Data:** examples of your task.
2. **A system:** a prompt, a pipeline or an agent.
3. **A metric:** something that scores outputs (exact match, pass rate, a judge, cost, latency).

Optimize when you have domain data and evals, when the requirements are hard to put into words, or when many parts interact and hand-tuning each one is hopeless. Think of it as "last-mile adaptation" of a strong general model to your setting.

## Option A: optimize the context (prompts)

The weights stay frozen. You change what goes into the prompt.

**Few-shot selection.** Which examples you show, and in what order, matters a lot. Two ideas:

- **Bootstrapping:** run your program on training inputs, keep the traces that score well (rejection sampling), and use them as demonstrations. These self-made examples can beat human-written ones. This is what DSPy's `BootstrapFewShot` does.
- **Order:** score candidate orderings on unlabeled data and pick a stable one.

**Reflective optimization.** An LLM improves the instructions.

- **OPRO:** show the LLM past instructions with their scores and ask for a better one.
- **TextGrad:** pass written feedback backwards through a multi-step system, like gradients.
- **GEPA:** evolve prompts with a genetic search, keep a Pareto front of the best ones, and let the LLM reflect on failures to propose edits. Very sample-efficient.

**MIPROv2** (in DSPy) combines both: bootstrap demos, propose instructions grounded in the program and data, then search the best combination with a Bayesian model on small batches.

```python
import dspy
# Sketch only: see the lecture 5 notebook for the exact, working call.
optimizer = dspy.GEPA(metric=my_metric, auto="light", reflection_lm=dspy.LM("openai/gpt-4o"))
better_program = optimizer.compile(program, trainset=train, valset=dev)
```

## Option B: optimize the weights

**Supervised fine-tuning (SFT) on agent traces.** A strong teacher model solves many tasks. You train a smaller student on the successful trajectories. FireAct showed a 13B model trained on GPT-4 traces could beat a prompted GPT-3.5. Variety of tasks and environments matters.

**Reinforcement learning (RL).** The student acts, and a checker scores the result.

- **PPO:** the classic. Needs four models in memory and a value model. Heavy.
- **GRPO:** sample a group of answers per prompt, score each, and use the score relative to the group average as the signal. No value model. Simpler and now very common.

**On-policy distillation.** The student writes its own answers, and the teacher scores each token. Like a coach reviewing games you played, not games you watched. Often more efficient than RL.

## Agents optimizing agents

- **Darwin Gödel Machine:** agents rewrite their own code. Keeping an archive of older versions to branch from was key.
- **Meta-Harness:** a meta-agent reads all past results and decides what to change in the harness next.
- **Auto-research loops:** propose a change, run the experiment, keep it if it helps, revert if not, log what was learned.

The lesson: agents are good optimizers, so **the metric is the thing you must get right**. They will optimize exactly what you measure.

## Which one to choose?

| Choose prompt optimization when | Choose weight optimization when |
|---|---|
| You only have API access | Prompt optimization has plateaued (common with small models) |
| You need to re-run often and cheaply | You have a strong teacher to distill into a cheap student |
| Environment rollouts are costly | Long prompts are bloating the context |
| You have tens to hundreds of examples | You have thousands of examples |

You can also alternate: prompts, then weights, then prompts again (BetterTogether).

## Key takeaways

- Optimization needs data, a system and a metric together.
- Prompt methods are cheap and sample-efficient. Weight methods are powerful but data-hungry.
- GRPO and on-policy distillation are the current weight-training workhorses.
- An optimizer is only as good as the metric guiding it.

## Try it

Using the event-extraction data in [cs329z/lecture5-frameworks](https://github.com/cs329z/lecture5-frameworks) (50 labeled emails), write a metric that gives credit for each correct field. Measure a small model with a plain `dspy.Predict`. Then run `dspy.GEPA` or `dspy.MIPROv2` and measure again on a held-out split. Report before and after, and read the final optimized prompt. What did it add?
