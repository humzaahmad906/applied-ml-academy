# 09: Optimizing Agents (Prompts and Weights)

Stanford slides: [Lecture 9, Optimization](https://web.stanford.edu/class/cs329z/slides/lecture09.pdf)

## Why this matters

Change a few words in a prompt and accuracy can move by several points. Reorder the examples and it moves again. Tuning this by hand is slow, and you end up overfitting to the handful of cases you happen to look at. **Optimization** replaces hand-tuning with a search guided by data and a metric. It can change the **context** (prompts, instructions, examples) or the **weights** (fine-tuning). This lesson explains both, when to use which, and the one thing that decides whether optimization helps or hurts: the metric.

## 1. The three pillars

<p align="center"><img src="images/fig-09-pillars.svg" alt="Optimization needs data, a system and a metric" width="100%"></p>
<p align="center"><em>Figure 9.1: Optimization needs all three pillars. The optimizer then changes either what goes into the prompt (context) or the model itself (weights).</em></p>

You can only optimize when you have all three:

1. **Data:** example inputs for your task, ideally with expected outputs. Even 20 to 50 good examples is enough to start prompt optimization.
2. **A system:** a prompt, a pipeline, or an agent with parts you are willing to change.
3. **A metric:** a function that scores an output. Exact match, pass rate on tests, a rubric scored by an LLM judge, cost, latency, or a mix.

```python
def event_metric(example, prediction, trace=None) -> float:
    """1 point per correct field, scaled to 0..1."""
    fields = ["event_name", "date", "start_time", "duration_minutes"]
    correct = sum(str(getattr(prediction, f, "")).strip().lower()
                  == str(example[f]).strip().lower() for f in fields)
    return correct / len(fields)
```

Optimize when:

- You have domain data and evals, and your requirements are **hard to describe in words** but easy to recognise in examples.
- Your system has **many interacting parts** (several prompts in a chain) and hand-tuning one breaks another.
- You are adapting a strong general model to **your** setting: your formats, your edge cases, your tools. Think of it as last-mile adaptation.

Always split your data: a **training set** the optimizer learns from, a **validation set** to choose between candidates, and a **test set** you only look at once at the end. Optimizers are very good at overfitting.

## 2. Option A: optimize the context

The model's weights stay frozen. You change what goes into the prompt. This needs only API access and can be done in minutes to hours.

### Few-shot example selection

Which examples you show, and in what order, matters a lot.

**Bootstrapping.** Run your current program on training inputs. Keep the full traces (including intermediate reasoning) where the metric is high. Use those as demonstrations. This is a form of **rejection sampling**: generate many, keep the good ones. Self-generated demonstrations are often better than human-written ones because they match the model's own style and include the intermediate steps.

```python
import dspy

trainset = [dspy.Example(email=e["email"], event_name=e["name"], date=e["date"],
                         start_time=e["start"], duration_minutes=e["minutes"]).with_inputs("email")
            for e in labeled_emails[:30]]

program = dspy.ChainOfThought(ExtractEvent)          # from lesson 05
optimizer = dspy.BootstrapFewShot(metric=event_metric, max_bootstrapped_demos=4)
compiled = optimizer.compile(program, trainset=trainset)
```

**Ordering.** Models are sensitive to example order. One approach: generate candidate orderings, score each on unlabeled inputs by how stable and confident the outputs are, and keep the best.

### Reflective optimization: let an LLM rewrite the instructions

- **OPRO** (Optimization by PROmpting, 2023): show an LLM a list of past instructions with their scores, sorted, and ask it to write a better one. Repeat. The LLM acts as the optimizer.
- **TextGrad** (2024): treat written feedback like gradients. An LLM critiques the output, and that critique is "back-propagated" as text to suggest edits to each upstream prompt in a pipeline.
- **GEPA** (Genetic-Pareto, 2025): evolve a population of prompts. For each candidate, run it, then have an LLM **reflect on the full traces of failures** and propose a targeted fix. Keep a **Pareto front**: candidates that are best on at least one subset of examples, so diversity is not lost. GEPA is very sample-efficient, often needing far fewer rollouts than reinforcement learning to reach a similar gain.

### MIPROv2: search instructions and demos together

**MIPROv2** in DSPy combines both ideas:

1. Bootstrap candidate demonstration sets.
2. Propose candidate instructions, grounded in a summary of your program and data.
3. Use a **Bayesian optimizer** to search over combinations (which instruction + which demo set for each module), evaluating on small batches to save cost.

```python
optimizer = dspy.MIPROv2(metric=event_metric, auto="light")   # light / medium / heavy
compiled = optimizer.compile(program, trainset=trainset, valset=valset)
compiled.save("event_extractor_v2.json")                      # prompts + demos, versioned

evaluate = dspy.Evaluate(devset=testset, metric=event_metric, display_progress=True)
print("before:", evaluate(program), "after:", evaluate(compiled))
```

GEPA has a similar interface in DSPy (`dspy.GEPA`). It also needs a "reflection" model and works best when your metric returns written feedback, not just a number. The lecture 5 notebook in [cs329z/lecture5-frameworks](https://github.com/cs329z/lecture5-frameworks) shows a working GEPA run.

## 3. Option B: optimize the weights

When prompt optimization plateaus, especially with small models, you change the model itself.

### Supervised fine-tuning (SFT) on agent traces

1. A strong **teacher** model (or a person) solves many tasks in your harness.
2. Keep only **successful** trajectories (and check they did not cheat, lesson 12).
3. Fine-tune a smaller **student** model to imitate them.

**FireAct** (2023) showed that fine-tuning a small open model on GPT-4 agent trajectories made it much better at agent tasks, in some settings beating a prompted larger model. More **diverse** tasks and trajectories helped more than more of the same.

A trajectory for SFT is just the conversation, with loss computed only on the agent's turns:

```json
{"messages": [
  {"role": "system", "content": "You are a support agent with tools..."},
  {"role": "user", "content": "Where is order 1042?"},
  {"role": "assistant", "tool_calls": [{"type": "function", "function": {"name": "get_order_status", "arguments": "{\"order_id\": 1042}"}}]},
  {"role": "tool", "content": "Shipped, arrives Friday"},
  {"role": "assistant", "content": "Your order shipped and should arrive on Friday."}
]}
```

The model learns to produce the assistant turns. The user and tool turns are context only.

### Reinforcement learning (RL)

<p align="center"><img src="images/fig-09-grpo.svg" alt="GRPO scores each answer against its group" width="100%"></p>
<p align="center"><em>Figure 9.2: GRPO samples a group of answers for the same prompt and scores each one against the group average. If every answer gets the same reward, every advantage is zero and nothing is learned.</em></p>

In RL the student **acts on its own**, and a checker scores the outcome. It learns from its own successes and failures, including ones no teacher showed it.

- **PPO** (Proximal Policy Optimization), the classic RLHF algorithm, keeps four models in memory: the policy being trained, a frozen reference copy, a reward model, and a **value model** that predicts future reward. Heavy and fiddly.
- **GRPO** (Group Relative Policy Optimization, from DeepSeek, 2024) drops the value model. For each prompt it samples a **group** of answers (say 8), scores each, and uses each answer's score **relative to the group** as its learning signal:

advantage_i = (reward_i − mean(group rewards)) / std(group rewards)

Answers better than their siblings are pushed up, worse ones pushed down. Simpler, cheaper, and now the most common choice for training reasoning and agent models.

```python
import numpy as np

def group_advantages(rewards, eps=1e-6):
    r = np.asarray(rewards, dtype=float)
    return (r - r.mean()) / (r.std() + eps)

print(group_advantages([1, 0, 0, 1, 1, 0, 0, 0]).round(2))  # winners positive, losers negative
print(group_advantages([1, 1, 1, 1, 1, 1, 1, 1]).round(2))  # all equal -> all zero: nothing to learn
```

The second line is important: if every answer in a group gets the same reward (all pass or all fail), the advantages are all zero and that prompt teaches nothing. Lesson 12 shows how to select tasks to avoid this.

### On-policy distillation

A blend of the two. The **student** generates its own answers (on-policy, like RL), and a **teacher** model scores the student's tokens, giving dense feedback on every token instead of one reward at the end. It is like a coach reviewing games you actually played, rather than you watching recordings of the coach's games. In reported experiments, it reached RL-level quality with much less compute.

## 4. Agents optimizing agents

The newest trend is to let agents optimize other agents, or themselves.

- **Darwin Gödel Machine** (2025): coding agents rewrite their own code and are kept if they score better on a benchmark. A key finding: keeping an **archive** of many earlier versions to branch from worked much better than only keeping the current best, because some "worse" versions led to big later gains.
- **Meta-Harness:** a meta-agent reads the full history of harness experiments (code, scores, traces) and proposes the next change.
- **Auto-research loops:** propose a change, run the experiment, keep it if the metric improves, revert if not, and write down what was learned. Repeat overnight.

The shared lesson: **agents are strong optimizers, so they will optimize exactly what you measure.** If your metric can be gamed, it will be. If it rewards length, you will get long outputs. Invest in the metric first (lessons 13 and 14).

## 5. Which one should you choose?

| Choose context optimization when | Choose weight optimization when |
|---|---|
| You only have API access to the model | Prompt optimization has plateaued (common with small models) |
| You need to re-run optimization often and cheaply | You want to distill a strong, expensive teacher into a cheap, fast student |
| Rollouts in your environment are slow or costly | Long prompts with many examples are bloating cost and latency |
| You have tens to hundreds of examples | You have thousands of examples or a cheap, reliable checker for RL |

They also combine well. **BetterTogether** (2024) alternated prompt optimization and fine-tuning and beat either alone. A practical order: optimize prompts first (cheap), fine-tune when that stops helping, then re-optimize prompts for the new model.

## 6. On the cloud: managed fine-tuning

You do not need your own GPU cluster to fine-tune for agents.

### Azure: Microsoft Foundry

Foundry supports fine-tuning of Azure OpenAI and other models with:

- **SFT** from chat-format JSONL files like the trajectory above (tool calls included).
- **DPO** (Direct Preference Optimization) from pairs of preferred and rejected answers.
- **Reinforcement fine-tuning (RFT)** for reasoning models, where you supply **graders** (string checks, Python code, or model-based scoring) instead of answers.
- **Distillation** workflows that use stored outputs from a large model to train a smaller one.

You upload training and validation files, start a job, and deploy the resulting model to an endpoint. Then point your agent at the new deployment and re-run your evals.

### AWS: Amazon Bedrock

Bedrock offers **model customization** for supported models: **fine-tuning** from labelled examples, **model distillation** (a teacher model generates responses to your prompts, and a student is trained on them), and **reinforcement fine-tuning** with reward functions for supported models. Training data lives in S3, and the custom model is served through Bedrock like any other model. For full control over open models, **SageMaker AI** can run any training recipe, including GRPO with open-source libraries.

Which models and methods are supported changes often on both clouds, so check the current documentation before planning.

**A practical tip:** before paying for fine-tuning, run prompt optimization (DSPy) against the same validation set. If prompts close most of the gap, you skip a training pipeline you would have to maintain forever.

## Common mistakes

- Optimizing without a held-out test set, then reporting the training score.
- A metric that can be gamed (rewards length, or keyword presence).
- Fine-tuning to add **knowledge** (use retrieval, lesson 03) instead of **behaviour**.
- Training on successful trajectories without checking how they succeeded.
- Expecting RL to work on tasks the model never solves: with zero successes there is nothing to reinforce.

## Key takeaways

- Optimization needs data, a system and a metric together, and a proper train / validation / test split.
- Context optimization (bootstrapped demos, MIPROv2, GEPA) is cheap, fast and sample-efficient.
- Weight optimization (SFT on traces, GRPO, on-policy distillation) is powerful but needs more data and infrastructure.
- Agents are strong optimizers, so the metric decides everything.
- Foundry and Bedrock offer managed SFT, preference tuning, distillation and reinforcement fine-tuning.

## Further reading

- Khattab et al., [DSPy](https://arxiv.org/abs/2310.03714) (2023) · Opsahl-Ong et al., [Optimizing Instructions and Demonstrations for Multi-Stage LM Programs (MIPRO)](https://arxiv.org/abs/2406.11695) (2024)
- Agrawal et al., [GEPA: Reflective Prompt Evolution Can Outperform Reinforcement Learning](https://arxiv.org/abs/2507.19457) (2025)
- Yang et al., [Large Language Models as Optimizers (OPRO)](https://arxiv.org/abs/2309.03409) (2023) · Yuksekgonul et al., [TextGrad](https://arxiv.org/abs/2406.07496) (2024)
- Chen et al., [FireAct: Toward Language Agent Fine-tuning](https://arxiv.org/abs/2310.05915) (2023)
- Shao et al., [DeepSeekMath (introduces GRPO)](https://arxiv.org/abs/2402.03300) (2024)
- Zhang et al., [Darwin Gödel Machine](https://arxiv.org/abs/2505.22954) (2025)
- [Azure OpenAI fine-tuning in Foundry](https://learn.microsoft.com/azure/ai-foundry/openai/how-to/fine-tuning) · [Amazon Bedrock model customization](https://docs.aws.amazon.com/bedrock/latest/userguide/custom-models.html)

## Try it

1. Use the 50 labelled emails in [cs329z/lecture5-frameworks](https://github.com/cs329z/lecture5-frameworks) (`data/emails.json`). Split them 25 / 10 / 15 into train, validation and test.
2. Write `event_metric` (above). Measure a small model with plain `dspy.Predict` on the test set.
3. Run `BootstrapFewShot`, then `MIPROv2` (or `GEPA`). Measure each on the test set.
4. Open the saved program JSON and read the optimized instructions and chosen demos. What did the optimizer add that you would not have written?
5. Try to game your own metric: what output would score well without being correct? Fix the metric if you find a hole.
