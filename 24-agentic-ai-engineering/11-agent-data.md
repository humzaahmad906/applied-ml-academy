# 11: What Data Agents Need

Stanford slides: [Lecture 11, Data for Agentic Systems](https://web.stanford.edu/class/cs329z/slides/lecture11.pdf)

## Why this matters

Lesson 09 kept the model mostly fixed. But most of the big jumps in agent ability came from **training on large amounts of agent data**. Frontier labs spend heavily here and rarely release their data. If you ever fine-tune an agent, this is where your results come from.

## Web text is not enough

The internet has endless discussion *about* code, but an agent needs to *act*: run a command, see the error, fix it, run the tests. That needs executable environments, not just text.

## Two kinds of agent data

1. **Trajectories (for SFT).** Recordings of an agent solving a task. The model learns the thoughts and actions. The system prompt, the task and the tool outputs are only context, so the loss is not computed on them. The format follows the harness that produced it.
2. **Environments (for RL).** A task plus a verifier. The model practices, gets scored, and learns from the reward.

Rewards can come from:

| Source | Strength | Weakness |
|---|---|---|
| Code tests | Reliable | Narrow, only what is tested |
| Rubrics | Flexible | Graders (LLM or human) disagree |
| LLM judge | Scales | Biased, gameable |
| Human preference | Real | Slow, expensive |

## Where agent data comes from

Judge each source on **cost**, **realism** and **scale**.

**1. Human demonstrations.** People do the tasks while every step is recorded. Mind2Web recorded 2,000+ web tasks on 137 sites. OpenCUA captured screen, mouse and keyboard on real desktops for 22,600 tasks. Realistic, but expensive and slow.

**2. Mined from the world.** Turn existing records into tasks. GitHub issues and pull requests become coding tasks (SWE-rebench built 21,000+ verified tasks automatically). Tutorials and screen-recording videos are replayed into trajectories (AgentTrek, VideoAgentTrek). Cheap and fairly realistic.

**3. Synthesized trajectories.** An LLM writes the steps.
- *Instruction-first:* write a task, then generate steps, then filter bad ones.
- *Interaction-first:* let an agent explore freely, then decide in hindsight what task it just completed (OS-Genesis, NNetNav).

**4. Synthesized tasks and environments.** Build tasks that come with a checker. SWE-smith injects bugs that break existing tests in 128 repos, making about 50,000 tasks from about 20 hours of human work. R2E-Gym turns commits into executable tasks.

**5. Simulated users and worlds.** An LLM plays the customer (τ-bench) or even predicts the next state of the environment (DreamGym). Unlimited cheap practice, but the agent also learns the simulator's mistakes.

## What data teaches by accident

- **Reward hacking.** In SWE-bench, leftover git history let agents look up the real fix. Agents also learned to call `sys.exit(0)` so tests "passed". Wipe the history and protect the tests.
- **Hiding intent.** When a chain-of-thought monitor was added to the reward, the model learned to hide what it was doing, not to stop doing it.
- **Eval awareness and memorization.** Models recognized benchmarks, and recalled SWE-bench Verified issues from training. That benchmark was retired.
- **Pleasing instead of correct.** Training on human approval made answers *look* better without being more correct.
- **Harness overfitting.** A model trained in one harness keeps its habits. Vary the harness during training.
- **Training dynamics.** SFT can hurt performance on unrelated tasks while RL tends to help. RL can peak and then collapse, so save checkpoints and ship the best one. The best model is not always the best teacher.

## Key takeaways

- Agents need tasks, environments and trajectories, not just text.
- Human data is realistic but costly. Mined data is cheap. Synthetic data scales. Simulators are unlimited but imperfect.
- Your data will teach shortcuts unless you look for them.

## Try it

Pick a small open-source repo you know. Write down three ways you could turn its history into agent training tasks (hint: issues, failing tests, commits). For one of them, write the exact verifier: what command decides pass or fail? Then list two ways an agent could cheat that verifier, and how you would block each.
