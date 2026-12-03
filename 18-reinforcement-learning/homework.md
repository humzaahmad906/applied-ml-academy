# Homework: Course 18, Reinforcement Learning Foundations

One block per lesson. Read the lesson first, then do the task.

## 01. The RL Problem

Lesson: [01-the-rl-problem.md](01-the-rl-problem.md)

1. Implement `discounted_return` above and compute the return for `rewards = [1, 1, 1, 1, 1]` at `γ = 0.5`, `0.9`, and `0.99`. Explain the trend in the three numbers.
2. A reward of `+10` arrives 20 steps in the future. At `γ = 0.9`, what is its present (discounted) value? At `γ = 0.99`? What does the gap tell you about choosing `γ`?
3. Write down the state, action, and reward for two problems you know (e.g., a thermostat, a game you play). For each, argue whether the state you chose is truly Markov — and if not, what you'd add to make it so.

## 02. Value Functions and the Bellman Equation

Lesson: [02-value-functions-and-bellman.md](02-value-functions-and-bellman.md)

1. Build a tiny 3-state MDP by hand (states A, B, C; C is terminal with reward 1). Define transitions and run the `value_iteration` function. Print `V` each sweep and watch it converge.
2. Set `γ = 0` and rerun. What do the values become, and why? Then set `γ = 0.99` and describe how the values far from the reward change.
3. Given a converged `V*`, write a few lines that extract the greedy policy (the best action in each state). Confirm it points "toward" the reward.
4. Explain in one sentence why knowing `Q*` frees you from needing `P`, but knowing `V*` does not.

## 03. Q-Learning and DQN

Lesson: [03-q-learning-and-dqn.md](03-q-learning-and-dqn.md)

1. Run the gridworld code. Print `Q[0,0]` every 200 episodes and watch value flow back from the goal. Then set `epsilon = 0` (no exploration) and explain why learning stalls or gets stuck.
2. Raise `gamma` to `0.999` and drop it to `0.5`. How does the learned start-state value change, and how does that match `γ^(steps to goal)`?
3. In the DQN sketch, delete the target network (use `q_net` for both prediction and target). Describe what could go wrong and why the frozen copy helps.
4. Explain in your own words why a replay buffer is only valid *because* Q-learning is off-policy.

## 04. Policy Gradients

Lesson: [04-policy-gradients.md](04-policy-gradients.md)

1. Implement `reinforce_update` and train `PolicyNet` on CartPole (`gym`/`gymnasium`). Plot episode reward over training — expect noisy but rising curves.
2. Replace reward-to-go `G_t` with the whole-episode return `R(τ)` for every step. Does learning get noisier or slower? Explain using the causality argument.
3. Add a constant baseline equal to the running mean of episode returns (`G_t − mean_return`). Compare the variance of the reward curve with and without it.
4. Explain in one sentence why subtracting a baseline that depends only on the *state* leaves the gradient unbiased, but a baseline that depended on the *action* would not.

## 05. Actor-Critic and PPO

Lesson: [05-actor-critic-and-ppo.md](05-actor-critic-and-ppo.md)

1. Extend your REINFORCE CartPole agent into A2C: add a critic head, replace `G_t` with the TD-error advantage, and train both. Compare stability against plain REINFORCE.
2. Swap the one-step advantage for `compute_gae`. Sweep `λ ∈ {0, 0.5, 0.95, 1.0}` and describe the effect on the reward curve's smoothness and final performance.
3. Implement `ppo_clip_loss` and run 4 epochs of minibatch updates per collected batch. Then set `eps` very large (e.g. `100`) to effectively disable clipping — what happens to training stability, and why?
4. Remove the entropy bonus. Does the policy converge faster or collapse to a suboptimal deterministic action? Relate this to exploration.

## 06. RL for LLMs

Lesson: [06-rl-for-llms.md](06-rl-for-llms.md)

1. Write out, for a specific example ("What is 17 × 23?"), the state, action, episode, and reward under RLVR. What exactly computes the reward, and why can't the model hack it?
2. Explain in your own words why removing the critic (GRPO) is *safe* — connect it back to the baseline argument from lesson 04 (why does subtracting the group mean leave the gradient unbiased?).
3. Set `β = 0` in `rlhf_reward` (no KL penalty) and describe the likely failure mode over a long training run. Then argue what setting `β` too *high* would cost.
4. For each of these tasks, decide whether RLHF, RLVR, or RLAIF fits best and justify: (a) writing an empathetic support reply, (b) solving competition math, (c) generating valid SQL that runs. Cross-reference the alignment chapter in the LLM Foundation-Model course.

## 07. Project: Train an Agent from Scratch

Lesson: [07-project.md](07-project.md)

1. Run the project as-is and reproduce the learning curve. Then raise `lr` to `3e-2` and trigger a reward collapse — observe it, then explain the mechanism.
2. Comment out the return-normalization line. How much less stable is training? Why does rescaling the return matter so much for the gradient?
3. Add an entropy bonus to the loss and tune its coefficient. Find a value that speeds learning and one that harms it, and explain the tradeoff.
4. Implement the PPO extension (clip + GAE, multiple epochs per batch) and compare sample efficiency (episodes-to-solve) against the REINFORCE baseline. Write two sentences connecting your result to why PPO/GRPO is the workhorse for LLMs.
