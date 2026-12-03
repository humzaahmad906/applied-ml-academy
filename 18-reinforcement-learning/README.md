<p align="center">
  <img width="100%" src="images/banner.svg" alt="Reinforcement Learning Foundations cover">
</p>

<h1 align="center">Reinforcement Learning Foundations</h1>

<p align="center">Agents, rewards, and policies from the MDP up to PPO, the RL grounding that RLHF and GRPO assume but never teach. The bridge from deep learning to how LLMs are aligned.</p>

<p align="center">
  <img src="https://img.shields.io/badge/Course-18-10b981?style=for-the-badge" alt="">
  <img src="https://img.shields.io/badge/Lessons-7-0f172a?style=for-the-badge" alt="">
  <img src="https://img.shields.io/badge/Price-Free-brightgreen?style=for-the-badge" alt="">
</p>

<p align="center">
  <a href="#syllabus">Syllabus</a> · <a href="homework.md">Homework</a> · <a href="../projects/">Projects</a> · <a href="../README.md">All courses</a>
</p>

## Quick links

| Resource | Link |
| --- | --- |
| Start here | [The RL Problem](01-the-rl-problem.md) |
| Homework | [homework.md](homework.md) |
| Course map | [Overview diagram](#course-map) |
| Track | Machine Learning |
| Time | About 9 hours, self-paced |
| Level | Intermediate |

## About the course

Agents, rewards, and policies from the MDP up to PPO, the RL grounding that RLHF and GRPO assume but never teach. The bridge from deep learning to how LLMs are aligned.

## Who should join

- Software engineers moving into ML
- Data analysts who want to build models
- Anyone who wants to understand ML end to end

## Prerequisites

It helps to finish these courses first:

- [13. Deep Learning & Neural Nets](../13-deep-learning-foundations/)
- [14. PyTorch Essentials](../14-pytorch-essentials/)

## How to take the course

1. Read the lessons in order. Each one builds on the one before.
2. Type out and run every code example yourself.
3. After each lesson, do its task in [homework.md](homework.md). Keep your answers in your own GitHub repo.
4. When you finish, build one of the [projects](../projects/) that uses this course.
5. Learn in public: post what you built and what you learned.

## What you will be able to do

- Frame a decision problem as an MDP and reason about return, value, and the Bellman equation
- Implement Q-learning, DQN, REINFORCE, and PPO and know when each applies
- Explain advantage, baselines, and GAE, and why PPO's clip makes it the workhorse
- Connect RL to LLMs: the RLHF pipeline, GRPO, RLVR, and KL-to-reference

<a id="course-map"></a>
## Course map

<p align="center"><img width="100%" src="images/overview.svg" alt="Course map"></p>

<a id="syllabus"></a>
## Syllabus

- 18.1 [The RL Problem](01-the-rl-problem.md) - Supervised learning shows a model the right answer for every example.
- 18.2 [Value Functions and the Bellman Equation](02-value-functions-and-bellman.md) - The last lesson said the agent's job is to maximize expected return.
- 18.3 [Q-Learning and DQN](03-q-learning-and-dqn.md) - Value iteration solved the MDP, but it cheated: it needed the transition probabilities P and reward function R handed to it in advance.
- 18.4 [Policy Gradients](04-policy-gradients.md) - Value-based methods learn a Q function and read off a policy by taking argmax.
- 18.5 [Actor-Critic and PPO](05-actor-critic-and-ppo.md) - The last lesson ended on a cliffhanger: policy gradients need a baseline to tame their variance, the best baseline is V(s), and estimating V(s) means training a...
- 18.6 [RL for LLMs](06-rl-for-llms.md) - This is the lesson the whole course was built for.
- 18.7 [Project: Train an Agent from Scratch](07-project.md) - You've seen the ideas; now build one end to end.

## Homework

Every lesson ends with a practice task. They are collected in [homework.md](homework.md).

---

<p align="center"><a href="../17-experimentation-causal/">← Experimentation &amp; Causal Inference</a> · <a href="../README.md">All courses</a> · <a href="../19-nlp-with-transformers/">NLP with Transformers →</a></p>
