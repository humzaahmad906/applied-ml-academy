# 5.31 Actor-Critic and PPO

REINFORCE plays a batch of whole episodes, takes one step, and throws everything away. If playing is slow, that is a terrible use of data. So the obvious idea is to take ten steps on each batch.

It goes wrong after the first one. This lesson shows why, and builds **PPO** (proximal policy optimization), the method that made reusing a batch practical. It needs two repairs: a way to learn from pieces of episodes, and a brake that stops the policy from running away from its own data.

By the end you will be able to:

- turn rewards and value estimates into advantages with GAE, on paper
- tell a task that ended from a clock that ran out
- explain all five cases of the clipped objective by their slope
- write PPO in one file, and test whether the clip helps

**You need:** lesson [5.30](30-policy-gradients.md), and the TD error from [5.13](../beginner/13-q-learning.md). **Time:** about 2 to 3 hours, plus training time on a CPU.

The code is in [`code/ppo_lab.py`](../code/ppo_lab.py).

## 1. The problem

Go back to the game with two actions, rewards 3 and 1, and chance 0.5 each. The baseline is 2, so the advantages are +1 and -1. We play a batch, and half of it is action 1.

After one large step, action 1 has chance 0.8. Now take a second step **on the same batch**. The slope for the logit of action 1 is $1 - 0.8 = 0.2$ when action 1 was taken, and $-0.8$ when action 2 was taken. The batch is still half and half:

$$
0.5 \times 0.2 \times 1 + 0.5 \times (-0.8) \times (-1) = 0.5
$$

The true gradient at 0.8 is $2 \times 0.8 \times 0.2 = 0.32$. Our estimate is more than half too large, and no amount of data fixes it. The batch shows action 2 in half of the plays, while the current policy would choose it in a fifth. **The data is stale.**

### Correct for it with a ratio

Each sample came up with the old chance. We want an average under the new chance. So weight each one by the **ratio**

$$
\rho = \frac{\pi_{\text{new}}(a \mid s)}{\pi_{\text{old}}(a \mid s)}
$$

Here the ratios are $0.8/0.5 = 1.6$ and $0.2/0.5 = 0.4$:

$$
0.5 \times 1.6 \times 0.2 \times 1 + 0.5 \times 0.4 \times (-0.8) \times (-1) = 0.16 + 0.16 = 0.32
$$

Correct again. This is called **importance sampling**. In code we maximise the average of $\rho A$. Its gradient is $\rho A\, \nabla \ln \pi_{\text{new}}$, and before the first step, where $\rho = 1$, that is exactly the policy gradient of lesson 5.30.

But with many states and steps the ratio repairs only the choice of action. Two things stay stale:

- **The states.** A changed policy visits other places. The batch says nothing about them.
- **The advantages.** They say how good an action was if the *old* policy carries on afterwards.

There is a third problem. If an action had an old chance of 0.01 and now has 0.5, its ratio is 50, and one sample outweighs all the others.

All three problems are small while the new policy stays **close** to the old one. That is the plan for PPO: reuse the batch, but only nearby.

## 2. The critic does two jobs

We train two networks. The **actor** is the policy. The **critic** predicts $V(s)$, the average return from a state. In lesson 5.30 it was only a baseline. Now it gets a second job: it stands in for the part of the episode that we have not seen.

After one step we know the reward and the state we reached. The critic guesses the rest. This gives an estimate of the advantage, which is the TD error of lesson 5.13 with $V$ in place of $Q$:

$$
\delta_t = r_{t+1} + \gamma V(s_{t+1}) - V(s_t)
$$

So we no longer wait for the end. We can play 128 steps in each of 8 copies of the world, stop in the middle of an episode, and learn.

This has a price. As a baseline, a bad critic could never bias the gradient. Now its guess is part of the *target*, and its mistakes do. An estimate that leans on the critic has little noise and some bias. An estimate that uses all the real rewards has much noise and no such bias.

## 3. GAE: a dial between the two

Look one step further before asking the critic. The advantage from two real rewards is

$$
r_{t+1} + \gamma r_{t+2} + \gamma^2 V(s_{t+2}) - V(s_t) = \delta_t + \gamma \delta_{t+1}
$$

To see it, write out the right side. $\delta_t$ contains $+\gamma V(s_{t+1})$, and $\gamma \delta_{t+1}$ contains $-\gamma V(s_{t+1})$. They cancel. The same happens for any length: the advantage from $n$ real rewards is a discounted sum of $n$ TD errors.

Which $n$ is best? **Generalized advantage estimation** (GAE, [Schulman and others, 2015](https://arxiv.org/abs/1506.02438)) averages all of them, and gives each longer one $\lambda$ times the weight of the one before. The sum folds up into

$$
A_t = \delta_t + \gamma\lambda\, \delta_{t+1} + (\gamma\lambda)^2 \delta_{t+2} + \dots = \delta_t + \gamma\lambda\, A_{t+1}
$$

- $\lambda = 0$ keeps only $\delta_t$: trust the critic after one step.
- $\lambda = 1$ makes all the critic's guesses in the middle cancel. If the episode ends inside the batch, that is $G_t - V(s_t)$, the estimate of the last lesson.

### Work one out by hand

Three steps on CartPole, reward 1 each. The critic said 2, 1.5 and 1. Then the pole fell. Take $\gamma = 0.9$ and $\lambda = 0.5$, so $\gamma\lambda = 0.45$.

After the fall there is nothing more to earn, so the next value of the last step is 0:

$$
\begin{aligned}
\delta_0 &= 1 + 0.9 \times 1.5 - 2 = 0.35 \\
\delta_1 &= 1 + 0.9 \times 1 - 1.5 = 0.4 \\
\delta_2 &= 1 + 0 - 1 = 0
\end{aligned}
$$

Now go backwards: $A_2 = 0$, then $A_1 = 0.4 + 0.45 \times 0 = 0.4$, then $A_0 = 0.35 + 0.45 \times 0.4 = 0.53$.

As a check, try $\lambda = 1$ for the first step: $0.35 + 0.9 \times 0.4 + 0 = 0.71$. The real return was $1 + 0.9 + 0.81 = 2.71$, and $2.71 - 2 = 0.71$. The same.

### The end, or only the end of our patience?

Now suppose the pole did *not* fall. The clock stopped the episode while everything was fine, and the critic gives the last state a value of 2. The rewards would have continued, so we keep that value:

$$
\delta_2 = 1 + 0.9 \times 2 - 1 = 1.8
$$

Then $A_2 = 1.8$, $A_1 = 0.4 + 0.45 \times 1.8 = 1.21$ and $A_0 = 0.35 + 0.45 \times 1.21 = 0.8945$.

Treat this as a fall, and the critic learns that a well-balanced pole is suddenly worth almost nothing. So the code needs **two** flags:

| What happened | `terminated` | `ended` | Next value | Running sum |
|---|---|---|---|---|
| The episode goes on | no | no | keep | continue |
| The pole fell, or the goal was reached | yes | yes | 0 | stop |
| The time limit | no | yes | keep | stop |

The sum must stop in both of the last two rows, because the next row of the batch belongs to a **new** episode.

```python
def compute_gae(rewards, values, next_values, terminated, ended, gamma=0.99, lam=0.95):
    advantages = torch.zeros_like(rewards)
    running = torch.zeros_like(rewards[0])
    for t in reversed(range(len(rewards))):
        error = rewards[t] + gamma * next_values[t] * (1 - terminated[t].float()) - values[t]
        running = error + gamma * lam * (1 - ended[t].float()) * running
        advantages[t] = running
    return advantages
```

`next_values[t]` must be the value of the state that step $t$ really reached. After a reset, the environment hands you the *first* state of the next episode. Use the value of that one by mistake, and nothing crashes. This is why `collect` stores the reached state before it calls `reset`.

The critic's target is $A_t + V(s_t)$, with the $V$ that was used during play. Its loss is the squared error.

## 4. The brake: a clipped objective

We want to maximise $\rho A$, but only near $\rho = 1$. [PPO](https://arxiv.org/abs/1707.06347) (Schulman and others, 2017) builds the limit into the objective:

$$
L = \min\Big(\rho A,\;\; \text{clip}(\rho,\, 1 - \epsilon,\, 1 + \epsilon)\, A\Big)
$$

`clip` pushes a number back into a range. With $\epsilon = 0.2$ the range is 0.8 to 1.2.

The formula looks strange until you ask one question in each case: **if the ratio changes a little, does the objective change?** If not, the slope is zero and this sample no longer pushes the policy.

![The clipped objective for a good and a bad action, with its flat parts](../images/clip-slopes.svg)

| Case | Ratio | $A$ | $\rho A$ | Clipped | Minimum | Slope |
|---|---|---|---|---|---|---|
| 1 | 1.5 | 2 | 3.0 | 2.4 | **2.4** | 0 |
| 2 | 1.1 | 2 | 2.2 | 2.2 | **2.2** | 2 |
| 3 | 0.5 | 2 | 1.0 | 1.6 | **1.0** | 2 |
| 4 | 1.5 | -1 | -1.5 | -1.2 | **-1.5** | -1 |
| 5 | 0.5 | -1 | -0.5 | -0.8 | **-0.8** | 0 |

1. A good action, already 50% more likely. Enough. Flat.
2. A good action, still inside the range. Keep raising it.
3. A good action that became *less* likely. That is a mistake, and we are far outside the range. The slope is still on, so the sample can pull the policy back.
4. A bad action that became more likely. The same, in the other direction: the slope lowers it.
5. A bad action, already half as likely. Enough. Flat.

Cases 3 and 4 are the reason for the **minimum**. With the clipped term alone, both would be flat, and a policy that moved the wrong way would get no signal to return. The rule in one sentence: *the push stops when we have gone far enough in the right direction, never when we have gone in the wrong one.*

```python
def ppo_loss(new_logp, old_logp, advantages, clip=0.2):
    ratio = torch.exp(new_logp - old_logp)
    limited = ratio.clamp(1 - clip, 1 + clip)
    return -torch.minimum(ratio * advantages, limited * advantages).mean()
```

> Run it yourself: `python code/ppo_lab.py sums`

It repeats the GAE sums and gets the five slopes from autograd. Compare them with the table.

### It is a brake, not a wall

Many texts say that PPO keeps the ratio between 0.8 and 1.2. It does not. A flat objective gives no push, but the ratio can still leave the range:

- One gradient step can jump from 1.1 to 1.6. The slope only vanishes *after* the jump.
- All states share the same weights. A sample in the flat part does not push, but the other samples move the network, and its ratio moves too.
- The entropy bonus of the next section is not clipped.

So **measure** how far the policy went. The usual number is an estimate of the KL divergence between the old and the new policy, taken over the actions in the batch:

$$
\text{KL} \approx \text{mean}\big((\rho - 1) - \ln \rho\big)
$$

At $\rho = 1$ it is 0, and it grows in both directions. For $\rho = 1.5$ it is $0.5 - 0.405 = 0.095$. For $\rho = 0.5$ it is $-0.5 + 0.693 = 0.193$. Many programs stop the current batch when this passes a limit. In our code that is `target_kl`.

## 5. The whole algorithm

One round of PPO:

1. Play a fixed number of steps in several copies of the world. Store states, actions, rewards, values and **the log-chances of the actions at that moment**.
2. Compute the advantages and the critic's targets, once.
3. Go over the batch several times in shuffled small batches. Minimise

$$
\text{loss} = \text{clipped loss} + 0.5 \times (V - \text{target})^2 - 0.01 \times \text{entropy}
$$

4. Throw the batch away.

![One round of PPO: the actor plays in eight worlds, the steps go into a batch, advantages are computed once, actor and critic are trained on small batches several times, and the batch is thrown away.](../images/ppo-parts.svg)

The actor stands at both ends: it makes the data and it is changed by them, and that is why the batch must go.

The **entropy** is high when the chances are even. Rewarding it a little keeps the policy from settling on one action too early. The weight is a choice. Too much, and the agent never commits.

The centre of `train_ppo` is short:

```python
logits, values = model(x[rows])
policy = torch.distributions.Categorical(logits=logits)
new_logp = policy.log_prob(actions[rows])
a = advantages[rows]
a = (a - a.mean()) / (a.std() + 1e-8)
value_loss = (values - targets[rows]).pow(2).mean()
entropy = policy.entropy().mean()
loss = (ppo_loss(new_logp, old_logp[rows], a, clip)
        + value_weight * value_loss - entropy_weight * entropy)
```

Four details that the formulas do not mention:

- **Advantages are scaled per small batch.** Lesson 5.30 warned against scaling inside an *episode*. Here the shuffled rows come from many episodes, so a good episode still stands out. But the subtraction can turn a small positive advantage negative.
- **Several worlds at once.** Eight copies in different moments of their episodes give a more varied batch than one long episode.
- **A quiet start.** The actor's last layer starts at 1% of its normal size, so the first policy is close to even chances.
- **Separate networks.** Actor and critic could share their first layers, which saves work with images. But then the value loss, whose size depends on the size of the returns, can drown the policy loss in the shared part.

Details like these matter. [Engstrom and others](https://arxiv.org/abs/2005.12729) studied extras of this kind and report that they are responsible for most of PPO's gain in reward over TRPO, the method before it. So when a paper says "we used PPO", ask which one. The post [*The 37 Implementation Details of PPO*](https://iclr-blog-track.github.io/2022/03/25/ppo-implementation-details/) lists them.

## 6. The tool at work

Do not ship our file. [Stable-Baselines3](https://github.com/DLR-RM/stable-baselines3) is a maintained library in PyTorch (version 2.9.2, checked on 23 December 2026). With the settings of our lab:

```python
env = make_vec_env("CartPole-v1", n_envs=8, seed=0)
model = PPO("MlpPolicy", env, learning_rate=rate, n_steps=128, batch_size=64, n_epochs=10,
            gamma=0.99, gae_lambda=0.95, clip_range=0.2, ent_coef=0.01, seed=0, device="cpu")
model.learn(total_timesteps=100_000)
```

Its [documentation](https://stable-baselines3.readthedocs.io/en/master/modules/ppo.html) says that PPO is meant to run mainly on the CPU when there is no convolutional network. With a small network, most of the time goes into playing.

The library is also our check. The starting weights and random draws differ, so no single run will match. Compare the ranges over five seeds:

> Run it yourself: `uv pip install gymnasium stable-baselines3`, then `python code/ppo_lab.py library`

If the library is clearly better at the same budget, look for a bug in our file before you invent another reason. If the ranges overlap, that is a good sign but no proof, because five seeds can hide a small mistake. The `sums` command is the stronger test of the parts it covers.

## 7. The lab: does the clip earn its place?

We compare three ways to use the same amount of play:

| Name | Steps on each batch of 1,024 | Clip |
|---|---|---|
| one step | 1, on the whole batch | none |
| no clip | 160 small ones (10 passes of 16) | none |
| PPO | 160 small ones (10 passes of 16) | 0.2 |

The first is REINFORCE with a critic that also fills in the unseen part. The second is the "obvious idea" from the start of this lesson, with the ratio but without the brake.

> Run it yourself: `python code/ppo_lab.py compare`

The rules are those of lesson 5.30: about 100,000 steps for every run, the same three learning rates for each version on two tuning seeds, five fresh seeds for the result, and 50 test episodes on new starts. That is 33 training runs, so try one first to see how long it takes. The learning rates matter here. With only one rate, you would test which version happens to like it.

The script prints the five scores, the mean with its 95% range, an exact p-value, and the largest KL of any round. The KL is measured before each small step. "One step" has only one, so its KL is always 0. Here that is expected, not the bug of section 8.

How to read it:

- **PPO above "one step":** reusing the batch paid off. This does not credit the clip yet, and the critic also got more steps.
- **PPO above "no clip", which has a much larger KL:** the brake did its job.
- **PPO equal to "no clip":** look at the learning rates that were chosen. A small rate also keeps the policy close, and then the clip has little left to do. That is a real result for this task. It says nothing about harder ones.
- **All near 500:** the task is too easy to separate them. Lower the number of steps for all three, and tune again.

## 8. Where it breaks

**The old log-chances are recomputed.** They must be stored during play. If you compute `old_logp` inside the update loop with the current network, the ratio is always 1. The clip never acts, the KL is always 0, and you are back to stale data without any correction. The loss looks normal. A KL of exactly 0 after the first small batch is the sign.

**KL grows, then the score falls.** The steps are too large. Lower the learning rate first, then use fewer passes or set `target_kl`. A smaller clip alone may not help, because the clip is not a wall.

**The critic knows nothing.** If its predictions are no better than one constant, the advantages are mostly noise. Compare its squared error with the spread of the targets before you change the actor.

**It still throws data away.** PPO reuses a batch for a few passes, not for hours. If each step in the world is costly, as with a real robot, methods with a replay buffer such as DQN can get more out of each step.

**The reward is wrong.** PPO will find what your reward pays for, which may not be what you meant. Lesson [7.36](../../07-llm-applications/advanced/36-grpo.md) shows how to attack your own reward first. It also uses the clip of this lesson, with a group of answers in place of the critic. PPO for language models is in course 6.

## Exercises

**1. The dial by hand.** Take the first GAE example, where the pole fell. Work out the three advantages for $\lambda = 0$ and for $\lambda = 1$. (Answer: 0.35, 0.4, 0 and 0.71, 0.4, 0.)

**2. The reset bug.** The clock stops an episode in a state worth 2. The code uses the first state of the next episode by mistake, and that one is worth 5. The reward is 1, $V(s_t) = 1$ and $\gamma = 0.9$. How wrong is the TD error? (Answer: $1 + 4.5 - 1 = 4.5$ instead of 1.8. It is 2.7 too high, and through the running sum it also reaches the steps before.)

**3. Without the minimum.** Replace the objective by the clipped term alone. Which of the five cases lose their slope? (Answer: cases 3 and 4, the two that pull the policy back.)

**4. Choose the action.** A batch has two samples, with ratios 1.5 and 0.5. Work out the KL estimate. The limit is 0.02. What do you do? (Answer: $(0.095 + 0.193)/2 = 0.144$. That is far above the limit, so stop using this batch and collect a new one.)

**5. In code.** Test $\lambda$ at 0, 0.95 and 1 with the rules of the lab. Before you run it, write down which one should suffer most early in training, when the critic knows nothing, and why.

## Check yourself

<details>
<summary>Why does the ratio not make it safe to reuse a batch a hundred times?</summary>

It corrects the choice of action only. The states and the advantages still belong to the old policy, and extreme ratios make the estimate very noisy.
</details>

<details>
<summary>An episode hits its time limit. Which flag is set, and what happens to the next value?</summary>

`ended` is set and `terminated` is not. The next value stays, because the task was not over. The running sum stops, because the next row belongs to another episode.
</details>

<details>
<summary>A good action has ratio 0.5. Does the clip switch off its push?</summary>

No. The minimum picks the unclipped term, so the slope is on and raises the chance again.
</details>

<details>
<summary>Your code clips at 0.2, but some ratios are 1.7. Is that a bug?</summary>

Not by itself. The clip removes the push. It does not limit the ratio. Check the KL to see if the policy as a whole moved too far.
</details>

## Summary

- After one update a batch is stale. A ratio corrects the choice of action, but not the states or the advantages, so the policy must stay close.
- GAE adds up TD errors. $\lambda$ sets how much we trust the critic.
- "The task is over" and "the episode stops here" are two facts. Mix them up and the critic learns something false.
- The clip removes the push once a sample has gone far enough in the right direction. It does not hold the policy in place, so watch the KL.
- Test the clip against the same method without it, with equal tuning.

**Next: [5.32 Continuous Actions: from DDPG to SAC](32-continuous-actions.md).** PPO throws its experience away after each update. For a robot arm that is expensive, so we look for a method that can learn from old steps.

## Further reading

- Schulman and others, [*Proximal Policy Optimization Algorithms*](https://arxiv.org/abs/1707.06347) (2017). Short and readable.
- Schulman and others, [*High-Dimensional Continuous Control Using Generalized Advantage Estimation*](https://arxiv.org/abs/1506.02438) (2015). The full argument for GAE.
- Huang and others, [*The 37 Implementation Details of Proximal Policy Optimization*](https://iclr-blog-track.github.io/2022/03/25/ppo-implementation-details/) (2022). Keep it open when you debug.
