# 5.31 Continuous Actions: from DDPG to SAC

A motor does not take "left" or "right". It takes a number: this much torque, now. DQN cannot answer with such a number. PPO can, but it throws each batch away after a few passes.

This lesson builds an agent that gives numbers *and* reuses its old data. The policy climbs the critic, and we will see how it fools itself. Two repairs give **SAC** (soft actor-critic).

By the end you will be able to:

- explain why the max in DQN fails for a torque, and what replaces it
- show on paper why the smaller of two critics is used
- work out an entropy bonus, and say what it does to the best policy
- correct the density of a squashed bell curve, and spot code that forgets it
- choose between SAC and PPO

**You need:** the replay buffer, target network and Double DQN from [5.13](../beginner/13-q-learning.md), and the actor, critic and time limits from [5.30](30-ppo.md). **Time:** about 2.5 hours, plus training time on a CPU.

The code is in [`code/sac_lab.py`](../code/sac_lab.py).

## 1. The problem

A pole hangs from a motor. The agent must swing it up and hold it there. Each episode starts at a random angle. The state is three numbers: the cosine and sine of the angle, and the speed. The action is one number, a torque from -2 to 2. The motor is too weak to lift the pole directly, so the agent has to swing back and forth first. This is [Pendulum](https://gymnasium.farama.org/environments/classic_control/pendulum/) from Gymnasium (docs checked on 2026-12-23).

DQN trains toward $r + \gamma \max_{a'} Q(s', a')$. With a torque there are endlessly many actions, and no network has an output for each.

**The simple repair: cut the range into bins.** Say the value of a torque $a$ in some state is

$$
Q(a) = 1 - (a - 0.3)^2
$$

and we allow only -1, 0 and 1. The best bin is 0, with value 0.91. The best torque is 0.3, with value 1. Finer bins cost more outputs, and two things stay bad:

- **Bins multiply.** One joint with 11 levels needs 11 outputs. Seven joints together need $11^7 = 19{,}487{,}171$.
- **Bins do not know their neighbours.** Torque 0.2 and 0.3 do nearly the same, yet the network learns them as separate outputs.

For one or two joints, bins are fine.

## 2. Climb the critic

Make the action an *input*. The critic takes a state and an action, and returns one number $Q(s, a)$. This handles any torque, and similar torques get similar values.

But now we would have to search the whole range for the best action at every step. So we train a second network to know the answer. The **actor** $\mu_\theta(s)$ takes a state and returns one action. We want it to return the top of the critic's hill.

The critic is a network, so we can ask it for a slope: *if the torque were a little larger, would the value go up?* The chain rule carries this slope into the actor's weights:

$$
\nabla_\theta\, Q\big(s, \mu_\theta(s)\big) = \nabla_a Q(s, a)\Big|_{a = \mu_\theta(s)} \; \nabla_\theta\, \mu_\theta(s)
$$

This is the **deterministic policy gradient** ([Silver and others, 2014](https://proceedings.mlr.press/v32/silver14.html)).

### By hand

Take the hill from section 1. The actor has one weight, $\mu(s) = w s$. The state is $s = 2$, and $w$ starts at 0. The learning rate is 0.1.

- **Step 1.** The action is 0. The slope of $Q$ is $-2(a - 0.3) = 0.6$. The slope of the action for $w$ is $s = 2$. The product is $1.2$, so $w$ becomes $0.12$ and the action $0.24$.
- **Step 2.** The slope of $Q$ is $-2(0.24 - 0.3) = 0.12$. Times 2 is $0.24$, so $w$ becomes $0.144$ and the action $0.288$.

Two steps, and we are close to 0.3.

### Two ways to a gradient

In lesson 5.29 we sampled actions and pushed up the lucky ones. The score gave no hint about *direction*. Here the critic tells us which way to turn the knob. **But it is a slope of the critic, not of the world.** If the critic is wrong, the actor climbs the wrong hill, quickly and with confidence.

### DDPG

Put this next to the parts of DQN and you have **DDPG** ([Lillicrap and others, 2015](https://arxiv.org/abs/1509.02971)):

- **The critic's target** uses the actor in place of the max: $r + \gamma\, Q_{\text{old}}(s', \mu(s'))$.
- **A replay buffer.** The target asks what the *actor* would do next, not what was done. So the method is off-policy, and old steps stay useful.
- **Slow copies.** DQN refreshes its target network every few hundred steps. Here the copy moves a little at every step: $\text{old} \leftarrow (1 - \tau)\,\text{old} + \tau\,\text{new}$, with $\tau = 0.005$ in our code. DDPG keeps such a copy of the actor too, and uses it for $\mu(s')$ in the target. After $n$ steps, $0.995^n$ of the first copy is left. Half is gone after 138 steps.
- **Noise added by hand.** The actor always gives the same action for a state, so it never tries anything else. During play we add a little random torque.

## 3. The actor finds every mistake

In lesson 5.13, the max over noisy guesses was too optimistic. The max is gone, but the problem is not. The actor is *trained* to find the action with the highest guess. Wherever the critic has a bump that should not be there, the actor climbs it. The next target is then computed at that bump, and the mistake is passed back to earlier states.

Double DQN lets one network choose and the other score. Another way is to train two critics from different starting weights and believe the lower one. Here is why, with the example from 5.13.

Two actions are both worth 0. Each critic guesses $+1$ or $-1$ for each, with equal chance. Critic 1 chooses the action it likes best.

- **Critic 1's own score** for its choice is $+1$ in three of four cases. The average is $0.5$.
- **Critic 2's score** for that choice knows nothing about the choosing. It is $+1$ or $-1$ equally often, so the average is $0$.
- **The smaller of the two** is $+1$ only if both say $+1$. The chance is $\frac{3}{4} \times \frac{1}{2} = \frac{3}{8}$. The average is $\frac{3}{8} - \frac{5}{8} = -0.25$.

So the minimum is not correct either. It is too low. But the two mistakes do not behave the same way. An action with a value that is too *high* attracts the actor, and then the error enters the targets. An action with a value that is too *low* is avoided, so its error is less likely to spread. The [TD3 paper](https://arxiv.org/abs/1802.09477) (Fujimoto and others, 2018), which introduced this trick for actor-critic methods, gives this argument. In our example the two sets of guesses were independent. Real twin critics learn from the same data, so they share some mistakes, and the minimum cannot remove those.

TD3 adds two more repairs to DDPG. It updates the actor less often than the critics, so that the hill is in better shape. And it adds a little noise to the action inside the target, so that a narrow false peak counts for less.

## 4. Pay for randomness

The noise in DDPG is a setting, the same in every state. We would like the policy to decide for itself how random to be.

So let the actor output a *distribution*, and pay it for staying open to other actions. The **entropy** $H = -\mathbb{E}[\ln \pi(a \mid s)]$ is high when the policy is spread out. In PPO it was a small extra in the loss. In SAC it is part of the goal:

$$
J = \mathbb{E}\left[\sum_t \gamma^t \Big(r_{t+1} + \alpha\, H\big(\pi(\cdot \mid s_t)\big)\Big)\right]
$$

The number $\alpha$ is called the **temperature**. It is the price of randomness, in units of reward.

### By hand, with two actions

The values are $Q_1 = 1$ and $Q_2 = 0$. The policy takes action 1 with chance $p$. We maximise

$$
p \times 1 + (1 - p) \times 0 + \alpha\,\big(-p \ln p - (1-p) \ln (1-p)\big)
$$

The slope for $p$ is $1 - \alpha \ln \frac{p}{1-p}$. Set it to zero: $\ln \frac{p}{1-p} = \frac{1}{\alpha}$. That is a softmax over $Q/\alpha$.

| $\alpha$ | $p$ | Entropy | Reward part | Total |
|---|---|---|---|---|
| 1 | 0.731 | 0.582 | 0.731 | 1.313 |
| 0.2 | 0.993 | 0.040 | 0.993 | 1.001 |

With a high temperature, the agent takes the worse action in more than a quarter of the plays. With a low one it is nearly greedy. If the two values were equal, it would choose 50:50 at any temperature. **The policy is random where the choice does not matter, and firm where it does.**

### What it changes in the two losses

The critic's target gets the bonus of the next step. The action $a'$ is drawn fresh from the current policy:

$$
y = r + \gamma \Big( \min_{i=1,2} Q_{\text{old},i}(s', a') - \alpha \ln \pi(a' \mid s') \Big)
$$

Example: $r = 1$, $\gamma = 0.9$, the critics say 5 and 4, $\ln \pi = -1.2$ and $\alpha = 0.5$. The bracket is $4 + 0.6 = 4.6$, so $y = 1 + 4.14 = 5.14$. If the task really ended, the bracket counts as 0.

The actor climbs the critic, with the bonus: minimise $\alpha \ln \pi(a \mid s) - \min_i Q_i(s, a)$.

The slope must flow from the critic, through the sampled action, into the actor. A random draw blocks it. So we draw plain noise $\xi$ outside the network and compute $u = m + \sigma \xi$, which has a slope for the mean $m$ and the spread $\sigma$. In PyTorch this is `rsample()`. The function `sample()` cuts the slope, without a warning.

## 5. The squashed bell curve

A bell curve has no limits. A motor does. **Clipping is the simple way, and it hurts here.** Every draw above 1 becomes exactly 1. The critic's slope is lost there, because moving the draw from 3.7 to 3.6 changes nothing. So SAC bends the range instead. The action is

$$
a = \tanh(u)
$$

which always lies between -1 and 1. The world multiplies it by the largest torque.

But now $\ln \pi(a)$ is no longer the log-density of the bell curve. Squashing crowds the draws together near the limits, and there the density goes up.

![Two bell curves before the squashing, and the densities of the squashed actions](../images/squashed-bell-curve.svg)

**Derive the correction.** A thin slice of draws has width $du$ and holds the chance $N(u)\,du$. After squashing, the same draws lie in a slice of width $da$. No draw is lost, so $\pi(a)\,da = N(u)\,du$. The slope of $\tanh$ is $da/du = 1 - \tanh^2(u) = 1 - a^2$. Therefore

$$
\pi(a) = \frac{N(u)}{1 - a^2} \qquad\qquad \ln \pi(a) = \ln N(u) - \ln(1 - a^2)
$$

With several joints, add up the logs.

**By hand.** Mean 0, spread 1, and the draw is $u = 1$. The action is $0.762$, and $1 - a^2 = 0.420$. The bell curve gives $\ln N = -1.419$. The correction is $-\ln 0.420 = +0.868$, so $\ln \pi = -0.551$. At $u = 0$ the slope is 1 and nothing changes.

**What if you forget it?** The code runs. But the entropy of the plain bell curve grows without limit as the spread grows. So the agent collects a larger and larger bonus for a wide spread, while the real actions pile up at the two limits. The true entropy of an action between -1 and 1 can never be above $\ln 2 = 0.693$, which belongs to the even spread. If your log shows an entropy above that for one joint, look here first.

**What if you write it literally?** At $u = 10$, $\tanh(u)$ rounds to exactly 1 in 32-bit numbers, and the logarithm of 0 is minus infinity. This form is equal and safe:

$$
\ln\big(1 - \tanh^2(u)\big) = 2\,\big(\ln 2 - u - \ln(1 + e^{-2u})\big)
$$

At $u = 10$ this is about $-18.6$.

> Run it yourself: `python code/sac_lab.py sums`

It repeats the sums of sections 2 to 5 and prints both ways to write the correction.

## 6. Who sets the temperature?

$\alpha$ is in units of reward. Multiply all rewards by 10, and the same $\alpha$ matters ten times less. So a good value for one task is wrong for the next.

The [second SAC paper](https://arxiv.org/abs/1812.05905) turns it around. Choose the *entropy* you want, and let $\alpha$ follow. A common target is minus the number of joints. For one joint that is $-1$.

A negative entropy looks strange, but for densities it is normal. An even spread over a width $w$ has density $1/w$ and entropy $\ln w$. So $-1$ is an even spread over a width of $e^{-1} = 0.37$, out of a full range of 2. It is a rule of thumb, not a law.

The update is one line: minimise $-\ln \alpha \times \text{mean}(\ln \pi + \text{target})$, with no gradient into the policy.

Check the direction. Say the mean of $\ln \pi$ is $0.5$, so the entropy is $-0.5$. That is more random than the target of $-1$. The mean in the bracket is $0.5 - 1 = -0.5$, and the loss is $+0.5 \ln \alpha$. Minimising it lowers $\alpha$, so randomness pays less.

## 7. SAC in code

The actor returns an action and its log-density:

```python
def forward(self, obs):
    mean, log_std = self.net(obs).chunk(2, dim=-1)
    curve = torch.distributions.Normal(mean, log_std.clamp(-20, 2).exp())
    u = curve.rsample()                               # mean + std * noise, slope kept
    logp = (curve.log_prob(u) - log_slope_of_tanh(u)).sum(-1)
    return torch.tanh(u), logp
```

The two losses are the formulas from section 4:

```python
def critic_targets(actor, old_critics, batch, alpha, gamma):
    _, _, reward, next_obs, terminated = batch
    with torch.no_grad():
        next_action, logp = actor(next_obs)               # a fresh action, not a stored one
        value = old_critics(next_obs, next_action).min(0).values - alpha * logp
        return reward + gamma * (1 - terminated) * value


def actor_loss(actor, critics, obs, alpha):
    action, logp = actor(obs)
    return (alpha * logp - critics(obs, action).min(0).values).mean(), logp.detach()
```

After each step in the world, the loop draws one batch from the buffer and makes one update of the critics, the actor, $\alpha$ and the slow copies. Four details:

- **The actor's loss also fills the critics' gradients.** `critic_opt.zero_grad()` removes them before the next critic step.
- **`terminated` is always 0 here.** The pendulum has no ending, only a clock at 200 steps. So every target keeps its next value (lesson 5.13).
- **The first 1,000 actions are drawn evenly from the whole range,** so that the buffer starts with variety.
- **Tests use $\tanh$ of the mean, without noise.**

![The parts of SAC: an actor, two critics, slow copies of both critics, a buffer of old steps and a temperature alpha. The slow copies make the target for the critics, and the smaller critic value trains the actor.](../images/sac-parts.svg)

Unlike PPO, nothing is thrown away: the buffer feeds every update.

The small class `Pendulum` uses the equations of the Gymnasium version, so the lab needs no extra package.

> Run it yourself: `python code/sac_lab.py one`

It trains one agent and prints a test score every 2,000 steps. Rewards are never positive, so a score closer to 0 is better. Watch the entropy: it should drift toward the target of $-1$.

### The tool at work

[SAC in Stable-Baselines3](https://stable-baselines3.readthedocs.io/en/master/modules/sac.html) (version 2.9.2, docs checked on 2026-12-23) has all of this:

```python
model = SAC("MlpPolicy", gym.make("Pendulum-v1"), learning_rate=1e-3, seed=0, device="cpu")
model.learn(total_timesteps=20_000)
```

By default it tunes the temperature itself (`ent_coef="auto"`), and it accepts only continuous actions.

> Run it yourself: `uv pip install gymnasium stable-baselines3`, then `python code/sac_lab.py library`

## 8. The lab: which repair does the work?

SAC adds two things to DDPG: twin critics and the entropy term. Comparing only the two ends would not say which one helped. So we test all four combinations, and PPO.

| Agent | Critics | Exploration |
|---|---|---|
| slope only, one critic | 1 | fixed noise |
| slope only, twin | 2 | fixed noise |
| entropy, one critic | 1 | learned |
| SAC | 2 | learned |
| PPO, same steps | on-policy | learned spread |
| PPO, 10 times the steps | on-policy | learned spread |

The first is close to DDPG, but keeps no slow copy of the actor. The second is not full TD3, because two repairs from section 3 are missing.

> Run it yourself: `python code/sac_lab.py compare`

**What keeps it honest.** Each agent tries the same three learning rates on two tuning seeds. Five new seeds give the score. The test is 50 episodes from starts that training never used. The four replay agents see 20,000 steps each. PPO gets that budget once, and then ten times as much. It trains with its own settings, $\gamma = 0.95$ and rewards divided by 10, and is tested on the same full rewards. The script also prints the seconds per run.

The **value gap** is the critic's prediction for the starting states, minus the discounted reward that really followed. SAC's prediction also contains its entropy bonus. So compare one critic with two inside the same kind of agent, not across kinds.

**How to read it.**

- **The gap falls with twin critics, and the score rises:** too much optimism was hurting, and the minimum helped.
- **The gap falls, and the score stays:** the critic was wrong, but the order of the actions was still good enough.
- **Entropy helps only on some seeds:** look at the five scores. The gain can be fewer failures, not better successes.
- **PPO is behind at equal steps and level at ten times the steps:** that is the trade of section 9. Compare the seconds too.

Six agents give several comparisons, so do not celebrate a single p-value of 0.04.

## 9. SAC or PPO?

| Question | Points to SAC | Points to PPO |
|---|---|---|
| What is expensive? | each step in the world | the time of the learner |
| How many worlds at once? | one or a few | hundreds or thousands |
| Which actions? | continuous | any kind |
| Is there old data? | it can go into the buffer | it cannot be used |

The reason behind the first two rows is reuse. SAC draws each step from the buffer many times. PPO uses it for a few passes. With a real robot, reuse is worth a lot. If a simulator makes steps faster than you can learn from them, it is worth little. The [Stable-Baselines3 guide](https://stable-baselines3.readthedocs.io/en/master/guide/rl_tips.html) gives the same split: SAC, TD3 and relatives for one process, PPO for many (checked on 2026-12-23).

The border is moving. [FastTD3](https://arxiv.org/abs/2505.22642) (2025) runs TD3 with many parallel worlds, large batches and a critic that predicts a distribution, and reports that it solves a range of humanoid tasks in under three hours on one GPU. In the other direction, [XQC](https://arxiv.org/abs/2509.25174) (2025) builds on SAC, normalises inside the critic, and reports learning from fewer steps than earlier methods. Both reports come from the authors themselves.

## 10. Where it breaks

**The action limits are far too wide.** SAC starts by spreading its actions over the whole allowed range. If a task declares limits of -100 to 100 while useful actions lie between -3 and 3, SAC starts with wild movements. PPO starts with a bell curve of spread 1 and hardly notices. [Antonin Raffin](https://araffin.github.io/post/sac-massive-sim/) found this in a robot simulator where SAC had learned nothing and PPO worked. So plot the actions against the limits first.

**The actor sits at the limits.** Where $u$ is large, the slope of $\tanh$ is close to 0, and the actor hardly moves any more. Look at the share of actions beyond 0.99.

**The bonus becomes the goal.** Take a robot with several joints. With $\alpha = 0.2$, an entropy of 1 per step and $\gamma = 0.99$, staying alive for ever is worth $0.2 / 0.01 = 20$ without any reward. If the real prize is worth 5, the agent may prefer to wander. So judge the agent by reward alone.

**No contact with the world.** Off-policy sounds as if any old data would do. It will not. When the agent plays, a value that is too high is tried and corrected. Without play, nothing corrects it. That is lesson [5.41](../advanced/41-recorded-data-and-planning.md).

**A real machine.** Random torques can break things or hurt someone. Limits on speed and force belong outside the learned policy.

## Exercises

**1. One more step.** Continue section 2: the weight is 0.144. Work out the next weight and action. (Answer: the slope of $Q$ is $-2(0.288 - 0.3) = 0.024$. Times 2 is $0.048$. The weight becomes $0.1488$ and the action $0.2976$.)

**2. Three critics.** In section 3, take the smallest of three independent critics, where critic 1 still chooses. What is the average? (Answer: $+1$ needs all three: $\frac{3}{4} \times \frac{1}{2} \times \frac{1}{2} = \frac{3}{16}$. The average is $\frac{3}{16} - \frac{13}{16} = -0.625$. More critics mean more pessimism, not more truth.)

**3. Another temperature.** For $Q_1 = 1$ and $Q_2 = 0$, which $\alpha$ gives $p = 0.9$? (Answer: $\ln(0.9/0.1) = 2.197$, so $\alpha = 1/2.197 = 0.455$.)

**4. Find the bug.** A colleague stores each step's log-density and uses it in the critic's target. Why is that wrong? (Answer: the target needs a fresh action of the *current* policy at $s'$. The stored number belongs to an old policy and to $s$.)

**5. In code.** Remove the correction from `SquashedActor` and run `one`. Before you do, write down what the printed entropy should do. (Answer: it should climb above $\ln 2$ while $\alpha$ is still large. It can then stick near $3.42$. The code limits the log of the spread to 2, and a plain bell curve there has the entropy $1.42 + 2$. Beyond the limit, `clamp` passes no slope, so a falling $\alpha$ cannot pull the spread back.)

## Check yourself

<details>
<summary>Why may SAC reuse old steps when PPO may not?</summary>

A stored step says what the world did after an action. SAC's critic asks what the current policy would do next and draws that action fresh. PPO's gradient needs actions drawn from the current policy, or one close to it.
</details>

## Summary

- With continuous actions, the critic takes the action as an input, and the actor learns to climb it.
- The actor finds the critic's mistakes. The smaller of two critics keeps false peaks from spreading, at the price of values that are too low.
- The entropy term pays for randomness. The policy stays random where the choice does not matter.
- A squashed bell curve needs a corrected log-density, written in a form that cannot overflow.
- SAC gets more out of each step. PPO is hard to beat when steps are nearly free.

**Next: [5.32 A World to Learn In: Environments, Rewards and the Gap to Reality](32-environments-and-rewards.md).** You have the methods. In real work most of the time goes into the world they learn in, and there a small bonus can teach a cart to dance in front of the shelf.

## Further reading

- Haarnoja and others, [*Soft Actor-Critic Algorithms and Applications*](https://arxiv.org/abs/1812.05905) (2018). The version with the automatic temperature. The appendix has the squashing correction.
- Fujimoto and others, [*Addressing Function Approximation Error in Actor-Critic Methods*](https://arxiv.org/abs/1802.09477) (2018). TD3, with clear pictures of the optimism.
- [Spinning Up: Soft Actor-Critic](https://spinningup.openai.com/en/latest/algorithms/sac.html). A careful walk through the same equations with a fixed temperature.
