# 5.26 Policy Gradients Derived

In the last lesson the agent learned a value for every action and then took the best one. The policy was only a by-product. In this lesson we train the policy itself: a network that takes a state and gives a chance for each action.

The score depends on what the world does, and we cannot differentiate the world. A short derivation gets around that, and we will do every line of it. PPO is built on it.

By the end you will be able to:

- derive the policy gradient from a blank page, and say where the world drops out
- prove that reward-to-go and a baseline do not change the average gradient
- work out the mean and the variance of the estimate by hand
- build REINFORCE and test it without fooling yourself

**You need:** returns and values from [5.24](24-values-and-bellman.md), the CartPole task from [5.25](25-q-learning.md), and the softmax gradient from [5.3](03-many-classes.md). **Time:** about 2 hours, plus training time on a CPU.

The code is in [`code/pg_lab.py`](code/pg_lab.py).

## 1. The problem

Play rock-paper-scissors against someone who watches you. You must choose a rule and stick to it. A win is +1, a loss is -1, a draw is 0.

Q-learning ends with a rule of the form "in this state, take the action with the highest value". Here that means one fixed move. Say it is rock. Your opponent plays paper every time, and you score -1 per game. Paper and scissors go the same way. **Every fixed choice loses every game.**

Now let the rule be a set of chances. With rock 0.5, paper 0.25 and scissors 0.25, the opponent still plays paper. You lose with rock, draw with paper and win with scissors:

$$
0.5 \times (-1) + 0.25 \times 0 + 0.25 \times 1 = -0.25
$$

Better, but still losing. With one third each, the sum is 0 against any move. The best policy here is random, and no `argmax` can express it.

There are two more reasons to learn the policy directly:

- **Actions can be continuous.** A steering angle has no list to take a maximum over. A network can still output the mean and spread of a bell curve, and we draw the angle from it.
- **It trains what we use.** Small errors in Q can flip an `argmax`. When a policy's weights move a little, its chances move a little.

## 2. A policy we can differentiate

The network with weights $\theta$ takes a state and gives one number per action, the logits. Softmax turns them into chances $\pi_\theta(a \mid s)$. The agent *samples* its action, so it explores by itself as long as no chance has gone to zero.

One episode is a list of states, actions and rewards. We call it $\tau$, and its total reward $R(\tau)$. As in lesson 5.24, $r_{t+1}$ is the reward that follows action $a_t$. The number we want to push up is the average over all episodes that this policy can produce:

$$
J(\theta) = \sum_\tau P_\theta(\tau)\, R(\tau)
$$

We cannot simply backpropagate through the reward. It is a number from a simulator, or from the real world, and it carries no gradient. We could nudge each weight and play again, but that is the slow method from lesson [5.2](02-gradient-engine.md), and now luck changes the score far more than a tiny nudge does.

## 3. The derivation

Take it one line at a time. Only $P_\theta(\tau)$ depends on the weights. $R(\tau)$ is a fixed number for a given episode. So the gradient goes inside the sum:

$$
\nabla J = \sum_\tau \nabla P_\theta(\tau)\, R(\tau)
$$

This is not an average any more, because $\nabla P$ is not a chance. We cannot estimate it by playing. We need the factor $P_\theta(\tau)$ back.

**The trick.** The chain rule says that $\nabla \ln P = \nabla P / P$. Turn it around: $\nabla P = P\, \nabla \ln P$. Put that in:

$$
\nabla J = \sum_\tau P_\theta(\tau)\, \nabla \ln P_\theta(\tau)\, R(\tau)
$$

That is an average again. So we can play some episodes, compute $\nabla \ln P_\theta(\tau)\, R(\tau)$ for each, and take the mean.

**The world drops out.** What is the chance of an episode? The start state, then in turn the policy's choice and the world's answer:

$$
P_\theta(\tau) = P(s_0) \prod_t \pi_\theta(a_t \mid s_t)\, P(s_{t+1} \mid s_t, a_t)
$$

The logarithm turns the product into a sum:

$$
\ln P_\theta(\tau) = \ln P(s_0) + \sum_t \ln \pi_\theta(a_t \mid s_t) + \sum_t \ln P(s_{t+1} \mid s_t, a_t)
$$

Now differentiate with respect to $\theta$. The first and the last part do not contain $\theta$, so their gradient is **zero**. Not small, zero. What is left is our own network:

$$
\nabla J = \mathbb{E}_\tau\left[\sum_t \nabla \ln \pi_\theta(a_t \mid s_t)\, R(\tau)\right]
$$

The unknown world still matters, because it decides which episodes we see and what they pay. But we never need its formula.

**Read it as an instruction.** $\nabla \ln \pi_\theta(a_t \mid s_t)$ is the direction that makes the chosen action more likely. Multiply it by the score of the episode. A high score gives a strong push, a low score a weak one, a negative score pushes the other way.

One warning. This looks like the classifier loss from lesson 5.3, with the taken action as the label. But the "labels" were drawn from the model itself, so the formula only holds for episodes played by the **current** policy. After one update, the old episodes come from another policy. That is why each batch is used once and thrown away. Lesson 5.27 is about getting around this.

## 4. Work one out by hand

One state, two actions, one step. Both actions have chance 0.5. Action 1 pays 3 and action 2 pays 1. We look at the gradient for the logit of action 1.

From lesson 5.3, the slope of $\ln \pi(a)$ for logit 1 is "one if action 1 was taken, minus its chance":

- action 1 was taken: $1 - 0.5 = 0.5$
- action 2 was taken: $0 - 0.5 = -0.5$

Multiply each by its reward. An episode gives $0.5 \times 3 = 1.5$ or $-0.5 \times 1 = -0.5$. The average is

$$
0.5 \times 1.5 + 0.5 \times (-0.5) = 0.5
$$

**Is that right?** Here we can check it directly. $J = 3p + 1(1-p) = 1 + 2p$, and the slope of $p$ for its logit is $p(1-p)$. So $\nabla J = 2 \times 0.5 \times 0.5 = 0.5$. The same.

Now the spread. The two samples, 1.5 and -0.5, are each a distance 1 from the mean, so the variance is 1. The noise is twice as large as the thing we measure.

Averaging $n$ episodes divides the variance by $n$. To bring the typical error down to 0.05, a tenth of the true value, we need $\sqrt{1/n} = 0.05$, so $n = 400$ episodes. That is for one weight and a game of one step. **This noise is the main weakness of the method.** The next two sections cut it down without changing the mean.

## 5. Cut one: only count what comes after

In our formula each action is multiplied by the reward of the *whole* episode. But an action at step 50 cannot change the reward at step 10. Crediting it with that reward only adds noise.

**Proof that we may drop it.** Take an earlier reward $r$ and a later action $a_t$. When the agent stands in $s_t$, that reward has already been paid. It is a fixed number. So we average over the choice of $a_t$ alone:

$$
\sum_a \pi(a \mid s_t)\, \nabla \ln \pi(a \mid s_t)\, r
= r \sum_a \nabla \pi(a \mid s_t)
= r\, \nabla \sum_a \pi(a \mid s_t)
= r\, \nabla 1 = 0
$$

The first step uses the trick backwards. The last one holds because chances always add up to 1. Remember this line. **The slope of the log-chance averages to zero in every state.** We need it again in a moment.

So each action only gets the rewards that follow it, called the **reward-to-go**. That is the return $G_t$ from lesson 5.24:

$$
\nabla J = \mathbb{E}\left[\sum_t \nabla \ln \pi_\theta(a_t \mid s_t)\, G_t\right]
$$

**A small lie about the discount.** With a discount $\gamma$ below 1, the exact gradient of the discounted return has an extra $\gamma^t$ in front of step $t$. Almost all code leaves it out. At $\gamma = 0.99$, step 100 would count only $0.99^{100} = 0.366$ as much as step 0, and we want good behaviour late in an episode too. So with $\gamma < 1$, the usual update is not exactly the gradient of the discounted return. In that role, $\gamma$ is a setting that trades some bias for less noise. With $\gamma = 1$ both formulas agree.

## 6. Cut two: compare with a baseline

In the hand example both rewards were positive. So action 2, the worse one, is still pushed *up* each time it is taken. The mean only comes out right because action 1 is pushed up harder.

Better to ask: was this return higher than usual? Subtract a **baseline** $b(s)$, a number that depends on the state but not on the action:

$$
\nabla J = \mathbb{E}\left[\sum_t \nabla \ln \pi_\theta(a_t \mid s_t)\, \big(G_t - b(s_t)\big)\right]
$$

**Proof that the mean stays the same.** We subtracted $\nabla \ln \pi(a_t \mid s_t)\, b(s_t)$. In a given state, $b(s_t)$ is a fixed number, exactly like the old reward $r$ above. The same line gives $b(s_t) \times \nabla 1 = 0$.

The proof puts no condition on $b$ except that the action does not enter it. **Even a bad baseline is unbiased.** It can only be useless or noisy, never wrong on average.

**By hand.** Use $b = 2$, the average reward. An episode now gives

- action 1: $0.5 \times (3 - 2) = 0.5$
- action 2: $-0.5 \times (1 - 2) = 0.5$

The mean is still 0.5 and the variance is **0**. Whichever action we draw, the update is perfect.

### Which baseline?

The usual choice is $V(s)$, the average return from that state. Then the weight becomes

$$
A(s, a) = Q(s, a) - V(s)
$$

which is called the **advantage**: how much better is this action than what the policy usually gets here? $G_t - V(s_t)$ is a noisy sample of it.

$V$ usually helps a lot. But "usually" is the honest word, as one example shows. Keep the rewards 3 and 1, and let action 1 have chance 0.9. The average reward is $0.9 \times 3 + 0.1 \times 1 = 2.8$. The slopes are $0.1$ and $-0.9$.

| Baseline | Sample if action 1 | Sample if action 2 | Mean | Variance |
|---|---|---|---|---|
| 0 | 0.30 | -0.90 | 0.18 | 0.1296 |
| 2.8 (the average) | 0.02 | 1.62 | 0.18 | 0.2304 |
| 1.2 | 0.18 | 0.18 | 0.18 | 0 |

For the first row, the mean is $0.9 \times 0.30 - 0.1 \times 0.90 = 0.18$, and the variance is $0.9 \times 0.09 + 0.1 \times 0.81 - 0.18^2 = 0.1296$.

Here the average is a *worse* baseline than none. The rare action has a large slope, and we made its weight larger. The best constant is 1.2, and exercise 3 derives it. When returns are far from zero, $V$ removes a large shared part, and that usually matters more than this effect. Still, measure it.

## 7. Build it

### First without any sampling

If a game is small enough, we can list every episode with its chance. Then the mean and the variance of the estimate are exact sums, and a mistake cannot hide in noise.

The game in the script has two steps, three states and one random move. There are only six possible episodes. `expected_return` writes $J$ as a plain sum, so autograd can differentiate it, the world's chances included. `estimator` uses our formula, which never touches those chances:

```python
def score(logits, state, action):
    """Gradient of log pi(action | state): one-hot minus probability, in one row."""
    g = torch.zeros_like(logits)
    g[state] = -logits[state].softmax(0)
    g[state, action] += 1
    return g
```

```python
for t, (s, a, _) in enumerate(steps):
    weight = sum(rewards) if weighting == "whole" else sum(rewards[t:])
    if weighting == "value":
        weight = weight - v[s]
    g += score(logits, s, a) * weight
```

> Run it yourself: `python pg_lab.py exact`

It compares the mean of the estimate with the gradient from autograd for three weights: the whole reward, the reward-to-go, and the reward-to-go minus the value. The proofs say that all three errors must be at the level of rounding. If one is not, there is a bug in the code or in the proof. Then compare the three variances.

### Then CartPole

On a real task we sample. A backward loop gives the reward-to-go:

```python
def rewards_to_go(rewards, gamma):
    out, g = np.zeros(len(rewards), dtype=np.float32), 0.0
    for t in reversed(range(len(rewards))):
        g = rewards[t] + gamma * g
        out[t] = g
    return torch.from_numpy(out)
```

PyTorch minimises a loss, so we need a number whose gradient is *minus* our estimate:

```python
def policy_loss(policy, obs, actions, weights, episodes):
    """Its gradient is minus the policy gradient estimate, averaged over episodes."""
    logp = policy(obs).log_softmax(-1).gather(-1, actions[:, None]).squeeze(-1)
    return -(logp * weights).sum() / episodes
```

Only the *gradient* of this number means something. The data changes after every update, so its value can rise while the agent improves. Watch the return instead.

The loop is **REINFORCE**, published by [Williams in 1992](https://link.springer.com/article/10.1007/BF00992696): play some episodes, compute the weights, take one step, throw the episodes away. Three details in `train` are easy to get wrong:

- **The weights carry no gradient.** They come from `rewards_to_go` and a `no_grad` block. If gradient flowed into the value network from the policy loss, it would learn to please the policy instead of predicting returns.
- **The baseline comes from earlier batches.** We subtract first and fit the value network after. A baseline fitted on this very batch has seen the actions it judges, so the proof no longer holds exactly.
- **The time limit.** CartPole stops after 500 steps even if the pole still stands. Lesson 5.25 said to keep the next value there. Plain REINFORCE has no next value, so all three versions count only the rewards inside the limit. That is a slightly different goal, but the same one for all three. The learned baseline cannot see the clock, so it is not perfect. By section 6 that adds no bias. In lesson 5.27 the critic becomes part of the target, and then we must handle the limit properly.

### What people use at work

`torch.distributions.Categorical(logits=...)` gives you `sample()` and `log_prob()`, and `Normal` does the same for continuous actions. Plain REINFORCE is mostly a teaching tool. Its formula lives on inside PPO, and in the loss of GRPO in lesson [7.18](../07-llm-applications/18-grpo.md).

## 8. The lab

### Part 1: how noisy is the gradient?

A learning curve mixes many things. So first freeze one policy and ask one question: how much does the gradient jump between batches?

> Run it yourself: `python pg_lab.py variance`

For an untrained and a part-trained policy, it plays 100 batches of 8 episodes. For each batch it computes the gradient with four weights: whole reward, reward-to-go, reward-to-go minus one mean, and reward-to-go minus a learned value. Three things keep the test fair:

- All four use the **same** episodes, so luck in the play is shared.
- The baselines were fitted on 100 other episodes and then frozen.
- The discount is 1. With a smaller one, the whole reward and the reward-to-go would aim at different gradients.

The script prints the total variance over all weights, and the squared length of the mean gradient. Read the two together. The measured mean still contains noise of about the variance divided by 100, so if its squared length is not clearly larger than that, the true gradient is lost in the noise.

If the learned baseline has a clearly lower variance than the single mean, it knows something about the state. If any baseline is *worse* than none, think of the table in section 6, and check the fit.

### Part 2: does it learn better?

> Run it yourself: `python pg_lab.py train`

It trains with no baseline, a mean and a learned value. The rules:

- **Same budget.** Every run stops after about 100,000 steps in the world. Counting episodes would be unfair, because a good agent has longer ones.
- **Same tuning effort.** Each version tries the same three learning rates on seeds 100 and 101. The best one is then trained on seeds 0 to 4. The tuning seeds are never reported.
- **Separate test.** Each final policy plays 50 new episodes from fixed starts. Training returns are not the score.
- **The unit is the training run,** not the episode.

The script prints all five scores, the mean and a 95% range, $\pm\, 2.776\, s / \sqrt{5}$ for spread $s$. The 2.776 replaces the usual 1.96 because five numbers give only a rough spread. Scores stop at 500, so if several runs reach that limit, trust the list more than the range.

It also gives an exact p-value with a permutation test (lesson 2.26). Ten runs can be split into two groups of five in 252 ways. So even if every run of one version beats every run of the other, the smallest possible p-value is $2/252 = 0.008$. Five seeds can show a large difference and nothing finer.

How to read it:

- **Learned value clearly ahead:** less noise paid off as learning.
- **Lower variance in part 1, but no gain here:** the task may be easy enough that noise was not the limit. Report that.
- **One seed fails, four succeed:** show it. The mean hides it.

## 9. Where it breaks

**Scaling the returns inside each episode.** You will see this line in many tutorials: subtract the episode's mean return and divide by its spread. Take a poor episode with reward-to-go 3, 2, 1 and a great one with 30, 20, 10. The first has mean 2 and spread 1, the second mean 20 and spread 10. After scaling, **both are 1, 0, -1.** The information about which episode was good is gone. Every episode, even a perfect one, now punishes its last actions. If a value network also learns these numbers as targets, the same state gets a different target in each episode.

If you want to scale, do it over a whole batch of many episodes. All six numbers together have mean 11 and spread 11.7. The poor episode becomes about -0.68, -0.77, -0.85 and the great one 1.62, 0.77, -0.09. The difference between them survives.

**A step that is too large.** Here a damaged policy collects the next batch. If it now plays one action almost always, it no longer tries the others and may never recover. A sudden fall in the policy's entropy, while the return does not rise, is a warning.

**Rare rewards.** If no episode in the batch gets any reward, every weight without a baseline is 0, and so is the gradient. The method can only make lucky successes more common. It needs some to start with.

**The wrong sign.** Without the minus in `policy_loss`, nothing crashes, and the agent learns to fail. Test the loss on the two-action game first, where you know the answer.

## Exercises

**1. By hand.** Rewards 3 and 1 again, but action 1 has chance 0.8. Work out the true gradient for logit 1, and the variance without a baseline and with $b = 2$. (Answer: gradient $2 \times 0.8 \times 0.2 = 0.32$. Without: samples 0.6 and -0.8, variance $0.288 + 0.128 - 0.1024 = 0.3136$. With: samples 0.2 and 0.8, variance $0.032 + 0.128 - 0.1024 = 0.0576$.)

**2. A baseline that cheats.** Somebody uses $b(s, a) = Q(s, a)$, to remove even more variance. What is the average update in the two-action game? (Answer: every weight is 0, so the update is always 0. No variance and no learning. The baseline must not depend on the action, unless you add the missing part back.)

**3. The best constant.** Let $g$ be the slope and $R$ the reward. Find the $b$ that gives the lowest variance, and check it against the 1.2 in section 6. (Answer: the mean does not depend on $b$, so minimise $\mathbb{E}[g^2 (R-b)^2]$. Setting its slope to zero gives $b = \mathbb{E}[g^2 R] / \mathbb{E}[g^2]$. With chances 0.9 and 0.1: $(0.9 \times 0.01 \times 3 + 0.1 \times 0.81 \times 1) / (0.9 \times 0.01 + 0.1 \times 0.81) = 0.108 / 0.09 = 1.2$.)

**4. Continuous actions.** The policy draws $a$ from a bell curve with mean $\mu$ and spread $\sigma$. Show that $\nabla_\mu \ln \pi = (a - \mu)/\sigma^2$. Work out the update for $\mu = 0$, $a = 0.5$, weight 2, with $\sigma = 1$ and with $\sigma = 0.5$. (Answer: only $-(a-\mu)^2 / 2\sigma^2$ depends on $\mu$, and its slope is $(a-\mu)/\sigma^2$. The updates are 1 and 4. As the policy becomes more certain, its gradients grow.)

**5. In code.** Add an option to `train` that scales the reward-to-go inside each episode. Write down what you expect, then test it with the same rates and seeds as the others.

## Check yourself

<details>
<summary>Why does the policy gradient need no model of the world?</summary>

The chance of an episode is a product of policy terms and world terms. The logarithm makes it a sum, and the world terms do not contain the weights, so their gradient is zero. The world still acts through the episodes we sample.
</details>

<details>
<summary>Which single fact proves both the reward-to-go and the baseline?</summary>

In every state, the slope of the log-chance averages to zero over the policy's own choices, because the chances always add up to 1. Any factor that is fixed before the action is drawn can be added or removed.
</details>

<details>
<summary>Can a badly trained value network make the gradient wrong on average?</summary>

Not as a baseline, if it was fitted on other data and the full return is used. It can raise the variance. Once it also replaces part of the return, as in the next lesson, its mistakes do cause bias.
</details>

## Summary

- $\nabla P = P\, \nabla \ln P$ turns the gradient of an average into an average that we can sample. The world's chances have zero gradient.
- Reward-to-go and a state baseline leave the mean unchanged, because the slope of the log-chance averages to zero.
- A baseline usually lowers the variance a lot, but not always. Measure it at a fixed policy.
- Scale returns over a batch, never inside one episode.
- Compare methods with equal steps, equal tuning and several seeds, and show every seed.

**Next: [5.27 Actor-critic and PPO](27-ppo.md).** We stop waiting for the end of the episode, and learn how to take many steps on one batch without breaking the policy.

## Further reading

- Williams, [*Simple Statistical Gradient-Following Algorithms for Connectionist Reinforcement Learning*](https://link.springer.com/article/10.1007/BF00992696) (1992). The original REINFORCE paper.
- Sutton and Barto, [*Reinforcement Learning: An Introduction*](http://incompleteideas.net/book/the-book-2nd.html), second edition. Free online. Chapter 13 covers policy gradients.
- [Spinning Up: Intro to Policy Optimization](https://spinningup.openai.com/en/latest/spinningup/rl_intro3.html). The same derivation with short code.
