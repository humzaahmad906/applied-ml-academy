# 5.41 Learning from Recordings, and Planning Ahead

Every agent so far learned by trying things and failing. A hospital or a public road does not allow that. What such places do have is a log: what people saw, what they did, what happened.

This lesson asks two questions. What can you learn from a log, without playing? And if you can learn how the world *works*, can you think before you act?

By the end you will be able to:

- clone a behaviour, and explain why a clone drifts off the road
- show by hand why Q-learning on a log can invent values without limit
- write the conservative penalty, and connect it to a classifier you already know
- say how a wrong model misleads a planner
- run a tree search on paper, and explain what MuZero changed

**You need:** values from [5.12](../beginner/12-values-and-bellman.md), Q-learning and its optimism from [5.13](../beginner/13-q-learning.md), and the actor and critic from [5.31](../intermediate/31-continuous-actions.md). **Time:** about 2.5 hours.

The code is in [`code/offline_rl_lab.py`](../code/offline_rl_lab.py). It uses the grid of lesson 5.12, so the scores are exact and everything runs in minutes.

## 1. The simplest method: copy

You have recordings of a good driver: thousands of pairs (state, action). Treat the action as a label and train a classifier. This is **behaviour cloning**. It needs no rewards, no critic and no world.

It has three limits. Two are easy to see:

- **A clone copies the mistakes too.** It imitates what was done, not what was good.
- **A clone can average.** Half the drivers pass a tree on the left (-1), half on the right (+1). With squared error, the best single answer is 0: straight into the tree. The cure is to predict a distribution with several peaks, for example with the generators of lesson [5.39](39-image-and-video-generation.md). Lesson [5.42](42-world-models-and-robots.md) shows this on robots.

The third is harder to see.

### The drift

A classifier with 1% error on held-out pairs sounds excellent. Now let it drive for 100 steps. Say that after one mistake the car is off the road, in a state that no recording contains. There the clone has no idea, and it stays lost.

The chance to be on the road after 100 steps is $0.99^{100} = 0.366$. The expected number of lost steps is

$$
\sum_{t=1}^{100} (1 - 0.99^t) = 100 - 62.8 = 37.2
$$

Drive for 200 steps, and it is 114.3. Twice the steps, three times the loss.

A driver who makes the same 1% of mistakes, but corrects each in the next step, loses 1 step in 100 and 2 in 200.

**So the error rate was not the problem. The problem is that a mistake changes which states come next.** The training set holds the states of the expert. The clone must act in the states of the clone. With error rate $\epsilon$ and $T$ steps, the extra cost can grow like $\epsilon T^2$ and not like $\epsilon T$, as [Ross, Gordon and Bagnell](https://arxiv.org/abs/1011.0686) explain.

## 2. DAgger: ask the expert where the clone ends up

The cure follows from the diagnosis. Collect labels in the states that the *clone* visits:

1. Train a clone on the recordings.
2. Let the clone act, and record the states it reaches.
3. Ask the expert: what would you have done here?
4. Add these pairs to the data, train again, and repeat.

This is **DAgger**, for *dataset aggregation*, from the same paper. Step 3 shows how to get back on the road, which a perfect driver never demonstrates.

The price: a half-trained clone has to act, and the expert must answer for states they are not in, which is hard for a human. A cheaper relative is to shake the *expert* a little during the recording. Then the recordings contain recoveries from the start.

> Run it yourself: `python code/offline_rl_lab.py drift`

An 8 by 8 grid. The hand slips: one move in five is random. We compare a clone of calm demonstrations (no slips in the recording), a clone of shaky demonstrations, and DAgger. Each gets the same number of expert labels. DAgger's first round is a shaky demonstration, and after that the clone walks. The score is the exact value of the start cell, over 20 seeds.

- **If calm is worst:** the recording shows one path, and slips lead away from it.
- **If shaky is as good as DAgger:** the slips of the expert already reached the states that matter. Choose shaky recordings then, because no clone has to act.
- **If DAgger is ahead:** the clone gets lost in places that a shaken expert never reaches.

## 3. Better than the recording

Now suppose the log also contains **rewards**. Then we can hope for more.

Two recorded walks, with $\gamma = 0.9$:

- Walk 1: from A to B, then to a small prize of 1.
- Walk 2: from C to B, then to a large prize of 10.

Nobody ever walked from A to the large prize. A clone standing in B sees two recordings and takes each with chance one half. From A it earns $0.9 \times 5.5 = 4.95$ on average.

Q-learning reads the same log step by step. In B, "large prize" is worth 10. So going from A to B is worth $0.9 \times 10 = 9$. The best route from A joins the first half of one recording to the second half of another. This is called **stitching**, and it is the main promise of **offline reinforcement learning**: learn the best policy that the log can support, without any new play.

Q-learning is off-policy (lesson 5.13). So load the log into the replay buffer and train?

## 4. The values explode

Look at the target once more: $r + \gamma \max_{a'} Q(s', a')$. The max runs over *all* actions, also those that nobody tried in $s'$. For them, the network returns a number anyway. It is a guess, carried over from other states and actions.

In lesson 5.13, a guess that was too high did not last. The agent liked the action, tried it, and saw what really happened. **Offline, nobody ever tries it.** The guess stays, the max picks it because it is high, and it flows into every state before it.

### By hand

One state $s$. The recorded action leads back to $s$ with reward 0, so the true value is 0. A second action was never recorded. The network has found that values rise in its direction, and always puts it 1 above the recorded one. Start with $Q(s, \text{recorded}) = 1$ and $\gamma = 0.9$. Each refresh gives

$$
Q \leftarrow 0 + 0.9 \times (Q + 1): \qquad 1 \to 1.8 \to 2.52 \to 3.168 \to \dots \to 9
$$

The limit solves $Q = 0.9(Q + 1)$. With $\gamma = 0.99$ it would be 99.

If the untried action sits 20% above instead of 1 above, each refresh multiplies by $0.9 \times 1.2 = 1.08$, and there is no limit at all.

Three remarks:

- **Longer training does not help.** The error comes from the gap in the data.
- **The loss does not show it.** The network agrees with its own targets.
- **An actor makes it worse.** The one of lesson 5.31 climbs the critic, straight out of the data.

## 5. A conservative repair

We cannot learn the truth about untried actions. We can decide to be careful with them. **Conservative Q-learning** ([CQL, Kumar and others, 2020](https://arxiv.org/abs/2006.04779)) adds a penalty to the usual loss:

$$
\text{loss} = \text{TD loss} + \alpha\, \underbrace{\Big( \ln \sum_a e^{Q(s, a)} \;-\; Q(s, a_{\text{log}}) \Big)}_{\text{penalty}}
$$

The first part is a soft version of the max over all actions, the second the value of the recorded action. (This $\alpha$ is a weight, not the temperature of lesson 5.31.)

You have met this formula. It is the **cross-entropy** of lesson [5.4](../beginner/04-many-classes.md), with the Q values as logits and the recorded action as the label. So its slope is known: softmax minus one-hot. Actions with high values are pushed down, and the recorded one is lifted.

### By hand

The recorded action has value 1, an untried one has value 3. We use a step size of 0.5 and leave out the TD loss.

| Step | Softmax (recorded, untried) | New values |
|---|---|---|
| 1 | 0.119, 0.881 | $1 + 0.5 \times 0.881 = 1.44$ and $3 - 0.5 \times 0.881 = 2.56$ |
| 2 | 0.246, 0.754 | 1.82 and 2.18 |
| 3 | 0.410, 0.590 | 2.11 and 1.89 |

After three steps the order has turned.

In real training, the TD loss pulls the recorded action back toward its target. Nothing pulls the untried one back up. **Doubt goes against the actions that have no evidence.**

What does $\alpha$ do? At 0 we have plain Q-learning. If it is huge, only the cross-entropy counts, and the method is a clone. So $\alpha$ is a dial between "trust the values" and "copy the log".

Do not read the result as a fair price. The penalty also lifts recorded actions. The paper's guarantee is about the average value under the learned policy, with a large enough $\alpha$, and not about each single number.

### Two other ways to be careful

- **Hold the actor near the log.** Add a cloning term to the actor's loss: climb the critic, but pay for each step away from the recorded action. [Fujimoto and Gu](https://arxiv.org/abs/2106.06860) did this with TD3 and little else, and report results level with more complicated methods.
- **Never ask about other actions.** [Implicit Q-learning](https://arxiv.org/abs/2110.06169) estimates "what a good recorded action gives here" from recorded actions only.

Newer methods often change what stands for "near the log". [Flow Q-learning](https://arxiv.org/abs/2502.02538) (2025) uses a flow-matching model, so that several different good actions are not squeezed into one hill.

### First ask if you need it

A clone is simpler, and it is hard to beat on clean expert data. Kumar and others [compared the two](https://arxiv.org/abs/2204.05618). They name the cases for offline RL: rare rewards, or a noisy log, above all in long tasks.

## 6. The lab: which log can you trust?

> Run it yourself: `python code/offline_rl_lab.py logs`

The 5 by 5 grid with slip 0.1. Three recorders write a log: one nearly perfect, one half good and half random, one random. Each writes 300 or 3,000 steps. Four learners read it:

- **clone**
- **plain Q**: Q-learning on the log. A table does not guess, so we give each untried action a random number between 0 and 1. It stands in for what a network would say
- **conservative Q**: the same guesses, with the penalty
- **seen actions only**: the max may use only actions that were tried in that state

Each policy then gets its exact value in the true grid, over 20 seeds. The second number is what the learner *promised* for its policy, minus what the policy is truly worth.

**Predict first.** Which log is best for a clone, and which for plain Q?

**How to read it.**

- **If plain Q does worse on the nearly perfect log than on the random one:** a good recorder tries few actions, so more guesses remain. Variety then counts for more than quality.
- **If plain Q does well on the large random log:** every action was tried, and no guess is left. The trouble was missing coverage.
- **If the clone is no better than its recorder:** it never looks at the reward.
- **If a careful method passes the recorder's own value:** that is stitching.
- **If plain Q promises far more than the truth:** that is section 4 at work. If conservative Q does, there is a second reason: its penalty also lifts the recorded actions. A careful policy can still come with a wrong promise.

With a real log you see only the promise. That is the hardest part: you cannot play to choose $\alpha$, and the loss does not rank policies. You can reweight the recorded returns by how likely your policy was to take the same actions (lesson [4.37](../../04-machine-learning/advanced/37-bandits.md)). Over many steps this falls apart: with a ratio of 2 at each step, one episode of 20 steps gets the weight $2^{20} = 1{,}048{,}576$. So plan a small, supervised trial, with the clone as the baseline to beat.

### The tool at work

[d3rlpy](https://github.com/takuseno/d3rlpy) is a library for offline RL (version 2.8.1, checked on 2026-12-23). It has cloning, CQL, IQL and TD3 with the cloning term:

```python
dataset = d3rlpy.dataset.MDPDataset(obs, actions, rewards, terminals, timeouts)
agent = d3rlpy.algos.DiscreteCQLConfig(alpha=1.0).create(device="cpu")
agent.fit(dataset, n_steps=10_000)
```

`terminals` and `timeouts` are the two kinds of ending from lesson 5.13. It pins its own version of Gymnasium, so give it a separate environment. Public logs are in [Minari](https://minari.farama.org/), and [OGBench](https://arxiv.org/abs/2410.20092) has datasets that test stitching.

> Run it yourself: `uv pip install d3rlpy`, then `python code/offline_rl_lab.py library`

## 7. Learn the world, then plan

A log has another use. Learn what the world *does*: a function from state and action to the next state and reward. This is a **model**. It is ordinary supervised learning.

In a table, a model is a count: of all times we did $a$ in $s$, how often did we land in $s'$? Then run value iteration from lesson 5.12 on it. If you leave out untried actions, this is exactly "seen actions only".

With many states, we look ahead only from where we stand:

1. Invent many sequences of, say, 10 actions.
2. Let the model play each one, and add up the rewards. At the end, add a learned value for what comes after.
3. Take the best sequence. Play only its **first** action.
4. Look at the real world, and plan again.

This is **model predictive control**. Step 4 is what makes it work: each new look corrects the model's drift.

### Errors grow, and the planner finds them

Say each model step adds an error of 0.01, and stretches the error that is already there by 1.2. After $n$ steps the error is $0.01 \times (1.2^n - 1)/0.2$. After 10 steps that is 0.26. After 30 it is 11.8. This is the drift of section 1 again: the model must predict from states that it made up itself.

Worse, the planner searches for the sequence with the highest predicted reward. If the model wrongly believes that a wall has a hole, the planner will go through it. It is the story of the max in 5.13 and the actor in 5.31 again: **whoever maximises over guesses finds the mistakes.**

The repairs also look familiar:

- **Plan a short way** and let a value stand for the rest. [MBPO](https://arxiv.org/abs/1906.08253) starts short imagined walks from real states and trains SAC on them.
- **Train several models and distrust them where they disagree.** [PETS](https://arxiv.org/abs/1805.12114) plans with such a group, and reports needing far fewer steps than SAC and PPO on its tasks.

## 8. Search a tree

With a few discrete actions, many plans share their first moves. So store them in a tree, and spend effort where it looks promising. This is **Monte Carlo tree search**.

Each round is called a **simulation**. It has four parts:

1. **Select.** From the root, follow the child with the best score until you reach a position that is not in the tree yet.
2. **Expand.** Ask the model where this move leads.
3. **Evaluate.** Ask a network for a guess of the value there, and a **prior** for each next move: how promising does it look?
4. **Back up.** Add the result to every node on the path.

The score balances what we know and what we have not looked at:

$$
\text{score}(a) = Q(a) + c\, P(a)\, \frac{\sqrt{N}}{1 + n(a)}
$$

$Q(a)$ is the average result so far (0 if untried), $P(a)$ the prior, $n(a)$ the visits of this move and $N$ the visits of its parent. A move that is rarely tried gets a growing bonus.

### By hand

At the root there are two moves, L with prior 0.6 and R with prior 0.4. After that, only one move is possible each time. We take $c = 1$, no rewards on the way and no discount. The root counts as visited once.

| Simulation | $\sqrt{N}$ | Score of L | Score of R | Take | Network says | New average |
|---|---|---|---|---|---|---|
| 1 | 1 | $0 + 0.6 = 0.6$ | $0 + 0.4 = 0.4$ | L | 0.2 | L: 0.2 |
| 2 | 1.414 | $0.2 + 0.6 \times 1.414/2 = 0.624$ | $0.4 \times 1.414 = 0.566$ | L | -0.4 | L: -0.1 |
| 3 | 1.732 | $-0.1 + 0.6 \times 1.732/3 = 0.246$ | $0.693$ | R | 0.5 | R: 0.5 |
| 4 | 2 | $-0.1 + 0.6 \times 2/3 = 0.3$ | $0.5 + 0.4 \times 2/2 = 0.9$ | R | 0.3 | R: 0.4 |
| 5 | 2.236 | $-0.1 + 0.6 \times 2.236/3 = 0.347$ | $0.4 + 0.4 \times 2.236/3 = 0.698$ | R | 0.3 | R: 0.367 |

![The search tree after five simulations](../images/search-tree.svg)

L looked best at first. One step deeper it turned out badly, and the search moved over. We play R, the move with the most **visits**.

Look at the shares of the visits: L 0.4, R 0.6. The network had said 0.6 and 0.4. **The search returned a better policy than the one it started from.** So train the network's prior toward the visit shares, and its value toward the final result. That is the engine of [AlphaZero](https://arxiv.org/abs/1712.01815), which learned chess, shogi and Go by playing against itself. With two players, the sign of the value flips at each level.

```python
for node in reversed(path):                            # 4. back up
    node.visits += 1
    node.total += value
    value = node.reward + gamma * value
```

> Run it yourself: `python code/offline_rl_lab.py sums`, then `python code/offline_rl_lab.py tree`

The second command searches the corridor of lesson 5.12: 2 points one step to the left, 10 points four steps to the right. At $\gamma = 0.9$, right is better, 7.29 against 2. See how many simulations each version needs until right has more visits. With no idea of the values and a small $c$, the first 2 points can outweigh the bonus for a long time. A larger $c$ is one cure, a rough value guess the other. **$c$ depends on the size of the rewards.** MuZero avoids this by rescaling the values in the tree to between 0 and 1.

## 9. MuZero, in idea

AlphaZero needs the rules, to know where a move leads. [MuZero](https://arxiv.org/abs/1911.08265) (Schrittwieser and others, 2019) learns that part too, with three functions:

- one turns the observation into a hidden state
- one takes a hidden state and an action, and returns the next hidden state and the reward
- one takes a hidden state, and returns the prior and the value

![MuZero uses three functions: one turns the observation into a hidden state, one steps to the next hidden state and reward for an action, one gives prior and value for a state. No picture is ever predicted.](../images/muzero-functions.svg)

Only the first box sees the real world; after that the model walks through its own states.

The search is nearly the same. The training is the surprise. **Nobody asks the hidden state to look like the world.** The model is unrolled for a few steps along recorded moves, and is trained only so that its rewards, values and policies come out right. Nothing makes it predict the clouds in the background, if they do not change the value.

The paper uses 800 simulations per move for board games and 50 for Atari, and reports matching AlphaZero in Go, chess and shogi without being given the rules. For continuous actions, [TD-MPC2](https://arxiv.org/abs/2310.16828) joins the same thought to the short planning of section 7.

The price: a hidden state that serves one reward may say little about another. The next lesson asks whether a model should predict more.

## 10. Where it breaks

**The log hides the reason.** A nurse gave a drug because the patient looked pale. The paleness is not in the log. Now the drug seems to go with bad outcomes, and no amount of care with $Q$ repairs that. Lesson [4.33](../../04-machine-learning/advanced/33-causes-without-an-experiment.md) treats this problem.

**The log does not contain the answer.** If nobody tried the good action, no offline method can know it. Being conservative also keeps you near the log.

**A test split by rows.** Neighbouring steps of one episode are nearly the same. Split a log by whole episodes.

**Planning takes time.** Fifty simulations are fifty calls of the network for one action. If the answer must come at once, search in training and act with the plain policy.

## Exercises

**1. The calm clone.** In the `drift` lab, why must it get the same score for every seed? (Answer: the expert always takes the same path, so the data is the same, and the score is exact.)

**2. Another optimism.** Repeat section 4 with $\gamma = 0.9$ and an untried action 0.5 above the recorded one. Where does it settle? (Answer: $Q = 0.9(Q + 0.5)$, so $Q = 0.45/0.1 = 4.5$.)

**3. A sixth simulation.** Continue the table of section 8. Which move is taken? (Answer: $\sqrt{6} = 2.449$. L: $-0.1 + 0.6 \times 2.449/3 = 0.390$. R: $0.367 + 0.4 \times 2.449/4 = 0.612$. So R again.)

**4. In code.** Try `alpha` at 0, 0.001 and 10 in `conservative_q` (with `rate=0.02` for 10). Which other learner should each one resemble? (Answer: at 0, plain Q. At 10, the clone's most common action. At 0.001, not plain Q but "seen actions only". In a table, nothing pulls an untried action back up, so even a tiny push wins after enough steps. In a network, the shared weights pull, and $\alpha$ needs more care.)

## Check yourself

<details>
<summary>Why does Q-learning recover from a value that is too high when it plays, but not from a log?</summary>

When it plays, the high value attracts the agent. It tries the action, and the result corrects the value. With a log, no new result for that action ever arrives.
</details>

## Summary

- Cloning is the baseline. Its mistakes lead to states that the recordings never show, so errors grow faster than the time. DAgger collects labels there.
- On a log, the max picks untried actions with values that nothing corrects. A conservative method holds doubt against them.
- A learned model lets you plan, but the planner finds the model's errors. Plan a short way, look again, repeat.
- Tree search turns rough guesses into a better policy, and that policy trains the next guesses. MuZero learns the model for it.

**Next: [5.42 World Models and Robot Policies](42-world-models-and-robots.md).** We let the model grow, and ask what it should predict.

## Further reading

- Levine and others, [*Offline Reinforcement Learning: Tutorial, Review, and Perspectives on Open Problems*](https://arxiv.org/abs/2005.01643) (2020). The best long introduction.
- Park and others, [*Is Value Learning Really the Main Bottleneck in Offline RL?*](https://arxiv.org/abs/2406.09329) (2024). Argues that getting the policy out of the values, and acting in unseen states, are often the weaker parts.
