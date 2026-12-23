# 5.25 Q-learning and DQN

In lesson 5.24 we computed the best way through a grid without taking a single step. We could do that because we had the list of rules: every action, every landing, every chance. Outside a textbook you rarely get that list. You act, and you see what happens.

In this lesson the agent gets the same grid without the list. It will find the same values by walking. Then we replace its table with a network, watch how that can go wrong, and repair it piece by piece. The result is **DQN**, the deep Q-network.

By the end you will be able to:

- derive the Q-learning update, and follow it on paper
- explain why the agent can learn the best behaviour while behaving badly
- say what replay, the target network and Double DQN each repair
- treat a time limit correctly, which much example code does not

**You need:** lesson [5.24](24-values-and-bellman.md), and PyTorch training from lessons [5.8](08-tensors-and-shapes.md) and [5.9](09-training-loop.md). **Time:** about 2.5 hours, plus training time.

The code is in [`code/q_learning_lab.py`](code/q_learning_lab.py).

## 1. The problem

Value iteration used this rule:

$$
Q(s, a) \leftarrow \sum_{s'} P(s' \mid s, a)\,\left[\, r + \gamma \max_{a'} Q(s', a') \,\right]
$$

The sum needs $P(s' \mid s, a)$, the chance of every landing. Our agent does not have it. All it has is one **transition**: I was in $s$, I did $a$, I got $r$, I landed in $s'$.

A first idea is to walk a lot, count the landings, estimate $P$, and run value iteration on the estimate. For a small grid that works. But the table of chances has one entry for every state, action and next state. With 1,000 states and 4 actions that is 4,000,000 entries, while $Q$ itself has only 4,000. If we only want to act, it would be nice to learn $Q$ directly.

## 2. From an average to one sample

The right side of the rule is an average over landings. An average can be learned from samples, one at a time: keep a running guess, and move it a little toward each new sample.

$$
\text{guess} \leftarrow \text{guess} + \alpha\,(\text{sample} - \text{guess})
$$

Here $\alpha$ is the **learning rate**. With $\alpha = 0$ nothing is learned. With $\alpha = 1$ only the newest sample counts.

Our sample is the bracket, computed for the one landing we saw. Put it in:

$$
Q(s, a) \leftarrow Q(s, a) + \alpha\,\underbrace{\left[\; \overbrace{r + \gamma \max_{a'} Q(s', a')}^{\text{target}} - Q(s, a) \;\right]}_{\text{TD error}}
$$

This is **Q-learning**. The gap between the target and the current guess is the **TD error**, for *temporal difference*: it compares a guess made now with a better informed guess made one step later. If $s'$ is terminal, the future part is 0.

The target contains another of our own guesses. Learning a guess from a guess is called **bootstrapping**. It sounds circular, but every target also contains a real reward.

### Follow it by hand

The row from the last lesson: A, B, C, goal. The agent always walks right and never slips. All values start at 0, $\alpha = 0.5$, $\gamma = 0.9$. We write only the value of "right" in each cell.

**Walk 1.** From A: the target is $0 + 0.9 \times 0 = 0$. Nothing changes. From B: the same. From C: the target is 1, so the value becomes $0 + 0.5 \times (1 - 0) = 0.5$.

**Walk 2.** From A: B is still worth 0, so nothing changes. From B: the target is $0.9 \times 0.5 = 0.45$, and the value becomes $0.225$. From C: $0.5 + 0.5 \times (1 - 0.5) = 0.75$.

**Walk 3.** From A: the target is $0.9 \times 0.225 = 0.2025$, giving $0.101$. From B: the target is $0.9 \times 0.75 = 0.675$, giving $0.225 + 0.5 \times 0.45 = 0.45$. From C: $0.875$.

| After walk | A | B | C |
|---|---|---|---|
| 1 | 0 | 0 | 0.5 |
| 2 | 0 | 0.225 | 0.75 |
| 3 | 0.101 | 0.45 | 0.875 |
| true value | 0.81 | 0.9 | 1 |

The news of the goal moves back one cell per walk. The walk that first reached the goal taught A and B nothing. In section 5 we store old steps and use them again.

## 3. Learning the best while doing something else

Look at the $\max$ in the target. It asks what the *best* next action is worth, not the one the agent will really take. So the agent may wander, make mistakes on purpose, or copy somebody else, and the table still moves toward the values of the best policy. Learning about one policy while following another is called **off-policy** learning.

A close relative, **SARSA**, puts the action that was really taken into the target. It learns the value of the agent's own behaviour, mistakes included. That is **on-policy**. If mistakes during training are expensive, SARSA may prefer a path further from the edge of a cliff, because it knows that it sometimes stumbles.

### The agent has to try things

A table only learns about actions that were tried. Suppose the agent always takes its best-looking action. The first route that reaches the goal gets positive values, everything else stays at 0, and the agent repeats that route for ever, however long it is.

The common cure is **epsilon-greedy**: with chance $\varepsilon$ pick any action at random, otherwise the best-looking one. With 4 actions and $\varepsilon = 0.1$, the best-looking action is picked with chance $0.9 + 0.1/4 = 0.925$.

```python
def epsilon_greedy(values, epsilon, rng):
    if rng.random() < epsilon:
        return int(rng.integers(len(values)))
    return int(rng.choice(np.flatnonzero(values == values.max())))
```

The last line breaks ties at random. A plain `argmax` on a table full of zeros always answers 0, which is "up". Such an agent spends its first episodes pushing against the top edge.

**When does it arrive?** [Watkins and Dayan](http://www.gatsby.ucl.ac.uk/~dayan/papers/cjch.pdf) proved in 1992 that the table reaches the best values if every action keeps being tried in every state, and if the learning rates fall in the right way. They must add up to infinity, so that no wrong start is too far away. Their squares must add up to something finite, so that the noise dies out. A rate of $1/n^{0.8}$ on visit number $n$ does both. A constant rate fails the second condition: if the world is random, the values keep shaking. In a world without chance, a constant rate is fine.

## 4. The table in code

```python
def q_update(q, state, action, reward, next_state, terminated, alpha, gamma):
    future = 0.0 if terminated else gamma * q[next_state].max()
    error = reward + future - q[state, action]
    q[state, action] += alpha * error
    return error
```

The rest is a loop: choose, step, update, and reset when the episode ends. It never calls `transitions`.

> Run it yourself: `python q_learning_lab.py maths`

This repeats the three walks above, and the two small sums in sections 6 and 7.

For 22 cells a table is perfect. For CartPole it is not. There a pole stands on a cart, and the agent pushes left or right. The state is four decimal numbers: position, speed, angle, and speed of the angle. The agent will practically never see exactly the same four numbers twice, so a table would learn nothing it could use again. We need something that carries over from one state to similar ones. That is what a network does.

## 5. A network instead of a table

The network takes a state and returns one value per action. For CartPole, 4 numbers go in and 2 come out. We train it like a regression: the prediction is $Q(s, a)$, the target is $r + \gamma \max_{a'} Q(s', a')$, and no gradient flows through the target.

This looks like ordinary supervised learning. Two things are different, and both can break it.

**The data arrives in order.** Steps 300 and 301 of a walk are nearly the same picture. A batch of the 64 newest steps is like a batch with 64 photos of one shoe: the network bends toward that situation and may forget the others. Worse, the network chooses the next data too.

The repair is a **replay buffer**. Store each step, and train on random steps from the store. Batches become mixed, and each step is used many times. This is allowed because Q-learning is off-policy. "In $s$, action $a$ gave $r$ and led to $s'$" is a fact about the world. It stays true however much the agent has changed since. With an on-policy method, old steps would describe an agent that no longer exists.

**The target moves.** In a table, changing one cell leaves the others alone. In a network, changing $Q(s, a)$ also shifts $Q(s', a')$, because $s$ and $s'$ look alike. So a step toward the target can push the target away.

The repair is a **target network**: a frozen copy that computes the targets, refreshed every few hundred steps. Between two copies the targets stand still, and we have a normal regression.

![The DQN loop with the replay buffer, the online network and the frozen target network](images/25-dqn-loop.svg)

The Double DQN paper sums up DQN by these [two ingredients](https://arxiv.org/abs/1509.06461), and an earlier version was tried on [seven Atari games](https://arxiv.org/abs/1312.5602) with the screen picture as input.

## 6. How a moving target runs away

"The target moves" sounds vague. Here is the smallest case. The network has one weight $w$. It gives state $s$ the value $w$, and the next state $s'$ the value $2w$. All rewards are 0, so the right answer is $w = 0$. Start at $w = 1$, with $\gamma = 0.9$ and $\alpha = 0.5$, and train only on the step from $s$ to $s'$.

The target is $0.9 \times 2w = 1.8w$ and the prediction is $w$. The TD error is $0.8w$, and the update gives $w + 0.5 \times 0.8w = 1.4w$:

$$
1 \;\to\; 1.4 \;\to\; 1.96 \;\to\; 2.744 \;\to\; \dots
$$

Every step moves toward its target, and the answer gets worse for ever.

Would a target network help? Freeze the copy at $w = 1$. The target is now fixed at 1.8, and $w$ settles there. Refresh the copy, and $w$ settles at 3.24. Growth is slower and calmer, but it does not stop.

What helps here is better data. Train also on the step from $s'$ to a terminal state. Its target is 0, its prediction is $2w$ and its slope is 2, so it changes $w$ by $\alpha \times 2 \times (0 - 2w) = -4\alpha w$. The first step adds only $0.8\alpha w$. Together they shrink $w$, as long as the rate is small.

Three things meet in this example: a function that shares weights between states, targets made from our own guesses, and data that does not follow the policy we learn about. Each alone is fine. Together they can diverge, and DQN uses all three. **Replay and the target network make trouble less likely. They do not prove that it cannot happen.**

## 7. The maximum is too optimistic

Two actions are both worth exactly 0. We have only noisy guesses: each is $+1$ or $-1$ with equal chance. The four cases are equally likely:

| First guess | Second guess | Maximum |
|---|---|---|
| +1 | +1 | +1 |
| +1 | -1 | +1 |
| -1 | +1 | +1 |
| -1 | -1 | -1 |

The average maximum is $(1 + 1 + 1 - 1)/4 = 0.5$. The truth is 0. Each guess is right on average, and the largest of them is not, because the $\max$ picks whichever was lucky.

In Q-learning this error feeds itself. Say every next value comes out 0.5 too high, and call the resulting error $e$. Then $e = \gamma\,(e + 0.5)$, so $e = 0.5\gamma/(1-\gamma)$. With $\gamma = 0.99$ that is 49.5. A small optimism at each step becomes a large one in total.

The harm comes when some actions are inflated more than others, because then the order changes.

**Double DQN** splits the job. One network *chooses* the next action, another *scores* it:

$$
\text{target} = r + \gamma\, Q_{\text{target}}\!\left(s',\; \arg\max_{a'} Q_{\text{online}}(s', a')\right)
$$

In our example, if the second set of guesses is independent of the first, the chosen action scores $+1$ or $-1$ with equal chance, so the average is 0. In DQN the second network is an older copy of the first. The two are not independent, so the optimism gets smaller but need not vanish.

## 8. DQN in code

The targets hold all the ideas of this lesson:

```python
def dqn_targets(q_net, target_net, rewards, next_obs, terminated, gamma, double):
    with torch.no_grad():
        next_values = target_net(next_obs)                          # (B, actions)
        chooser = q_net(next_obs) if double else next_values
        best = chooser.argmax(dim=1, keepdim=True)                  # (B, 1)
        future = next_values.gather(1, best).squeeze(1)             # (B,)
        return rewards + gamma * (1 - terminated) * future


def dqn_loss(q_net, target_net, batch, gamma=0.99, double=False):
    obs, actions, rewards, next_obs, terminated = batch
    predicted = q_net(obs).gather(1, actions.unsqueeze(1)).squeeze(1)
    targets = dqn_targets(q_net, target_net, rewards, next_obs, terminated,
                          gamma, double)
    return F.smooth_l1_loss(predicted, targets)
```

- **`gather`** picks the value of the action that was taken. We learned nothing about the other one, so it gets no gradient.
- **`squeeze(1)`** matters. A prediction of shape `(B, 1)` against a target of shape `(B,)` broadcasts to `(B, B)`, the silent error from lesson 5.8.
- **`smooth_l1_loss`** is squared for errors below 1 and straight above, so one absurd target cannot produce a huge gradient.

### A time limit is not an ending

CartPole pays 1 for every step. An episode ends if the pole tips beyond 12 degrees or the cart leaves the track. It is also cut after 500 steps ([docs](https://gymnasium.farama.org/environments/classic_control/cart_pole/), checked on 2026-12-23).

Those two endings mean opposite things. After a fall there is no future. After a cut, the pole still stands. Take an agent that balances perfectly, with $\gamma = 0.99$. A standing pole is worth $1/(1 - 0.99) = 100$. Now look at step 500:

- Treated as a cut, the target is $1 + 0.99 \times 100 = 100$. Correct.
- Treated as an ending, the target is 1.

The four numbers do not include the clock. So the network sees nearly the same state with target 100 at step 300 and target 1 at step 500, and learns something in between. The better the agent gets, the more of these wrong targets it collects.

**Rule: `terminated` removes the next value. `truncated` only starts a new episode.** The next state must be the last state of the old episode, not the first state after the reset. If the clock really is part of the task, as in a game with a final whistle, put the remaining time into the state. [Pardo and others](https://arxiv.org/abs/1712.00378) work through both cases.

## 9. The labs

### The table against the exact answer

> Run it yourself: `python q_learning_lab.py table` (add `--quick` for a short trial)

We compare three amounts of exploration ($\varepsilon$ of 0, 0.1 and 1), a constant rate of 0.5 against a falling one, and three budgets of steps, with and without slipping. Each has five seeds.

Because we know the rules, we can score the learned policy exactly: `policy_values` gives its true value from all 21 starting cells. The value from `value_iteration` is the ceiling. A second number is the largest error in the table.

- A policy value above the ceiling is impossible. If you see one, look for a bug.
- A policy at the ceiling with a large table error is not a contradiction. Acting well only needs the right *order* of the four values.
- If $\varepsilon = 1$ does well, that is section 3 at work: random behaviour, and still a good policy learned. Here every episode starts in a random cell, which makes exploring easy. In a large world, random walking may never find the reward.
- With slipping, compare the two rates at the largest budget. If the constant rate keeps an error and the falling one shrinks it, you see the second condition of the proof. At a small budget the falling rate may lose.

### DQN and its parts

> Run it yourself: `python q_learning_lab.py dqn` (start with `--quick`)

The full command trains 70 agents, so read the settings first. Five variants meet: the full method, no replay, no target network, Double DQN, and one that treats the time limit as an ending. The version without replay trains on the 64 newest steps, so all variants make the same number of updates with the same batch size.

**What keeps it honest.**

- Every variant gets the same three learning rates, tried on three seeds that are not used for the report. Otherwise the full method would win because its settings were chosen for it.
- Five new seeds give the score. An unlucky start also changes the data, so seeds matter a lot in RL.
- Tests use a separate environment without exploration, and never feed the buffer.
- The score is fixed in advance: the average length of 20 test episodes, averaged over the last three checks. Taking the best check of a run would reward luck.

**How to read it.**

- Look at all five scores, not only the average. One failed seed among five is a finding.
- Read the differences from the full method seed by seed. If a part does nothing, all five differences still share one sign with chance $2 \times (1/2)^5 = 1/16$. So even five out of five is only a hint.
- If removing a part changes nothing, report that. CartPole is small, and a repair for a problem that you do not have cannot help. It says little about larger tasks.
- Compare the predicted start value with the observed one. No agent can collect more than 100 here, and with the 500-step cut at most $(1 - 0.99^{500})/0.01 = 99.3$. A prediction far above the observed value is the optimism from section 7. See whether Double DQN shrinks it, and separately whether the score improves. These are two questions.
- If scores rise and then collapse, look at the "lowest check" line. The average hides it.

If every variant fails, first check that the network can fit one stored batch with fixed targets.

## 10. Where it breaks

**Many or continuous actions.** The $\max$ needs one output per action. A robot arm with seven joints and only 10 settings each has $10^7$ combinations. Lesson 5.26 learns the policy directly instead.

**Rare rewards.** If random moves never reach a reward, every target is 0 and every loss is tiny. A small loss here means that nothing has been found yet.

**The loss is not a score.** Its targets come from the network itself. The loss may rise while the agent improves, because it has reached new states with larger values. Judge an agent by playing.

**Learning by mistake costs something.** Epsilon-greedy takes random actions. In a simulator that is free. With real customers or machines it is not, and learning only from old logs brings its own trouble: the $\max$ picks actions that the logs never tried, and nothing corrects their inflated values.

**A simpler method would do.** If you know the rules and the table fits, use value iteration.

**At work** you would start from a tested library. The [DQN in Stable-Baselines3](https://stable-baselines3.readthedocs.io/en/master/modules/dqn.html) has replay and a target network, but its page says that it leaves out Double DQN (checked on 2026-12-23). Its [guide](https://stable-baselines3.readthedocs.io/en/master/guide/rl_tips.html) also asks for several runs, a separate test environment, and separate handling of time limits.

## Exercises

**1. Walk 4.** Continue the table from section 2 by one walk. (Answer: A: target $0.9 \times 0.45 = 0.405$, so $0.253$. B: target $0.9 \times 0.875 = 0.7875$, so $0.619$. C: $0.9375$)

**2. Three guesses.** Three actions are worth 0, each guessed as $+1$ or $-1$. What is the average maximum? (Answer: it is $-1$ only if all three are, with chance $1/8$. So $7/8 - 1/8 = 0.75$. More actions, more optimism.)

**3. Compute both targets.** Reward 1, $\gamma = 0.9$, not terminal. For the next state the online network says $(1, 3)$ and the target network says $(5, 2)$. (Answer: DQN: $1 + 0.9 \times 5 = 5.5$. Double DQN: the online network chooses the second action, so $1 + 0.9 \times 2 = 2.8$)

**4. Find the bug.** A colleague stores `done = terminated or truncated` in the buffer. Their agent reaches 500 steps and then gets worse again. Explain a possible cause, and a test for it. (Answer: from then on, good states at the cut get the target 1. Store `terminated` alone, change nothing else, and compare on the same seeds. If the drop remains, the cause lies elsewhere.)

**5. Harder.** Write SARSA for the grid. At $\varepsilon = 0.3$, should its table match `value_iteration`? (Answer: no. It learns the values of the agent that stumbles, which are lower. Compare with `policy_values` for the epsilon-greedy policy instead.)

## Check yourself

<details>
<summary>What does the max in the target learn about?</summary>

About the best policy according to the current guesses, whatever the agent really does next. That makes it off-policy. It also makes it optimistic, because it picks lucky guesses.
</details>

<details>
<summary>Why may Q-learning reuse a step from long ago?</summary>

The step records what the world did after an action. That does not depend on the policy, and the best next action is worked out again with today's network.
</details>

<details>
<summary>Does a target network guarantee stable training?</summary>

No. It holds the targets still between copies. In the one-weight example the weight still grows from copy to copy.
</details>

<details>
<summary>The episode hit its time limit. Do you keep the next value?</summary>

Yes, if the task would have gone on. Only a real ending removes the future.
</details>

## Summary

- Q-learning replaces the average over landings by one observed landing, and moves its guess a little toward the target.
- The max lets it learn the best policy from any behaviour that keeps trying everything. The same max makes it too optimistic.
- With a network, replay mixes the data and a target network holds the goal still. Neither is a guarantee.
- Terminated and truncated are different. Mixing them up teaches the agent that success is worthless.
- Compare variants with equal tuning, several seeds, and greedy tests.

**Next: [5.26 Policy gradients derived](26-policy-gradients.md).** In rock-paper-scissors, every fixed choice can be beaten, and the best play is random. A greedy choice over values cannot express that. We learn the policy itself.

## Further reading

- Watkins and Dayan, [*Q-learning*](http://www.gatsby.ucl.ac.uk/~dayan/papers/cjch.pdf) (1992). The proof, by the inventor of the method.
- van Hasselt, Guez and Silver, [*Deep Reinforcement Learning with Double Q-learning*](https://arxiv.org/abs/1509.06461) (2015). Shows the optimism on real games.
- Sutton and Barto, [*Reinforcement Learning: An Introduction*](http://incompleteideas.net/book/the-book-2nd.html) (2018). Chapter 6 for Q-learning and SARSA, chapter 11 for the runaway example.
