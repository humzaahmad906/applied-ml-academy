# 5.24 Values and the Bellman Equation

So far almost every model in this course learned from right answers: this picture is a boot. Now we lose that help. An agent moves through a small world, and now and then the world says "well done, 1 point". Nobody says which of the last moves deserved it.

Learning from such points is called **reinforcement learning**. This lesson builds the one idea that most of it stands on: give every situation a number that says how good it is to be there, and work those numbers out from each other.

By the end you will be able to:

- describe a task as states, actions, rewards and chances
- compute a discounted return, and say what the discount changes
- derive the Bellman equation and fill in a small grid on paper
- write value iteration, and prove that it always settles on one answer

**You need:** averages and probability from the maths course, and NumPy arrays. No neural networks here. **Time:** about 2 hours with the lab.

The code is in [`code/grid_lab.py`](code/grid_lab.py). Lessons 5.25 and 5.28 use the same grid.

## 1. The problem

An agent stands at S in a corridor. A small prize lies one step to the left. A large one lies four steps to the right. Taking a prize ends the game.

```text
[ +2 ] [ S ] [   ] [   ] [   ] [ +10 ]
```

The simplest rule is **greedy**: look one step ahead and take the move with the best immediate reward. Left pays 2. Right pays 0. The greedy agent goes left, collects 2, and never learns that it walked away from 10.

Looking three steps ahead does not help either, and somebody can always move the prize further away. Trying everything is expensive: with 4 actions there are $4^{10} = 1{,}048{,}576$ sequences of 10 moves.

What we want is a signpost in each cell. If the empty cell to the right of S already said "worth about 8", the agent could look one step ahead and still choose well. This lesson builds those signposts.

## 2. The words we need

| Word | Meaning | In our grid |
|---|---|---|
| **State** $s$ | the situation now | the cell the agent stands in |
| **Action** $a$ | what the agent may do | up, down, left, right |
| **Reward** $r$ | a number the world returns after an action | 1 on entering the goal, otherwise 0 |
| **Transition** $P(s' \mid s, a)$ | the chance of landing in $s'$ after doing $a$ in $s$ | the next cell, or the same cell after a slip |
| **Terminal state** | a state where the game ends | the goal |
| **Policy** $\pi(a \mid s)$ | the chance that the agent picks $a$ in $s$ | its rule for moving |
| **Episode** | one game, from start to end | one walk |

All this together is called a **Markov decision process**, or MDP. "Markov" is a promise: **the chances of what happens next depend only on the current state and action, not on how we got here.**

Our grid keeps it: the side from which you entered a cell does not matter. Section 10 shows how a real task breaks it.

Two things differ from supervised learning. A reward scores what you did, but never says what you should have done. And the agent's own choices decide which states it sees next, so its data changes whenever it changes.

## 3. Adding up rewards: the return

The sum of all rewards from now on, with later ones counted less, is the **return**:

$$
G_t = r_{t+1} + \gamma\, r_{t+2} + \gamma^2\, r_{t+3} + \dots
$$

Here $r_{t+1}$ is the reward that arrives right after the action at time $t$. The number $\gamma$ (gamma), between 0 and 1, is the **discount**.

Try it on the corridor with $\gamma = 0.9$. Going left gives 2 at once, so the return is 2. Going right gives rewards 0, 0, 0, 10:

$$
0 + 0.9 \times 0 + 0.9^2 \times 0 + 0.9^3 \times 10 = 7.29
$$

Right is better. Now a very impatient agent, $\gamma = 0.5$: right is worth $0.5^3 \times 10 = 1.25$, so left is better. They are equal when $10\gamma^3 = 2$, so $\gamma = 0.585$. **The discount is part of the task.** Changing it can change which behaviour is best.

**Count the steps carefully.** The prize is four moves away, yet the power is 3. The first reward is not discounted, so a reward that arrives with move number $n$ is multiplied by $\gamma^{n-1}$.

Why discount at all?

- **It keeps sums finite.** With a reward of 1 at every step for ever, the plain sum has no limit. The discounted one is $1 + \gamma + \gamma^2 + \dots = 1/(1-\gamma)$. For $\gamma = 0.9$ that is 10.
- **It creates hurry.** With $\gamma = 1$, reaching the goal in 4 moves or in 400 is worth the same.

Now take $\gamma$ out of everything after the first reward:

$$
G_t = r_{t+1} + \gamma\,(r_{t+2} + \gamma\, r_{t+3} + \dots) = r_{t+1} + \gamma\, G_{t+1}
$$

The return now is the next reward, plus the discounted return from the next step. In code, start at the last reward and walk backwards with `total = reward + gamma * total`.

## 4. How good is a state?

A return belongs to one walk. If chance plays a part, the next walk from the same cell may go differently. So we take the average. The **value** of a state under policy $\pi$ is the expected return when we start there and follow $\pi$:

$$
V^\pi(s) = \mathbb{E}_\pi\left[\, G_t \mid s_t = s \,\right]
$$

This is the signpost from section 1. It belongs to a policy: the same cell can be worth a lot to a careful agent and little to a clumsy one.

Now put $G_t = r_{t+1} + \gamma G_{t+1}$ inside the average. By the Markov promise, the expected return after landing in $s'$ is simply $V^\pi(s')$. What remains is to average over actions and landings:

$$
V^\pi(s) = \sum_a \pi(a \mid s) \sum_{s'} P(s' \mid s, a)\,\left[\, r + \gamma\, V^\pi(s') \,\right]
$$

This is the **Bellman equation**. In words: *the value of a state is the average reward of the next step, plus the discounted value of where you land.* An endless sum has become a link between neighbours. A terminal state has value 0, because no rewards come after it.

### Work one out by hand

Three cells and a goal in a row: **A, B, C, goal**. The agent flips a coin and goes left or right. Going left from A bumps into the edge, so it stays in A. Entering the goal pays 1. Take $\gamma = 0.9$.

$$
\begin{aligned}
V_A &= 0.5 \times 0.9\, V_A + 0.5 \times 0.9\, V_B \\
V_B &= 0.5 \times 0.9\, V_A + 0.5 \times 0.9\, V_C \\
V_C &= 0.5 \times 0.9\, V_B + 0.5 \times 1
\end{aligned}
$$

The first gives $0.55\, V_A = 0.45\, V_B$, so $V_A = 0.818\, V_B$. Put that into the second: $V_B\,(1 - 0.368) = 0.45\, V_C$, so $V_B = 0.712\, V_C$. Then the third gives $V_C\,(1 - 0.3205) = 0.5$. The answer:

$$
V_A = 0.429 \qquad V_B = 0.524 \qquad V_C = 0.736
$$

An agent that always walks right would get 0.81, 0.9 and 1. The gap is the price of flipping a coin.

## 5. The best values, and how to act on them

Let $V^*(s)$ be the highest value that any policy can reach from $s$. A best agent does not average over its actions. It takes the best one:

$$
V^*(s) = \max_a \sum_{s'} P(s' \mid s, a)\,\left[\, r + \gamma\, V^*(s') \,\right]
$$

This is the **Bellman optimality equation**. The **action value** $Q^*(s, a)$ is what you get if you do $a$ now and act as well as possible afterwards:

$$
Q^*(s, a) = \sum_{s'} P(s' \mid s, a)\,\left[\, r + \gamma \max_{a'} Q^*(s', a') \,\right]
\qquad
V^*(s) = \max_a Q^*(s, a)
$$

The best policy is now easy to read off: in each state, take the action with the highest $Q^*$. Looking one step ahead is enough, because the values already contain everything that comes later. The greedy agent of section 1 was only wrong to look at nothing but the reward.

**Why have both V and Q?** Suppose somebody gives you $V^*$ for a grid. To choose a move you must know where each move leads, so you still need $P$. With $Q^*$ you compare four numbers and you are done. Lesson 5.25 depends on this difference.

## 6. Value iteration

The optimality equation has $V^*$ on both sides, and the $\max$ means we cannot solve it as a plain set of linear equations. So we start with 0 everywhere, use the right side to compute new values from the old ones, and repeat. This is **value iteration**, and one pass over all states is a **sweep**.

$$
V_{k+1}(s) = \max_a \sum_{s'} P(s' \mid s, a)\,\left[\, r + \gamma\, V_k(s') \,\right]
$$

### A 3 by 3 grid

The goal is the bottom right corner, $\gamma = 0.9$, and moves always work. Every new value uses only values from the sweep before.

- **Sweep 1.** Only the two cells next to the goal can earn a reward. Each becomes $1 + 0.9 \times 0 = 1$.
- **Sweep 2.** Three cells have a neighbour worth 1. Each becomes $0 + 0.9 \times 1 = 0.9$.
- **Sweep 3.** The next two become $0.9 \times 0.9 = 0.81$.
- **Sweep 4.** The far corner becomes $0.9 \times 0.81 = 0.729 = 0.9^3$. It is four moves away, so the power is 3 again.

![Values in a 3 by 3 grid after each of four sweeps, spreading out from the goal](images/24-value-sweeps.svg)

News of the goal travels one cell per sweep. Sweep 5 changes nothing.

### The same with bad luck

Back to the row A, B, C, goal. Now the agent always goes right, but with chance 0.2 it slips and stays where it is:

$$
V_C \leftarrow 0.8 \times 1 + 0.2 \times 0.9\, V_C
\qquad
V_B \leftarrow 0.8 \times 0.9\, V_C + 0.2 \times 0.9\, V_B
$$

In numbers, $V_C \leftarrow 0.8 + 0.18\, V_C$ and $V_B \leftarrow 0.72\, V_C + 0.18\, V_B$. A follows the same rule as B, one cell further left.

| Sweep | A | B | C |
|---|---|---|---|
| 1 | 0 | 0 | 0.8 |
| 2 | 0 | $0.72 \times 0.8 = 0.576$ | $0.8 + 0.18 \times 0.8 = 0.944$ |
| 3 | $0.72 \times 0.576 = 0.415$ | $0.72 \times 0.944 + 0.18 \times 0.576 = 0.783$ | $0.8 + 0.18 \times 0.944 = 0.970$ |
| limit | 0.752 | 0.857 | 0.976 |

The limits come from setting both sides equal: $V_C = 0.8 / 0.82 = 0.976$, then $V_B = 0.72 \times 0.976 / 0.82 = 0.857$, and $V_A = 0.72 \times 0.857 / 0.82 = 0.752$.

This time the values never arrive exactly, because after a slip you may slip again. Each sweep adds a smaller correction. How do we know that they settle, and on the right numbers?

## 7. Why it always settles

Take any two sets of guesses, $V$ and $U$. Let $d$ be the largest gap between them in any state. Give both one sweep. The largest gap is now at most $\gamma d$. Here is why.

**Step 1. One action.** Fix a state and an action. The rewards are the same for both guesses, so they cancel. What is left is a weighted average of $\gamma\,(V(s') - U(s'))$. No gap is larger than $d$, and an average cannot be larger than its largest part. So the two results differ by at most $\gamma d$.

**Step 2. The max.** Say the best action under $V$ is $a$, and it scores $x$. Under $U$ the same action scores at least $x - \gamma d$ by step 1, and the best action under $U$ is at least as good as that. So $U$'s maximum is at most $\gamma d$ below $V$'s. Swap the names, and the same holds the other way.

A step that shrinks every gap by a fixed factor is called a **contraction**. Three facts follow:

1. **There is only one solution.** If two sets of values both solved the equation, a sweep would leave both unchanged, yet it must shrink the gap between them. So the gap is 0.
2. **Any start works.** Let $U = V^*$. A sweep does not change $V^*$, so our distance to it falls by at least the factor $\gamma$ every time.
3. **We know when to stop.** If the last sweep changed no value by more than $\delta$, the remaining error is at most $\delta\gamma/(1-\gamma)$.

Check the second fact on the slippery row. At the start the largest error is $0.976$, in C. After sweep 1 it is $0.857$, in B. After sweep 2 it is $0.752$, in A. Each is $0.878$ times the one before, which is below $0.9$ as promised.

For the third fact, take a number. With $\gamma = 0.95$ the factor $\gamma/(1-\gamma)$ is 19. Stopping when changes fall below $10^{-8}$ leaves an error of at most $1.9 \times 10^{-7}$. With $\gamma = 0.999$ the factor is 999, so the same small change is a much weaker promise.

### Policy iteration, in brief

A second classic method starts with any policy, computes its values (section 4), then switches in every state to the action that looks best under those values. Repeat until nothing changes. This is **policy iteration**.

Try it on the coin-flipping agent. In B, left leads to A and is worth $0.9 \times 0.429 = 0.386$. Right leads to C and is worth $0.9 \times 0.736 = 0.662$. So B switches to right. A and C do the same, and after one round the policy is already the best one.

Such a switch never lowers a value: if the better move helps once, making it on every visit helps at least as much. Remember the pattern, *judge the current behaviour, then improve it*. It returns in lesson 5.27.

## 8. Build it

`GridWorld` is a 5 by 5 grid with three walls. A state is one whole number, `row * size + col`. The world describes itself through one method, `transitions(state, action)`, which lists every outcome as `(probability, next_state, reward, terminated)`. A move into a wall or the edge leaves the agent in place. Moving right from the cell left of the goal, with slip 0.2, gives `(0.8, goal, 1.0, True)` and `(0.2, same cell, 0.0, False)`.

Now the Bellman equation becomes a loop that you can read against the formula:

```python
def action_values(env, values, gamma):
    q = np.zeros((env.n_states, env.n_actions))
    for state in env.free_states():
        for action in range(env.n_actions):
            for prob, nxt, reward, terminated in env.transitions(state, action):
                future = 0.0 if terminated else gamma * values[nxt]
                q[state, action] += prob * (reward + future)
    return q


def value_iteration(env, gamma=0.95, tol=1e-8):
    values = np.zeros(env.n_states)
    while True:
        new_values = action_values(env, values, gamma).max(axis=1)
        change = np.abs(new_values - values).max()
        values = new_values
        if change < tol:
            return values, action_values(env, values, gamma).argmax(axis=1)
```

Three details matter:

- **`new_values` is a separate array.** Writing into `values` during a sweep also reaches the right answer, but the sweeps no longer match our hand sums.
- **After a terminal step the future is 0.** In lesson 5.25 a network guesses the values, and forgetting this does real damage.
- **`argmax` breaks ties by taking the first action.** In the 3 by 3 grid, right and down are equally good from the far corner. So compare values with another program, not actions.

`policy_values` is the same loop, with the average over the policy in place of the `max`.

> Run it yourself: `python grid_lab.py maths`

It prints the hand sums from sections 4 and 6. Compare them with your paper.

### The interface used at work

`value_iteration` reads the rules through `transitions`. An agent that plays calls `reset()` and `step(action)`, and sees one outcome at a time. We copied this from [Gymnasium](https://gymnasium.farama.org/api/env/), the Python interface that many RL tools share (docs checked on 2026-12-23). Its `step` returns five things: the next observation, the reward, `terminated`, `truncated`, and a dictionary with extra information. Ours returns the first four.

`terminated` means that the task itself ended. `truncated` means that somebody stopped the clock, here after 50 steps. Lesson 5.25 shows why the difference matters.

Value iteration is useful outside games whenever you can write down the states and chances. A machine that is new, worn or broken, with the actions "run" and "repair", is a small MDP. If you know the rules and the table fits in memory, a network adds work and removes the guarantee.

## 9. The lab

> Run it yourself: `python grid_lab.py compare` (add `--quick` for a first look with fewer episodes)

**What is compared.** Three agents on the 5 by 5 grid:

- **random**: each move with chance 1/4
- **greedy**: the best immediate reward, with ties broken at random. More than one step from the goal, everything ties
- **optimal**: the policy from value iteration

Each meets three slip chances (0, 0.1, 0.3) and two discounts (0.5, 0.95).

**What is measured.** First the average value over all 21 starting cells, computed exactly with `policy_values`, so luck plays no part. Then the agents play. Each starts 20 times from every cell, with five seeds, and we record the success rate within 50 steps and the average episode length. The range in brackets is the lowest and highest seed. Nothing is learned, so that range shows only the luck of play. Failed episodes count as 50 steps.

**Predict first.** Does the optimal agent play differently at 0.5 and 0.95? What does slipping do to the number of steps?

**How to read it.**

- If the optimal agent's exact value is not the highest in every block, there is a bug.
- The optimal agent should need the same number of steps at both discounts, although the values differ a lot. There is one goal and slipping is equally likely everywhere, so the shortest path is best for any discount between 0 and 1.
- Slipping should stretch the optimal walk by about $1/(1 - \text{slip})$, since each step needs that many tries on average.
- Greedy against random shows what one step of sight is worth. The gap may be small, because greedy only helps in the two cells beside the goal.

## 10. Where it breaks

**The state hides something.** Show an agent one still picture of a ball in the air. Is it going up or down? The right move depends on it, and the picture cannot say. The Markov promise is broken. The cure is to put the missing part into the state: show the last few pictures, or add the speed.

**The discount is exactly 1.** Our proof needed $\gamma < 1$. In our grid without slipping, $\gamma = 1$ gives every free cell the value 1, because the goal is always reached in the end. Now all moves tie, `argmax` picks "up" everywhere, and the agent bumps into the top edge for ever. The values are correct and the behaviour is useless.

**There are too many states.** Our grid has 22 free cells. Let the goal move as well, and there are $22 \times 21 = 462$ pairs of agent and goal. Ten switches that can each be on or off multiply any count by $2^{10} = 1{,}024$. Larger problems therefore replace the table with a network.

**The reward is not what you meant.** The agent maximises the number you wrote. Pay 0.1 for each step that ends beside the goal, and at $\gamma = 0.95$ an agent that stands there and bumps into the edge for ever collects $0.1/(1 - 0.95) = 2$. Finishing is worth 1. The best policy is now to never finish. Read the best policy before you trust the reward.

## Exercises

**1. A prize far away.** A reward of 10 arrives with move number 21. What is it worth now at $\gamma = 0.9$ and at $0.99$? (Answer: the power is 20. $10 \times 0.9^{20} = 1.22$ and $10 \times 0.99^{20} = 8.18$)

**2. A general formula.** For the slippery row, let $p$ be the chance that a move works. Show that each step further from the goal multiplies the value by the same factor. (Answer: $V = \gamma p\, V_{\text{next}} + \gamma (1-p)\, V$, so the factor is $\gamma p / (1 - \gamma(1-p))$. With $p = 0.8$ and $\gamma = 0.9$ it is $0.72/0.82 = 0.878$, the number from section 7.)

**3. Predict the lab.** Without slipping, the shortest paths from the 21 starting cells add up to 87 moves. What average length do you expect for the optimal agent at slip 0.3? (Answer: $87/21 = 4.14$ moves, divided by $0.7$, is about 5.9.)

**4. Harder.** Write `policy_iteration(env, gamma)` with `policy_values` and `action_values`. (Answer: its values should agree with `value_iteration` to within the stopping error. Change an action only if the new one is better by a small margin, or ties may keep it going for ever.)

## Check yourself

<details>
<summary>Why is the far corner of the 3 by 3 grid worth 0.9 to the power 3, and not 4?</summary>

The goal is reached with the fourth move, and the first reward is not discounted. Move number n is multiplied by the discount to the power n - 1.
</details>

<details>
<summary>Somebody gives you V but not the transitions. Can you act?</summary>

Not directly. You do not know which state each action leads to. With Q you can: take the action with the highest number.
</details>

## Summary

- An agent maximises the return, a sum of rewards in which later ones count less.
- The value of a state is its expected return. The Bellman equation links it to the next reward and the next state's value.
- Value iteration takes the best action instead of the average and repeats. The error shrinks by at least the discount in every sweep.
- To act on V you need the rules of the world. To act on Q you do not.
- This needs a state that tells you enough, a table that fits, and known rules.

**Next: [5.25 Q-learning and DQN](25-q-learning.md).** We keep the grid and throw away the list of transitions.

## Further reading

- Sutton and Barto, [*Reinforcement Learning: An Introduction*](http://incompleteideas.net/book/the-book-2nd.html), second edition (2018). The full PDF is free on that page. Chapters 3 and 4 cover this lesson.
