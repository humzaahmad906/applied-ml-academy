# 5.32 A World to Learn In: Environments, Rewards and the Gap to Reality

The cart of the returns desk gets 1 point when it brings an item to the right shelf. It learns slowly, so somebody helps: 0.2 points for each step that brings the cart closer. The next day it drives to the cell in front of the shelf and dances. One step away, one step closer, for ever. No parcel arrives.

The cart is not stupid. It has done the sum. (The desk and the cart are invented.)

Until now the world was given. Here we build it, decide what it pays, and see how wrong it may be before the plan breaks.

By the end you will be able to:

- work out on paper whether a bonus changes what the agent wants
- write a bonus that cannot change the best behaviour, and prove it
- build an environment with the Gymnasium interface, and test it for faults that the official check cannot see
- say when an error in a simulator matters, and when it does not
- choose between measuring a number of the real world and training over a range of it

**You need:** values and value iteration from [5.12](../beginner/12-values-and-bellman.md), Q-learning and time limits from [5.13](../beginner/13-q-learning.md). The methods of 5.29 to [5.31](31-continuous-actions.md) can learn in such worlds, but you need none of their formulas here. **Time:** about 2.5 hours.

The code is in [`code/env_lab.py`](../code/env_lab.py). The packages are in the [set-up of the course](../README.md#setup).

## 1. The sum of the dance

The cart stands one step from the shelf. The discount is 0.95.

**Deliver.** One step closer pays 0.2, and the delivery pays 1. Both come with the first move, so the value is $0.2 + 1 = 1.2$. Then the trip is over.

**Dance.** The step away pays nothing. The step back pays 0.2, one move later, so it counts $0.95 \times 0.2 = 0.19$. After two moves the cart is where it began, and everything repeats with a factor of $0.95^2 = 0.9025$:

$$
\frac{0.2 \times 0.95}{1 - 0.95^2} = \frac{0.19}{0.0975} = 1.95
$$

![Driving in is worth 1.2, dancing in front of the shelf is worth 1.95](../images/reward-dance.svg)

The dance wins. With a bonus of 0.1 the dance is worth 0.97 and the delivery 1.1, so the cart delivers. Where is the border? For a bonus $b$ the dance is worth $9.744\,b$ and the delivery $1 + b$. They are equal at

$$
b = \frac{1}{9.744 - 1} = 0.114
$$

A bonus of 0.11 helps the cart. A bonus of 0.12 stops all deliveries.

An agent that collects reward in a way that its designer did not want is said to do **reward hacking**. The paper [*Concrete Problems in AI Safety*](https://arxiv.org/abs/1606.06565) (2016) lists it as one of five practical problems.

**Before you train with a bonus, look for a loop.** Does a circle of moves pay each time around? Then add up what it is worth for ever, and compare that with doing the job.

## 2. A bonus that cannot change the best behaviour

The bonus had a hole: the step back was paid and the step away was free. So the step away must cost the right amount.

Give each cell a number, the **potential** $\Phi$. Here we take minus 0.1 for each step of distance to the shelf. The shelf itself has potential 0. For each move the cart then gets, on top of the normal reward,

$$
F = \gamma\, \Phi(\text{new cell}) - \Phi(\text{old cell})
$$

### By hand

The cart is 3 steps away, so its potential is -0.3. It drives straight in:

| Move | Bonus | Discounted |
|---|---|---|
| 3 to 2 | $0.95 \times (-0.2) + 0.3 = 0.11$ | 0.11 |
| 2 to 1 | $0.95 \times (-0.1) + 0.2 = 0.105$ | $0.95 \times 0.105 = 0.09975$ |
| 1 to 0 | $0.95 \times 0 + 0.1 = 0.10$ | $0.9025 \times 0.10 = 0.09025$ |

The sum is 0.30. Now the cart makes one step the wrong way first. From 3 to 4 it gets $0.95 \times (-0.4) + 0.3 = -0.08$, from 4 to 3 it gets $0.95 \times (-0.3) + 0.4 = 0.115$, and then 0.11, 0.105 and 0.10 as before. With the discount: $-0.08 + 0.1093 + 0.0993 + 0.0900 + 0.0815 = 0.30$. The same sum.

What about a cart that never moves? A push against a wall leaves the distance at 3, and pays $0.95 \times (-0.3) + 0.3 = 0.015$. For ever, that is $0.015 / 0.05 = 0.30$. The same again.

### Why it is always the same

Add the discounted bonuses of any path $s_0, s_1, \dots, s_n$:

$$
\big(\gamma \Phi(s_1) - \Phi(s_0)\big) + \gamma\big(\gamma \Phi(s_2) - \Phi(s_1)\big) + \dots
+ \gamma^{n-1}\big(\gamma \Phi(s_n) - \Phi(s_{n-1})\big)
$$

Every potential in the middle, such as $\gamma\Phi(s_1)$, is added once and taken away once. What is left is

$$
\gamma^n\, \Phi(s_n) - \Phi(s_0)
$$

If the path ends at a real ending, $\Phi(s_n) = 0$. If it never ends, $\gamma^n$ goes to 0. In both cases the sum is $-\Phi(s_0)$. It depends only on the start, so every policy gets the same extra, and the best one stays the best. Ng, Harada and Russell [published this](https://www.cs.utexas.edu/~shivaram/readings/b2hd-NgHR1999.html) in 1999 under the name **reward shaping**.

What is it good for, if the total never changes? The news arrives *earlier*. Without a bonus it comes at the shelf. With it, the first move already says "good direction".

Three conditions are easy to break:

- **The potential of every real ending is 0,** bad endings included. Otherwise the last term stays, and the agent is paid for ending in one place and not in another.
- **The discount in $F$ is the discount of the agent.** With another one, the middle no longer cancels.
- **A time limit is not an ending.** Keep the potential of the last cell there, as you keep its value (lesson 5.13).

In code, the class `Bonus` builds on the `GridWorld` of lesson 5.12:

```python
def extra(self, state, new):
    if self.kind == "closer":
        return self.bonus * float(self.away[new] < self.away[state])
    if self.kind == "potential":           # potential = -bonus x distance, so 0 at the goal
        return self.gamma * -self.bonus * self.away[new] + self.bonus * self.away[state]
    return 0.0
```

> Run it yourself: `python code/env_lab.py reward`

For each bonus it finds the best plan with value iteration, trains three tables with Q-learning, and counts from how many of the 21 cells the cart delivers. First use section 1 to predict the lines for "closer" with 0.1, 0.12 and 0.2 on a dry floor.

How to read it:

- **The best plan does not deliver:** the reward is wrong. More training makes it worse, because a better learner finds the dance sooner.
- **The best plan delivers and the tables do not:** the reward is fine. The problem is the learning: steps, exploration, rate.
- **The lines with slip 0.2 differ from the dry ones:** the border moves with the world. Check a bonus again in each new one.

**The simplest safe choice is no bonus at all.** Add one only if the agent cannot find the goal without it.

## 3. Four parts, four questions

Answer these in writing before you train.

**1. What does the agent see? Is it enough to choose well?** In [Project 2](../beginner/14-project-cart.md) the cart had a battery. The same cell needs one move with a full battery and another with a low one, so the cell alone is not enough. A harder case: a motor that reacts one step late. The last move has not happened yet when you choose the next one, so it belongs into what the agent sees. Ask: can two situations look the same and need different moves?

**2. What may it do?** Is each action possible on the real machine? If the real cart needs a second to turn, a world in which it turns at once teaches moves that do not exist.

**3. When does it end?** Is it a real ending, after which nothing more can be earned? Or did a clock run out (lesson 5.13)?

**4. What is paid, and by whom?** Can the agent get it without doing the job? And who measures it? A simulator knows the exact distance. If the agent goes on learning on the real floor, a real sensor must know it too.

## 4. The interface and the tests

[Gymnasium](https://gymnasium.farama.org/introduction/create_custom_env/) is the common interface (page read on 24 December 2026). A class of your own needs two spaces, which describe what the agent sees and does, and two methods:

```python
class CartEnv(gym.Env):
    def __init__(self, world=None):
        self.world = world or Bonus("potential", 0.1, slip=0.1)
        self.observation_space = gym.spaces.MultiDiscrete([5, 5, 61])   # row, column, battery
        self.action_space = gym.spaces.Discrete(4)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.world.rng = self.np_random        # one source of luck, set by the seed
        self.world.reset(start=(options or {}).get("start"))
        self.battery, self.over = 60, False
        return self._look(), {}
```

`step(action)` returns the new observation, the reward, `terminated`, `truncated` and a dictionary with extra information. The line `super().reset(seed=seed)` makes the random generator `self.np_random`. All luck must come from it. Otherwise the seed does not fix the episode.

In this world each move costs one unit of 60, and the clock stops a trip after 50 moves. So a healthy cart never runs dry.

### What the official check sees

```python
from gymnasium.utils.env_checker import check_env
check_env(CartEnv(), skip_render_check=True)
```

[`check_env`](https://gymnasium.farama.org/api/utils/) tests the form: the spaces, the arguments of `reset`, the types that `step` returns. It also compares the first step after two resets with the same seed. Always run it. But it does not play your task to the end, and it cannot know what you meant. So write five small tests of your own:

1. **Same seed, same actions, same episode.** Compare whole episodes, not one step.
2. **A random agent plays 1,000 episodes.** No error, each observation inside the space. For each last step, ask the world and not the flag: is `terminated` true exactly when the cart is at the shelf or the battery is empty?
3. **A rule written by hand solves the task.** Ours takes any move that shortens the distance. Without a rule you do not know that the task can be solved.
4. **After an ending, `step` refuses.** Any error will do.
5. **`reset` resets everything.** Play an episode, reset, and compare with a new environment under the same seed.

### Three planted bugs

The script has three broken versions:

- **The battery** keeps its level after `reset`.
- **The clock:** the time limit is reported as `terminated=True`.
- **Paid twice:** after the shelf one more step is accepted, and it pays 1 again.

First write down which test finds which bug, and whether Gymnasium's check would find it too. Then:

> Run it yourself: `python code/env_lab.py check`

How to read it: a bug found by several tests is no problem. A bug found by none would be, because nothing crashes, and the agent learns in a world that you never described. Look at the clock in particular. Without the second half of test 2, all five tests could pass.

## 5. The simulator is wrong. Does it matter?

Every simulator is wrong. The question is whether the error changes the decision. Take a new floor, 5 by 5 without walls. The cart starts at the left end of the middle row, and the shelf is at the right end. Below the middle row lies a ramp. A cart that gets onto it rolls down. That costs 1 and ends the trip.

- **The short way** goes straight along the edge of the ramp, in 4 moves. Three of them can end on the ramp, each with chance $q$.
- **The long way** goes one row up first, then across and down again, in 6 moves. For the sum by hand we call it free of danger.

Without falls, the short way is worth $0.95^3 = 0.857$ and the long way $0.95^5 = 0.774$. Now let $q$ grow. The first move is safe. A fall can come with move 2, 3 or 4, if the cart has survived until then:

$$
V_{\text{short}} = 0.95^3 (1-q)^3 - q\,\big(0.95 + 0.95^2 (1-q) + 0.95^3 (1-q)^2\big)
$$

| $q$ | Delivery part | Falling part | Short way | Long way |
|---|---|---|---|---|
| 0 | 0.857 | 0 | **0.857** | 0.774 |
| 0.01 | 0.832 | -0.027 | **0.805** | 0.774 |
| 0.02 | 0.807 | -0.053 | 0.754 | **0.774** |

**One more fall in a hundred moves turns the best plan around.** A simulator with a dry floor always takes the short way. It is wrong about the one number that decides.

A simulator can also be very wrong and do no harm. If the ramp lay in a corner that no good route comes near, any error about it would leave the plan as it is.

So before you improve a simulator, ask: **for which values of this number would I choose another plan?** If the true value is surely far from the border, leave it. If it may be close, measure.

## 6. Measure what you can

How slippery is the real floor? Drive the cart 40 moves, far from the ramp, and count how often it lands beside its aim. Suppose 10 of 40. That is 25%, and the 95% range (Wilson's formula, in the script as `estimate_slip`) goes from 14% to 40%.

Do you need more moves? Make a plan for 14% and one for 40%. **If both give the same route, 40 moves were enough.** If the routes differ, the border lies inside your range, and more test moves are worth their price.

Counting works for one number. For the rest, **replay**. Record a real drive: each state, each action, and the state that followed. Put the simulator into the recorded state, give it the recorded action, and compare what comes out.

Go back to the recorded state for each step. If the simulator runs on by itself for 50 moves, a small error at move 3 changes everything that follows. One-step errors can be sorted. Are they larger in turns? With a full load? That tells you what to repair. Check the repair on a second recording.

Where the world is random, compare shares over many steps, as we did with the slips.

## 7. Randomise what you cannot measure

Some numbers cannot be measured, or they change each day. Then train in many versions of the world, so that the real one is, with luck, just one more. This is called **domain randomisation**.

**By hand.** All you know is that the chance of a fall on the ramp side is 0, 1, 2 or 5 in 100. Take the four as equally likely. The short way is worth 0.857, 0.805, 0.754 and 0.606. The average is

$$
\frac{0.857 + 0.805 + 0.754 + 0.606}{4} = 0.756
$$

The long way is worth 0.774 in each of the four worlds. So an agent that trains in all of them takes the long way. In two of the four worlds this is *not* the best route. It gives up a little there to lose less in the last one.

**If the range is far too wide, the agent becomes timid.** It takes detours on the real floor because of floors that do not exist. So measure first, and make the range as wide as your ignorance and no wider.

Three papers show how far the idea goes:

- **Pictures.** [Tobin and others (2017)](https://arxiv.org/abs/1703.06907) trained an object detector on simulated pictures only, with random textures, lights and camera positions. It then worked on real pictures.
- **Forces.** [Peng and others (2017)](https://arxiv.org/abs/1710.06537) drew new masses, friction and delays for a robot arm that pushes a puck, and used the policy on the real arm without training there.
- **A range that grows.** [OpenAI (2019)](https://arxiv.org/abs/1910.07113) let the ranges become harder automatically during training, for a robot hand that turns a cube.

With the robot arm, the masses stay fixed for a whole episode. So an agent with a memory can notice "this one is heavy" and adapt. Our script draws a new slip for each move, which is the same as planning with the average chance. It shows a careful plan, but not an agent that adapts.

## 8. The lab: which simulator makes the best plan?

The real floor has a slip of 0.2: a move goes sideways with that chance, half of the time to each side. So next to the ramp, $q$ is 0.1. The planner makes the best plan for seven simulators, with slips from 0 to 0.6. Two more plans use 40 test moves: one takes the measured share, one draws from the whole measured range. All nine are judged on the real floor.

**Before you run it, write down:**

1. Which simulators send the cart along the ramp?
2. Which costs more, a simulator that is too careless or one that is too careful?
3. How far below 0.2 can the slip go before the plan gets clearly worse?

> Run it yourself: `python code/env_lab.py gap`

**What keeps it honest.** `judge` follows all chances exactly, so there is no luck in the scores. The only luck is in the 40 test moves. Change it with `--seed 1` and see whether the last two lines hold.

**How to read it.**

- **"promised" against "real":** what the simulator expected of its own plan, and what the floor gave. A large gap means that you cannot use the simulator to *score* a plan. The plan can still be good.
- **Deliveries and falls, not only the value.** Two plans with similar values can differ in falls. If the shop says that a fall is worse than -1, change the reward and plan again.
- **The number of moves** shows which plans are timid.
- **Several simulators give the same plan:** then the difference between them did not matter.

Then try `--real 0.02`, a floor that is nearly dry, and see what caution costs there.

## 9. From the simulator to the floor, in order

1. **Test the simulator** against recordings, one step at a time.
2. **Repair** what you can measure, if it can change the plan.
3. **Randomise** the rest, within a range that you can defend.
4. **Try the policy in a simulator that it never trained in,** for example with other friction or from another program. A second one is less likely to have the same mistake.
5. **A few real trips,** with a speed limit that the policy cannot change, and a person at the stop button.

A few trips prove little. Lesson [5.42](../advanced/42-world-models-and-robots.md), section 6, reads ten tries, and lesson [5.43](../advanced/43-how-much-evidence.md) shows how many you need.

If you have only a log of what somebody else did, see lesson [5.41](../advanced/41-recorded-data-and-planning.md). A simulator can also be a network, trained on recordings (lesson 5.42).

## 10. Where it breaks

**The reward is tuned until the video looks good.** Then two agents are compared by their rewards, but each had a different one. Fix one score that is never used for training, such as deliveries in 100 trips, and compare with that.

**The policy has found a mistake in the physics.** It gets speed from a corner, or slides through a wall. So look at the *best* episodes too.

**The bonus is safe and the learner still fails.** A potential does not change which plan is best. It can still mislead a learner for a long time, if it points into a dead end, as a distance measured straight through a wall does. Ours is measured around the walls.

Language models that are trained with rewards have the same trouble. Lesson [7.35](../../07-llm-applications/advanced/35-grpo.md) attacks such a reward before training starts.

## Exercises

**1. Dance or deliver?** The bonus is 0.15 for each step closer, and the discount is 0.95. The cart is one step from the shelf. (Answer: the dance is worth $0.15 \times 9.744 = 1.46$, the delivery $1.15$. It dances.)

**2. The vacuum robot.** It is paid for each gram of dirt that it picks up. Name a way to earn without cleaning, and a better reward. (Answer: it can drop dirt and pick it up again. Pay for the state of the floor and not for the action, for example for the clean area at the end.)

**3. No slip seen.** The cart made 20 test moves, and none slipped. May you set the slip to 0? (Answer: no. With a slip of 14%, 20 good moves in a row still have a chance of $0.86^{20} \approx 5\%$. And a few percent can turn the plan around. Take more moves, or plan with a range.)

**4. The clock.** Your environment returns `terminated=True` at the time limit. What does the agent learn? (Answer: that a good state at the limit is worth nothing more. Without the clock in the observation, the same state gets two different targets. See lesson 5.13, exercise 4.)

**5. Harder.** Somebody adds -2 to every step "so that the cart hurries". On the floor with the ramp, without slips, compare four moves to the shelf with two moves onto the ramp. (Answer: the shelf gives $-2 - 1.9 - 1.805 + 0.857 \times (-2 + 1) = -6.56$. The ramp gives $-2 + 0.95 \times (-2 - 1) = -4.85$. The cart jumps. A constant for every step is not harmless, because it also pays for ending early.)

## Check yourself

<details>
<summary>Why does the potential close the hole of the "closer" bonus?</summary>

Over any path the potentials in the middle cancel, and the sum depends only on the start. A circle cannot earn anything extra.
</details>

<details>
<summary>Gymnasium's check passes. What do you still not know?</summary>

Whether the world is the one you meant: which endings are real, whether the goal can be reached, whether a reward is paid too often.
</details>

<details>
<summary>Your simulator is wrong by 10% on some number. What do you ask first?</summary>

Whether the best plan changes within that 10%. If not, leave it. If it does, measure the number, or train over a range of it.
</details>

## Summary

- An agent maximises what you pay. Look for loops that pay, and add up what they are worth for ever.
- A bonus made from a potential cancels along every path, so the best plan stays the best. The potential of a real ending must be 0.
- The official check tests the form of an environment. Five tests of your own ask whether the world is the one you meant.
- A wrong simulator matters where the error can change the plan. Ask for the border before you ask for more digits.
- Measure what you can, randomise the rest within a range that you can defend, and move to the real floor in small steps.

**Next: [5.33 Project 5: An Agent That Sees](33-project-agent-that-sees.md).** You combine the two halves of this course: a network that reads a picture, and an agent that acts on it.

## Further reading

- [Gymnasium: Create a Custom Environment](https://gymnasium.farama.org/introduction/create_custom_env/).
- Amodei and others, [*Concrete Problems in AI Safety*](https://arxiv.org/abs/1606.06565) (2016). Reward hacking and four related problems.
- Peng and others, [*Sim-to-Real Transfer of Robotic Control with Dynamics Randomization*](https://arxiv.org/abs/1710.06537) (2017).
