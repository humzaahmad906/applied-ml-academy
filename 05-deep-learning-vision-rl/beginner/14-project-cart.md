# 5.14 Project 2: A Cart in a Small World

The cart of the returns desk brings a parcel to a shelf. It runs on a battery. Somebody wants to help it and pays 0.2 points each time it charges, "because an empty cart is useless". The next morning the cart stands at the charger and presses the button all day. It has more points than any cart that delivered a parcel.

Check it by hand. One press in every step, for ever, with a discount of 0.95, is worth

$$
0.2 + 0.95 \times 0.2 + 0.95^2 \times 0.2 + \dots = \frac{0.2}{1 - 0.95} = 4
$$

A delivery pays 1, once. The cart did exactly what the points asked for.

In this project you write such a world yourself, find the best result that is possible in it, let a table learn it by playing, and break the reward on purpose.

By the end you will be able to:

- choose a state that holds enough to decide well
- write the rules of a small world, and test them before anything learns from them
- put a learned agent between a floor and a ceiling
- predict with a short sum what a reward will really teach

**You need:** lesson [5.12](12-values-and-bellman.md), the first four sections of lesson [5.13](13-q-learning.md), and Python classes from [course 1](../../01-python-software-engineering/README.md). **Time:** one to two days. The computer needs only seconds or minutes of it.

The code is in [`code/project_cart/`](../code/project_cart/). [`cart.py`](../code/project_cart/cart.py) checks and plays a world, and [`report.md`](../code/project_cart/report.md) is the empty report. [`example_world.py`](../code/project_cart/example_world.py) is our solution. Open it after your own world passes the check. The packages are in the [set-up of the course](../README.md#setup).

## 1. The world

The floor is the 5 by 5 grid of lesson 5.12, with its three walls. Rows and columns count from 0. The shelf of this project stands nearer than the one in lesson 5.1: 6 moves from the desk, not 8.

```text
D  .  .  .  C        D  desk, cell (0, 0)
.  #  .  .  .        C  charger, cell (0, 4)
.  #  .  .  .        S  the right shelf, cell (4, 2)
.  .  .  #  .        #  wall
.  .  S  .  .
```

These rules are fixed:

- **Battery.** It holds 0 to 8 units.
- **Actions.** There are five: up, down, left, right and charge, with the numbers 0 to 4.
- **Moving.** Every try to move costs one unit. With chance 0.1 the cart slips and stays where it is, and the unit is gone. A move into a wall or the edge also costs a unit, and the cart stays.
- **Charging.** On the charger it fills the battery to 8. Anywhere else it does nothing, so there it means "stand still". It costs no unit, but it takes a step.
- **A good end.** The cart reaches the shelf: +1. This counts even if it used its last unit.
- **A bad end.** The battery is at 0 anywhere else, the charger included: -1. Somebody has to carry the cart.
- **All other steps** pay 0. The discount is 0.95.
- **A day** is one episode. It starts at the desk with 5, 6, 7 or 8 units, each equally likely, and is cut after 60 steps.

## 2. By hand, before any code

From the desk to the shelf it is 6 moves. From the desk to the charger it is 4, and from the charger to the shelf 6.

The cart stands at the desk with **6 units**. Should it go straight?

**Straight.** It needs six good moves in six tries:

$$
0.9^6 = 0.531
$$

**Over the charger.** The cart must arrive there with at least one unit left. So it needs at least four good moves in five tries. All five are good with chance $0.9^5 = 0.590$. Exactly one is bad with chance $5 \times 0.9^4 \times 0.1 = 0.328$, because the slip can come at any of five places. Together 0.918.

Now it has 8 units and needs at least six good moves in eight tries:

| Slips in eight tries | Chance |
|---|---|
| none | $0.9^8 = 0.430$ |
| one, in one of 8 places | $8 \times 0.9^7 \times 0.1 = 0.383$ |
| two, in one of 28 pairs of places | $28 \times 0.9^6 \times 0.1^2 = 0.149$ |
| together | 0.962 |

Both parts must work: $0.918 \times 0.962 = 0.883$.

**The way over the charger has 10 moves instead of 6, and it is the better one: about 88% against 53%.** No reward for charging was needed.

Do the same for 7 units, straight ahead: at least six good moves in seven tries. Step 4 will check your answer.

> Run it yourself: `python code/project_cart/cart.py hand`

This repeats the sums of this lesson and stops with an error if one is wrong.

## 3. The seven steps

You write one file, `code/project_cart/my_world.py`, with one class `World`. The parent class `Playable` turns your rules into a game with `reset` and `step`, so `value_iteration` and `learn_table` from the last two lessons work on it without a change.

```python
from cart import CELLS, CHARGE, CHARGER, SHELF, SIZE, WALLS, Playable
from grid_lab import MOVES, GridWorld, value_iteration


class World(Playable):
    def __init__(self, slip=0.1, full=8, pay_delivery=1.0, pay_empty=-1.0,
                 pay_charge=0.0, seed=0):
        super().__init__(seed=seed)
        self.slip, self.full = slip, full
        self.pay_delivery = pay_delivery
        self.pay_empty = pay_empty
        self.pay_charge = pay_charge
        self.n_states = ...                    # how many numbers encode() can give

    def encode(self, cell, battery): ...       # -> one whole number
    def decode(self, state): ...               # -> (cell, battery)
    def free_states(self): ...                 # -> list of all states that can exist
    def transitions(self, state, action): ...  # -> [(chance, next state, reward, ended)]


RULES = {}                                     # step 4
```

A cell is one number, `row * 5 + col`, as in lesson 5.12. `CELLS` holds the 22 free ones. `MOVES[action]` gives the change of row and column for the actions 0 to 3.

### Step 1: the state

A state must hold everything that the decision needs. The cell alone is not enough: at the desk, the best move with 8 units can differ from the best move with 5. So a state is a pair, cell and battery. The battery has 9 levels, 0 to 8, and there are $22 \times 9 = 198$ pairs.

A table wants one whole number for each state. `encode` makes it, and `decode` takes it apart again. Give each cell 9 numbers in a row, one for each battery level. Cell 2 with 3 units becomes $2 \times 9 + 3 = 21$. Going back, 21 divided by 9 is 2, with 3 left over. `divmod` gives both.

The numbers then run from 0 to 224, because the three wall cells get numbers too. `n_states` is the length of the table, and `free_states` lists the 198 that are used.

### Step 2: the rules

Write `transitions(state, action)`. It returns every outcome with its chance, as in `grid_lab.py`. Work out two cases on paper first:

- Desk, 5 units, action right. The cart lands in cell 1 with 4 units, chance 0.9, or stays in cell 0 with 4 units, chance 0.1. Nothing is paid, nothing ends.
- One cell above the shelf, 1 unit, action down. With chance 0.9 the cart is at the shelf: +1, ended. With chance 0.1 it has slipped and the battery is at 0: -1, ended.

A state that has already ended, at the shelf or with an empty battery, returns itself with chance 1, reward 0 and `True`.

> Run it yourself: `python code/project_cart/cart.py check`

It goes through all states and actions, with and without slips. Do the chances add up to 1? Is a wall ever entered? Does the battery go up only at the charger? Does a push against a wall cost a unit? Does an ended state stay ended? It stops at the first fault and names the cell, the battery and the action.

**Do not go on before it passes.** A learner does not complain about a wrong rule. It learns to use it. If a slip costs no unit in your code, the cart looks better than any real cart could be.

### Step 3: the ceiling

> Run it yourself: `python code/project_cart/cart.py ceiling`

This runs `value_iteration` from lesson 5.12 on your world. For each number of units it shows how a day of the best cart ends: delivered, empty, or still out after 60 steps. These are exact chances, not a simulation.

Compare the line for 6 units with your sum. If the ceiling is far below it, look for a mistake in your sum or your rules. If it is a little above, what can the best cart do that your fixed plan cannot?

Then look at the moves:

> Run it yourself: `python code/project_cart/cart.py show --units 8`

Two ways to the shelf have 6 moves, one along the left side and one along the top. Which one does the best cart take with 8 units? Find the reason. It belongs in your report.

### Step 4: two floors

A ceiling says what is possible. A floor says what is cheap: a random cart, and two simple rules that you write yourself. A rule is a function that takes the cell and the battery and returns an action:

- **straight:** always take the shortest way to the shelf
- **charge first:** in the top row with fewer than 7 units, go to the charger and fill up. Otherwise go straight

Why "in the top row"? A rule sees only the state of this moment, and it cannot remember a plan. Without that condition, a cart with 2 units would turn round one move before the shelf.

The plain grid of lesson 5.12 knows the shortest way:

```python
_, TO_SHELF = value_iteration(GridWorld(walls=WALLS, goal=divmod(SHELF, SIZE)))


def straight(cell, battery):
    return int(TO_SHELF[cell])


RULES = {"straight": straight}
```

Add the second rule in the same way, and put it into `RULES`.

> Run it yourself: `python code/project_cart/cart.py rules`

With 6 units, "straight" must give the 53% from section 2, because it is the same plan. How close does "charge first" come to the ceiling? A rule of four lines can be a serious rival for anything that learns.

### Step 5: learn by playing

Now the cart gets no list of rules. It gets `step`, and `learn_table` from lesson 5.13: Q-learning with a rate that falls with the number of visits. In 3 of 10 steps it tries a random action.

**Predict first.** With 5,000 steps, how often will the cart have seen the shelf? Look at the line of the random cart in step 4, then write your guess down.

> Run it yourself: `python code/project_cart/cart.py learn --steps 5000 20000 100000 300000`

There is one line for each budget and seed. "Seen" counts the deliveries during training. The next four columns give the chance of a delivery for each number of units at the start, when the learned table plays without random moves. The last two give the average share of days that end empty or never end.

- **"Seen" is 0 or close to 0.** The cart has learned almost nothing about the shelf. What has it learned instead? Look at the last two columns.
- **The seeds differ a lot.** One seed alone would be luck. Report all three.
- **The chance is close to that of "straight".** The cart has not yet learned that the charger is worth the detour.
- **The chance is above the ceiling by more than a hair.** The ceiling has the highest *value*, in which late deliveries count less, so a tiny difference is possible. A clear one is a bug.

A learned table may stay below the ceiling. That is a finding, not a failure. Say how far below.

### Step 6: break it on purpose

Give the helpful reward from the beginning of this lesson:

```bash
python code/project_cart/cart.py ceiling --pay-charge 0.2
python code/project_cart/cart.py learn --pay-charge 0.2
```

Look at "still out", and at the value next to it. A high value without deliveries means that **the number that you maximise and the thing that you want have come apart.**

Now find a second reward of your own that sounds sensible and gives silly behaviour. Do a sum first: what does the good behaviour earn, and what the silly one? Two ideas:

- **Pay for each move that brings the cart nearer to the shelf.** A cart can step forward, step back, and step forward again. If each step forward pays $p$, this dance pays in every second step: $p / (1 - 0.95^2)$, about $10p$, if we forget the battery. For which $p$ could that beat a delivery? You change `transitions` for this one.
- **Punish an empty battery much harder,** for example with `--pay-empty -10`. It sounds careful. Compare the deliveries with step 3.

If your reward does no harm, report that, and try a larger one. The size matters, not only the idea.

### Step 7: a question without a trap

Set the reward back. In step 3, `ceiling` also shows a day that starts with 4 units. Look at how it ends, and at the map:

> Run it yourself: `python code/project_cart/cart.py show --units 4`

A point means that nothing beats standing still. Why does the best cart stand at the desk?

<details>
<summary>Open this after you have your own answer</summary>

With 4 units it can never reach the shelf. The charger is exactly 4 moves away, and even without a slip it gets there with an empty battery. So every way ends at -1 or nowhere. Standing still costs nothing, and 0 is more than -1.
</details>

A cart that stands still without a word does not help the shop. Change the world so that the cart **asks for help**: a sixth action that calls a person and ends the day. Write it as a second class in your file, `class HelpWorld(World)`, with `n_actions = 6`, and run:

```bash
python code/project_cart/cart.py ceiling --class HelpWorld
```

`cart.py` shows such a day under "other end". Use `check` only for `World`, because it knows only the rules of section 1.

**What should a call cost?** Suppose a call is worth -0.3. If waiting is still free, the cart will never call, because 0 is more than -0.3. So waiting must cost something. With -0.02 for each step, waiting for ever is worth $-0.02 / (1 - 0.95) = -0.4$. Now a call is the better choice. Choose your own numbers, do this sum with them, and check that a cart with 6 units still delivers.

## 4. The report

Fill in [`report.md`](../code/project_cart/report.md). One question needs no code: what does a real cart have that this world leaves out? Think of people on the floor, or of a battery that ages.

## 5. Mark your own work

One point for each line that you can **show**.

1. `check` passes on your own world.
2. The sum by hand was done before the first `ceiling`.
3. The ceiling and both floors stand in one table with the learned cart.
4. Three seeds are shown, not only the best one.
5. The budget at which learning starts to work is named.
6. The reward for charging has a sum next to what the cart did.
7. The second wrong reward is your own, and has a sum too.
8. Step 7 has a decision, with the numbers that led to it.
9. The report names what this world leaves out.
10. It ends with one next step that follows from your results.

**8 to 10:** ready to show. **6 or 7:** close the gaps first. **Below 6:** go back to the first line you missed. Line 1 is required.

## Exercises

**1. A larger battery.** How many states has the world with a battery of 20 units? (Answer: 21 levels, 0 to 20, so $22 \times 21 = 462$.)

**2. The forgotten battery.** A student uses only the cell as the state. What will the learned table do at the desk? (Answer: it has one row for the desk, so it takes one best move for all battery levels. That is right for some mornings and wrong for others.)

**3. The first delivery.** Why does it take the learner so long to find it? (Answer: only the shelf pays. A cart that walks at random has to reach it before the battery is empty. Until then it learns only about empty batteries.)

## Check yourself

<details>
<summary>How do you find out whether a state holds enough?</summary>

Ask whether two situations with the same state may need different moves, or have different chances for what comes next. If yes, something is missing.
</details>

<details>
<summary>The value is high and the parcels stay at the desk. What happened?</summary>

The reward pays for something other than deliveries. The agent maximises the points, not your wish.
</details>

## Go further

Give your world its own `starts()`, which returns states in many cells with different units. Does the cart need fewer steps to learn now? `cart.py` still judges it from the desk.

## Summary

- The state must hold everything that the decision needs. Here that is the cell and the battery.
- Test the rules of a world before anything learns from them.
- Know the ceiling and the floors first. A learned score means little without them.
- An agent earns points in the cheapest way that the rules allow. Do the sum for the silly behaviour before you add a reward.
- If the best policy is useless in the shop, change the world, not the learner.

**Next: [5.15 Optimisers: from SGD to AdamW](../intermediate/15-optimisers.md).** You can now build and train a network, start from a pretrained one, and teach an agent in a world that you described yourself. This is the end of the Beginner level, and a good place to stop. If you go on, Intermediate begins with the rule that turns gradients into steps, and with a fair race between two such rules.

## Further reading

- OpenAI, [*Faulty reward functions in the wild*](https://openai.com/index/faulty-reward-functions/) (2016). A boat in a racing game scores more by circling in a lagoon than by finishing the race.
- Gymnasium, [*Create a custom environment*](https://gymnasium.farama.org/introduction/create_custom_env/). The same task with the interface that is used at work.
