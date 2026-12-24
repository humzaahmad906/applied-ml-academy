# 5.34 Project 5: An Agent That Sees

You have built networks that read pictures and agents that make choices. Here you join them. The agent gets a small picture of a grid and nothing else. It must find itself, find the goal, and walk there.

The training is the easy half. The harder half is the question that comes after it: when the agent fails, did it **see** badly or **act** badly? The project is built so that you can answer that with evidence.

**You need:** lessons [5.9](../beginner/09-small-cnn.md), [5.12](../beginner/12-values-and-bellman.md) and [5.31](31-ppo.md), and the ranges from [7.5](../../07-llm-applications/beginner/05-build-the-test-first.md). From the vision path you need only lessons 5.8 and 5.9. **Time:** about one to two days, much of it waiting for training on a CPU.

The code is in [`code/project_agent/`](../code/project_agent/). [`game.py`](../code/project_agent/game.py) holds the task and the scores, [`project.py`](../code/project_agent/project.py) runs one step at a time, and [`report.md`](../code/project_agent/report.md) is the empty report. The training has not been run yet, so this lesson gives no results.

## 1. The task

The world is the 5 by 5 `GridWorld` of lesson 5.12, with three walls. `render()` draws it as a picture of 40 by 40 pixels, 8 for each cell, with different colours for agent, goal and walls. In each episode the agent starts in a new cell and **the goal moves too**. It has 50 steps. Reaching the goal pays 1, everything else pays 0.

The moving goal matters. With a fixed goal the agent could learn one direction per cell and never look at the goal. Now the same cell needs different moves in different episodes.

**The best possible values.** With a discount of 0.95, a goal $d$ steps away is worth $0.95^{d-1}$. The longest shortest path in this grid has 8 steps, so its value is $0.95^7 = 0.698$. A goal next to the agent is worth 1. Those gaps are all that tells the agent to hurry.

### The pairs

There are $25 - 3 = 22$ free cells. A start and a goal must differ, so there are $22 \times 21 = 462$ pairs. We split them once, with a fixed seed:

| Part | Pairs | Use |
|---|---|---|
| Training | 300 | episodes start here |
| Validation | 62 | choose the learning rate |
| Test | 100 | opened once, at the end |

**A leak you must know about.** Suppose the pair (start A, goal G) is in the test set. An agent that trains on (start B, goal G) may walk *through* A on its way. Then it has seen the picture of the test pair, although no episode started there. We cannot remove this without cutting many paths short. So the script counts it, and you report the share.

This decides what you may claim. The test says how well the agent does **from starts it did not begin from**. It does not prove that the agent can read pictures it has never seen. Section 8 has a stricter version.

> Run it yourself: `python code/project_agent/project.py check`

This trains nothing. It checks that the parts do not overlap, that each goal can be reached, and that all 462 pictures are different. If two were the same, no agent could tell them apart.

## 2. The floor and the ceiling

**The floor is a random agent, and it is not zero.** The grid is small and 50 steps are many, so random walking often bumps into the goal. The `check` command prints this chance for the validation pairs. It is an exact sum, not a simulation: `random_success` starts with chance 0 everywhere and applies "average over four moves" 50 times, much like the sweeps of value iteration.

Look at that number before you train anything. A success rate that sounds good may be close to luck.

**The ceiling is value iteration.** It knows the rules and the goal, so it always takes a shortest path. Without slips it wins every time.

A well-trained agent belongs between the two. A poor one can land **below** the floor. We test it with its most likely action, and an agent that always does the same thing in a cell can walk in circles until the clock stops, while a random walker gets away in the end. So a score under the floor is not a bug in the script. Report both gaps.

## 3. The ladder

Each rung changes one thing. That is how you find out where the difficulty is.

| Rung | Input | What it adds |
|---|---|---|
| `coords` | 20 numbers: row and column of agent and goal, one-hot | acting only, seeing is solved |
| `pixels` | the picture | seeing *and* acting, learned from reward alone |
| `named` | the picture | the same network, but the encoder first learns to name both cells |

All rungs use `train_ppo` from lesson 5.31, the same number of steps, and the same tuning effort.

- `coords` against `pixels` tells you **what seeing costs**.
- `named` against `pixels` tells you **whether the reward alone is a poor teacher for the eyes**. A reward says "that went well" after many moves. A label says "the goal is in cell 13" for each picture.

Be honest about the third rung. It gets extra help: the cell labels of the 300 training pictures, and of the 62 validation pictures to choose the best epoch. In a simulator these labels are free. With a real camera, a person must make them. Say so in the report.

## 4. The encoder must know where

The obvious choice is `SmallCNN` from lesson 5.9. **It would be a poor one.** Stop here and work out why.

It ends with global average pooling. Each feature map becomes one number: how much of this feature is in the picture, *anywhere*. Move the goal from one open spot to another. The map moves with it, and its average stays the same. The network can report that there is a goal, but hardly where. Edges and walls leak a few hints, because they change the maps near them. For a shoe, not caring about the place was a strength. Here the place is the whole question.

So our encoder **flattens** its maps. Each position keeps its own weights in the next layer. Check the sizes with the rule from lesson [5.8](../beginner/08-convolution.md), $\lfloor (n + 2p - k)/s \rfloor + 1$, for kernel 3, stride 2 and padding 1:

| Layer | Output | Parameters |
|---|---|---|
| input | 3 x 40 x 40 | |
| convolution, 16 channels | 16 x 20 x 20 | $3 \times 16 \times 9 + 16 = 448$ |
| convolution, 32 channels | 32 x 10 x 10 | $16 \times 32 \times 9 + 32 = 4{,}640$ |
| convolution, 32 channels | 32 x 5 x 5 | $32 \times 32 \times 9 + 32 = 9{,}248$ |
| flatten, linear to 128 | 128 | $800 \times 128 + 128 = 102{,}528$ |

Together that is 116,864. Almost all of it sits in the flattened layer, which is the price for knowing where. The last maps are 5 by 5, so each position lies roughly over one cell of the grid.

Two small linear heads sit on top: four logits for the actor and one value for the critic. They share the encoder. Lesson 5.31 warned that a large value loss can drown the policy in a shared part. Here no return is above 1, so that danger is small.

## 5. Write down the pass mark

Commit this before the first training run.

1. **Above luck.** For the best pixel agent, the range of "success minus random" lies fully above zero.
2. **The gap is stated.** The report gives the distance to the ceiling and to `coords`, with ranges.
3. **Ten failures are shown,** picked by the script and not by you.
4. **The cause is named.** For each of them: seeing or acting, with the evidence.

There is no fixed success rate to reach. "The pixel agent is barely above random, because it cannot locate the goal" passes, if you show it. A high number without these four points does not.

## 6. The steps

### Step 1: find out how long it takes

> Run it yourself: `python code/project_agent/project.py once --rung pixels --steps 10240`

Time it, and work out the whole job. Each rung needs three rates on two tuning seeds, then five final runs. That is $3 \times 2 + 5 = 11$ runs, or 33 for the ladder. `STEPS` is 300,000 per run. That is a starting choice, not a tested one. If it takes too long, lower it **for all rungs**. If `coords` is still improving at the end on validation pairs, raise it for all.

### Step 2: tune, then train the final runs

```bash
python code/project_agent/project.py tune --rung coords
python code/project_agent/project.py final --rung coords
```

Then do the same for `pixels` and `named`. Start with `coords`. It is the quickest, and **if `coords` fails, do not touch the pictures.** The problem is then in the reward, the steps or PPO, and a better encoder cannot fix it.

`tune` scores each rate on the validation pairs, on seeds that are not used again. `final` trains seeds 0 to 4 and saves each agent. Success is measured with the most likely action, not a drawn one.

For `named`, the script also prints on what share of the validation pictures both cells were named correctly. If this is low, stop. The rung is then not what its name says, and more PPO will not explain anything.

### Step 3: open the test

First write into the report what you expect from each stress test below. Then:

> Run it yourself: `python code/project_agent/project.py test`

It refuses to run a second time.

**Success rate.** Each rung has 5 runs on the same 100 pairs, so 500 marks. They are *not* 500 independent facts. A hard pair is hard for all five runs, and an unlucky run is bad on all pairs. So `two_way_range` redraws both at once: five runs with repeats and 100 pairs with repeats, 5,000 times, and it takes the middle 95% of the means. With only five runs this range is still rough, so the script prints each run too.

**Steps over the shortest path,** for successes only. A value of 1 is perfect. Never report it alone. An agent that only wins when the goal is next to it needs 1 step where 1 is possible, and scores a perfect 1.

**Three changed worlds.** Nothing is trained again:

| World | What it asks |
|---|---|
| slip 0.1 | one move in ten does nothing: can the agent carry on from where it is? |
| new goal colour | did it learn "the goal", or "this shade of green"? |
| moved walls | did it learn to look at walls, or this one map? |

Before you read the last two, think about what training could have taught. The goal always had one colour and the walls never moved. Nothing told the agent that these could change. A drop there is a fact about the training data, not a surprise about PPO. Note that `coords` cannot see the walls at all, and that the new colour does not touch it. In the moved world, only test pairs whose two cells are free on the new map are used.

How to read the ladder:

- **`coords` near the ceiling, `pixels` far below:** acting is learned, seeing is the limit. Look at `named` next.
- **`named` clearly above `pixels`:** the reward was a weak teacher for the encoder. Labels, or more play, are the way forward.
- **`named` equal to `pixels`:** either the reward was enough, or seeing was not the problem. Step 4 tells which.
- **All three far below the ceiling:** suspect the common part, which is PPO, the steps and the reward.

## 7. Step 4: did it fail to see or to act?

> Run it yourself: `python code/project_agent/project.py failures --rung pixels`

The script draws ten failed episodes at random and walks through each one in two moves.

**Where did it go wrong?** A failed episode has 50 steps, and most of them are the *result* of the mistake. The script finds the **first** step that did not bring the agent closer to the goal. That is easy to check, because value iteration gives the distance from every cell.

**Did it know where things were?** We freeze the trained encoder, add one linear layer, and train only this layer to name the two cells on the training pictures. This is called a **probe**. Then we ask it about the picture at the first bad step:

- **The probe names a wrong cell:** the information was lost or blurred on the way. We call this a **seeing** failure.
- **Both cells are right:** the features held the answer and the policy still chose badly. We call this an **acting** failure.

**An example, with made-up cells.** The agent is in (0, 2), the goal in (4, 2). It moves left, away from every shortest path. The probe says agent (0, 2), goal (4, 3). That is a seeing failure: the goal is one column off. If the probe had said (4, 2), the same move would be an acting failure.

Know the limits of this tool. A probe shows that the information *can be read* from the features, not that the policy used it. And the probe makes its own mistakes, so the script prints its score on the validation pictures. If the probe is poor in general, "seeing" may only mean "poor probe". Then look at the picture yourself.

Look at the paths too. Some typical shapes:

- **Back and forth between two cells.** The most likely action in A leads to B, and the one in B leads back to A. A policy that draws its actions would escape in the end. Test that idea on *validation* pairs.
- **Pushing against a wall.** The agent knows the direction but not the way around.
- **Walking to a wrong place and staying near it.** It has the wrong idea of where the goal is.

## 8. Go further

Pick at most one, and use validation pairs only. The test set is closed now.

- **Goals it has never seen.** Keep three goal cells out of training completely. This removes the leak of section 1. Think first: the flattened layer has separate weights for each position. What did it learn about a goal in a position where none ever was?
- **Many maps.** Draw new walls in each training episode. Does the agent keep its score on moved walls? Give `coords` the walls too, or it cannot compete.
- **Position by another way.** Keep global pooling, but add two input channels that hold the row and the column of each pixel. Is that enough to tell where the goal is?

## 9. The report

Fill in [`report.md`](../code/project_agent/report.md). Put the answer first: does it see well enough to act, how far is it from the ceiling, and what limits it?

## 10. Mark your own work

One point for each line that you can **show**.

**Before training**
1. The pass mark was committed before the first run.
2. The report states the random floor and the ceiling.
3. You can explain in two sentences why the encoder flattens.

**A fair test**

4. All rungs had the same steps and the same number of tuning runs.
5. All choices were made on validation pairs, and the test was opened once.
6. All five runs are shown, not only the mean.
7. The report gives the share of test pairs that training passed through, and says what this means for the claim.
8. The extra labels of `named` are mentioned next to its score.

**What it means**

9. Success rate and extra steps are given together.
10. Your guesses for the stress tests were written down before the test, and the wrong ones are still there.
11. Ten failures were drawn by the script, and each has a cause with evidence.
12. The last section names one next step that follows from the failures.

**10 to 12:** ready to show. **7 to 9:** good, now fix the gaps. **Below 7:** go back to the first line you missed. Lines 5 and 6 are required. Without them the scores cannot be trusted.

## Summary

- Know the floor and the ceiling first. In a small world, luck alone goes a long way.
- Change one thing per rung. The difference between two rungs is the finding, not the best score.
- An agent that must know *where* needs an encoder that keeps positions.
- Split, but also ask what the agent meets on the way. Here the test pairs can be passed during training.
- When it fails, find the first bad step, and ask whether the information was there.

**Next: [5.35 From a Vague Request to a System That Sees or Acts](../advanced/35-from-request-to-system.md).** You can now train networks that you trust, build a vision tool that knows its limits, and find out why an agent fails. This is the end of the Intermediate level, and a good place to stop. If you go on, Advanced starts with one vague sentence from the head of a returns desk.
