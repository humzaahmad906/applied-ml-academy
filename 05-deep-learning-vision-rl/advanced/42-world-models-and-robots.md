# 5.42 World Models and Robot Policies

A robot arm should put a cup on a shelf. Each try takes a minute, and some tries break the cup. PPO in lesson 5.30 used 100,000 steps for a pole on a cart. At ten steps a second, that is almost three hours of arm movement for a toy problem, and somebody has to pick up the cup each time.

Two ideas promise a way out. Let the robot practise in a **learned world**, where cups cost nothing. Or take a large model that already knows what a cup is, and teach it to move. We look at both, and then ask: did it really work?

By the end you will be able to:

- choose what a world model should predict, and say what each choice forgets
- explain how Dreamer learns from imagined steps, and where that goes wrong
- turn robot movements into tokens, and say why many models use flow matching instead
- choose the length of an action chunk
- plan a robot test that can tell a real gain from luck

**You need:** actor and critic ([5.30](../intermediate/30-ppo.md)), cloning, planning and MuZero ([5.41](41-recorded-data-and-planning.md)), and the idea of flow matching (below, or in full in section 1 of lesson [5.39](39-image-and-video-generation.md)). **Time:** about 2.5 hours.

The code is in [`code/world_model_lab.py`](../code/world_model_lab.py). `python code/world_model_lab.py sums` repeats the sums below.

**Two ideas from the vision path, in short.** **Flow matching:** a network learns a speed. You start at random noise and follow that speed in a few steps to a finished picture, or here to a finished movement. **Collapse:** a network that is judged only by its own features can return the same numbers for every picture and get a perfect loss.

## 1. What should the model predict?

A **world model** takes a state and an action, and returns the next state. Lesson [5.41](41-recorded-data-and-planning.md) learned one and planned with it. There the state was a cell of a grid. Here it is a camera picture. An encoder turns the picture into a short vector, the state, and a second network imagines the next state. But how do we check a vector that the network made up?

![Two ways to check an imagined state](../images/two-targets.svg)

### Predict pixels

Draw the next picture from the imagined state, and compare it with the real one. The network cannot change what the camera saw.

*By hand.* The robot sees 10,000 grey pixels. Half of them show a tree in the window, and its leaves flicker at random between 0 and 1. The best guess for each leaf pixel is 0.5, with a squared error of 0.25. That makes $5{,}000 \times 0.25 = 1{,}250$, and no training can lower it.

The cup covers 20 pixels, with value 1 on a background of 0. Suppose the model puts the cup in the wrong place. It is wrong on 20 pixels where the cup is, and on 20 where it is not: an error of 40. Of the total of 1,290, that is **3%**. The mistake that ruins the task hardly shows in the loss.

And the state has limited room. If it must also help to redraw the *current* picture, as in many designs, the leaves compete with the cup for that room, and the leaves have more pixels.

### Predict features

So compare states instead. Encode the real next picture too, and ask the imagined state to match. The encoder may now leave out the leaves, because nobody asks for them.

There is a catch, the same one as in lesson [5.35](35-learning-without-labels.md). Let the encoder return $(0, 0, 0)$ for every picture, and let the imagined state be $(0, 0, 0)$ too. The loss is perfect: 0. The model has **collapsed**. The same cures apply: no gradient into the target, a slow copy of the encoder as the judge, or a penalty when the numbers stop varying.

This family is called **JEPA**, a joint-embedding predictive architecture ([Assran and others](https://arxiv.org/abs/2301.08243)). [V-JEPA 2](https://arxiv.org/abs/2506.09985) (June 2025) learned from over a million hours of video, without actions. Then it saw less than 62 hours of robot video *with* actions. With that, arms in two labs that were new to it picked and placed objects by planning toward a goal picture. The authors also planned with a video generator on the same graphics card. It needed 4 minutes for each action. Their model needed 16 seconds, with ten times as many candidates, and did better in reaching, grasping and placing. That is still far too slow to catch a falling cup.

### What each one forgets

| The model must predict | It drops | It breaks when |
|---|---|---|
| pixels | nothing on purpose | large, busy, useless things fill the picture |
| features of the next state | what cannot be predicted, such as leaves | it collapses, or drops a small thing you need |
| only reward and value, as [MuZero](https://arxiv.org/abs/1911.08265) does | all that does not change the reward | the task changes |

A clock on the wall is useless and *easy to predict*, so a feature model may keep it. "Unpredictable" and "useless" are two different things. Only a reward can say what is useful.

## 2. Practising in imagination

What can you do with a world model? Lesson 5.41 planned with it at every step. **Dreamer** ([Hafner and others](https://arxiv.org/abs/1912.01603)) uses it as a place to practise:

1. Act in the real world for a while, and store everything.
2. Train the world model on the store. It also learns to predict the reward.
3. Start from a stored state. Let the *actor* choose actions and the *world model* answer, for a few steps. No picture is drawn. Train actor and critic on these imagined steps.
4. Repeat.

When it acts, there is no search: one pass through the actor.

![Dreamer: learning the world from pictures above, practising without pictures below](../images/dreamer-two-halves.svg)

Pictures appear only in the upper half, so practising is cheap. The authors' own drawing is [Figure 3 of DreamerV3](https://arxiv.org/abs/2301.04104).

*By hand.* An imagined walk of three steps earns nothing. In the last state, the critic says 0.8. With $\gamma = 0.9$, the first state is worth

$$
0 + 0 + 0 + 0.9^3 \times 0.8 = 0.583
$$

So three imagined steps carry news about a reward that lies much further away.

**Why so few steps?** Say that each imagined step has a chance of 3% to go off the true path. After 15 steps, $0.97^{15} = 63\%$ of the walks are still sound. After 100 it is 5%. The actor also has a motive: it is paid for high imagined rewards, so it moves to places where the model is wrong in its favour. That is the planner's trap of lesson 5.41. Real data from the new policy corrects the model there.

**How far has this come?** [DreamerV3](https://arxiv.org/abs/2301.04104) ran over 150 tasks with one set of settings. It trains with drawn pictures as a target. [Dreamer 4](https://arxiv.org/abs/2509.24527) (September 2025) learned to get diamonds in Minecraft from recordings only, by practising in its model. Read the size of this success too: it got them in 0.7% of its episodes.

## 3. Generated worlds

A video generator that takes actions is a world you can walk through. DeepMind's [Genie 4](https://deepmind.google/models/genie/) builds one from a text prompt. Its own page (read on 23 December 2026) says that it supports around a minute of continuous interaction, and that details and objects can drift.

Is that a gym for robots? Three questions decide:

- **Does the action matter?** Give the same start and two different actions. If both futures look alike, the model draws what usually happens, not what *your* action causes.
- **Does it remember?** Turn the camera away and back. Is the cup still there?
- **Is it right about contact?** Pushing, gripping and spilling are a small part of the pixels and all of the task.

One use needs less trust: **ranking** policies. The model may be wrong about each single try if it still says correctly that policy A is better than B. A DeepMind team ran eight robot policies in a [world built on the video model Veo](https://arxiv.org/abs/2512.10675) and compared with over 1,600 real tries. They report that it predicts the relative performance of the policies, and that it helps to find unsafe behaviour without breaking anything. [RoboWorld](https://arxiv.org/abs/2607.01060) (July 2026) reports a correlation of 0.989 with real tests. Both are results of the makers. Before you rely on such a world, repeat a few real tries with your robot, your objects and your camera.

## 4. A policy that reads and writes tokens

Now the second idea. A vision-language model (lesson [7.23](../../07-llm-applications/intermediate/23-inside-a-vlm.md)) reads a picture and a sentence, and writes tokens. It knows what a cup is. Can it write *movements*?

[RT-2](https://arxiv.org/abs/2307.15818) (2023) did this and named the result a **vision-language-action model**, or **VLA**. The input is camera pictures, an instruction such as "put the cup on the shelf", and often the joint positions. The output is what the hand should do next. The training is cloning: people steer the robot by hand, and the model copies them. So clones drift here too (lesson 5.41).

### Movements as tokens

An action is often 7 numbers: three for moving the hand, three for turning it, one for the gripper. [OpenVLA](https://arxiv.org/abs/2406.09246) cuts the usual range of each number into 256 bins, and each bin is a token.

*By hand.* A move between -50 and +50 mm in 256 bins gives bins of $100/256 = 0.39$ mm. If we answer with the middle of the bin, we are off by at most 0.2 mm.

The cost is time. One action needs 7 tokens, one after the other. If a token takes 10 ms (an example), that is 70 ms, or 14 actions a second. Ten actions in advance need 70 tokens and 0.7 seconds. [FAST](https://arxiv.org/abs/2501.09747) shortens the row by compressing the movement first, much as an image file does.

### Movements by flow matching

Could one layer return all 7 numbers at once, trained with squared error? That is fast, but it averages. Half the people pass the cup on the left, half on the right, and the mean goes straight through it.

We need a model that *picks one* of several good movements. You have one: a generator. Start with noise in the shape of a movement and walk it to a clean movement, on the condition of the picture and the instruction. [Diffusion Policy](https://arxiv.org/abs/2303.04137) does it with diffusion. [π0](https://arxiv.org/abs/2410.24164) uses the flow matching of lesson 5.39, on top of a vision-language model, and takes 10 steps to draw a whole piece of movement.

If people in your recordings always do the task the same way, there is nothing to average. [A study on OpenVLA](https://arxiv.org/abs/2502.19645) did well with a simple absolute error.

### Where the hand is attached

![Three ways to get movements from a vision-language model](../images/vla-three-designs.svg)

From top to bottom the part that moves the hand becomes more independent of the part that reads the words. OpenVLA is one 7B model. π0 adds an expert of 300 million weights to a 3-billion model. Both share the attention, each with its own weights. In GR00T N1 a separate transformer reads the language model's tokens through cross-attention.

*By hand.* GR00T N1 draws 16 actions in 63.9 ms on one L40 card. At 120 actions a second they last $16/120 = 133$ ms. So the robot can move while the next chunk is made.

![GR00T N1: a vision-language model feeds diffusion transformer blocks that turn noise and robot state into actions](../images/groot-n1-figure-3.png)

<sub>Picture: [Figure 3](https://arxiv.org/abs/2503.14734) by NVIDIA et al., [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).</sub>

The green boxes are made anew for each robot body, everything else is shared. $q_t$ is the state of the joints, $a_t$ to $a_{t+H-1}$ is the chunk, and K is the number of steps from noise to movement.

### Video models that act

In 2026 the two ideas of this lesson met. A **world action model**, or **WAM**, starts from a pretrained *video* model in place of a language model, and learns to predict the future picture and the action together. [DreamZero](https://arxiv.org/abs/2602.15922) reports more than twice the generalisation of VLAs to new tasks. In a [survey of submissions to the ICLR 2027 conference](https://research.nvidia.com/labs/srl/projects/vla-iclr-2027/), a researcher at NVIDIA counts, by matching keywords, 249 papers on video prediction and WAMs among 1,162 on such robot models.

Must the robot imagine the video *while* it acts? [Fast-WAM](https://arxiv.org/abs/2603.16666) tested this. Without the video at acting time, it stayed competitive. Without the video in *training*, it dropped much more. So here the main gain came from learning to predict, not from looking at the prediction. The question is open: [a later paper](https://arxiv.org/abs/2608.04404) argues that looking ahead matters when the scene is unfamiliar.

## 5. Action chunks: act now, look later

A policy that returns one action, looks again, and returns the next has two troubles. Each call takes time. And each decision is a new chance to go wrong. So most robot models return a **chunk**: the next 10, 50 or 100 actions at once ([Zhao and others](https://arxiv.org/abs/2304.13705)).

*By hand.* The model thinks for 4 ticks of the clock, and the robot stands still meanwhile. The cup is 20 steps away, and we have 60 ticks.

| Chunk | One round | Share of time moving | Steps in 60 ticks |
|---|---|---|---|
| 1 | 5 ticks | 20% | 12, never gets there |
| 5 | 9 ticks | 56% | 32 |
| 40 | 44 ticks | 91% | enough in the first round |

So take 40? During a chunk **the robot is blind.** Say somebody bumps the cup with a chance of 10% at each tick. The chance that nothing happens during 5 ticks is $0.9^5 = 59\%$. During 40 it is $0.9^{40} = 1.5\%$.

Short chunks waste time, long chunks miss the world. The best length depends on the thinking time and on how fast the scene changes, so tune it as a setting. Two tricks help:

- **Play only the first part.** Predict 50, play 10, look again.
- **Think while moving.** Compute the next chunk while the current one still plays, and make the two fit together. This is [real-time chunking](https://arxiv.org/abs/2506.07339).

> Run it yourself: `python code/world_model_lab.py chunks`

A hand on a line walks to a cup. The script plays 2,000 games for each length, with and without thinking time, and with and without bumps. Before you run it, write down which of the four cases should have its best length in the middle. If the longest chunk loses even when nobody bumps the cup, the reason is the noise in the hand: small errors add up while nobody looks.

## 6. Did it work?

A video of a robot folding a shirt proves that it folded a shirt once.

### Ten tries say little

Policy A succeeds in 8 of 10 tries, policy B in 6 of 10. The 95% ranges (Wilson's formula, in the script) are 49% to 94% and 31% to 83%. Most of each range lies inside the other.

**Use pairs.** Mark 20 start positions on the table with tape. Run both policies from each. Look only at the positions where exactly one of them succeeds. Say A wins 7 of these and B wins 2. If both were equal, each would be a coin flip. The chance of 7 to 2 or worse, in either direction, is

$$
\frac{2 \times (1 + 9 + 36)}{2^9} = \frac{92}{512} = 18\%
$$

Not enough. With 14 against 4, it is 3%.

**No failure is not safety.** Twenty tries without an accident fit a true accident rate of up to 14%, since $0.86^{20} \approx 5\%$. To claim less than 1% in the same way, you need about 300 tries without one.

**Long tasks multiply.** Ten steps, each with 95% success, give $0.95^{10} = 60\%$. Report how far each try got, not only whether it ended well.

### What the number should say

[*Robot Learning as an Empirical Science*](https://arxiv.org/abs/2409.09491) argues for more careful reports. A working list:

- **Write down what counts as success** before the first try. Is a cup that stands crooked on the shelf a success?
- **Mix the order.** Run A, B, B, A, not all A in the morning and all B in the afternoon. The light, the battery and the gripper change.
- **Do not let the judge know** which policy ran, or let them score from video.
- **Report four levels apart:** positions from training, new positions, new objects, a new room.
- **Count every human touch.** A policy with help is a different policy.

### Tests in a simulator

A simulator gives thousands of cheap tries, and then new problems. [An audit from June 2026](https://arxiv.org/abs/2606.04233) looked at five popular robot benchmarks. On one of them, LIBERO, a small network that **cannot read** came within one point of the best published result on three of four test sets. In place of the instruction it got only the number of the task, from a fixed list. So a high score there does not show that a robot understands instructions. Most reported gains on it could not be shown to be more than luck.

A simpler check works for any test: give the policy an empty or a wrong instruction. If the score stays, the words did nothing. If it falls, the policy may still only know the sentences by heart, so also say the same thing in new words.

## 7. The tool at work

[LeRobot](https://huggingface.co/docs/lerobot/index) (version 0.7.1 on 23 December 2026) is a library for recording, training and running robot policies, from small ones to VLAs and WAMs. Two commands show the usual path, taken from its pages:

```bash
lerobot-train --policy.type=act --dataset.repo_id=${HF_USER}/my_recordings \
  --output_dir=outputs/train/act_test --policy.device=cuda --policy.repo_id=${HF_USER}/my_policy
lerobot-train --policy.path=lerobot/smolvla_base --dataset.repo_id=${HF_USER}/my_recordings \
  --batch_size=64 --steps=20000 --output_dir=outputs/train/my_smolvla --policy.repo_id=${HF_USER}/my_smolvla \
  --rename_map='{"observation.images.top": "observation.images.camera1", "observation.images.wrist": "observation.images.camera2"}'
```

The first trains a small chunk policy from nothing. The second tunes a small VLA. It expects cameras named `camera1` to `camera3`, so `--rename_map` translates your names (here `top` and `wrist`). Without it, training stops with an error. Do both on the same recordings: **the small policy is the baseline** that the large one must beat. The [SmolVLA page](https://huggingface.co/docs/lerobot/smolvla) suggests starting with about 50 recordings, with several for each position of the object. In its settings, `chunk_size` is how many actions are predicted, and `n_action_steps` how many are played before the next look. In December 2026 both are 50 for SmolVLA. If the arm reacts too late, lower the second.

We have not run these commands. They need recordings, and to be useful, a robot. A real arm can hurt people: keep a stop button in reach, limit speed and force, and keep hands out while a policy runs.

## 8. The lab: pixels or features?

The world is the 5 by 5 grid of lesson 5.12 as a picture: 75 numbers. In the second half of the lab there is a television next to it: 100 pixels of pure flicker. The state has only 16 numbers. Three world models learn from 2,000 games of random moves:

- `pixels` draws the current and the next pictures
- `features` predicts the next state, with nothing against collapse
- `guarded` predicts the state of a slow copy, with a penalty if the numbers stop varying or repeat each other

**The test.** Each model sees *one* picture of a new game and then only the actions. After 1, 2, 5 and 10 imagined steps, one linear layer reads the agent's cell from the imagined state. This layer was trained on states of real pictures from the training games. All three models have the same size, the same games and the same number of steps.

> Run it yourself: `python code/world_model_lab.py predict --quick` for one seed, then `python code/world_model_lab.py predict`

| You see | It means |
|---|---|
| `features` has a spread of 0 and reads at chance level (about 1 in 21) after the first imagined step | it collapsed. Its loss was excellent. The column `now` can still look good, because the reading layer magnifies the tiny differences that are left |
| `pixels` is good without the television and poor with it | the flicker took the room in the state |
| `pixels` is good in both | the state had room for both. Make it smaller |
| `guarded` is good now and poor after 10 steps | the encoder sees well, but the imagined steps drift |
| `guarded` is poor with the television too | the penalty asks for numbers that vary, and flicker varies. Look at whether more steps repair it |

The random moves visit every cell, so nothing here tests a place the model has never seen.

## 9. Where it breaks

**The model has not seen failure.** People steer the robot well, so the recordings contain few dropped cups. A world model trained on them may imagine that the grip always holds. Record failures too.

**Frames and units.** One recording gives the hand position relative to the base, another relative to the camera. The loss falls, and the arm goes the wrong way. [A 2026 study on a real arm](https://arxiv.org/abs/2606.30456) found good numbers on recordings next to unstable behaviour on the robot, and names such conventions, timing and picture processing as strong causes. Replay a recorded movement on the robot before you train anything.

**Too much model.** A part that always lies in the same place needs a fixed program. If a camera and a detector (lesson [5.23](../intermediate/23-one-stage-detector.md)) can find the cup, a classical planner can often fetch it, and you can explain each failure.

## Exercises

**1. By hand.** The cup covers 200 pixels in place of 20, and the leaves 1,000 in place of 5,000. What share of the loss does a misplaced cup have? (Answer: $400/(400 + 250) = 62\%$. A camera closer to the hand does exactly this.)

**2. By hand.** A chunk has 20 actions, and thinking takes 5 ticks. What share of the time does the robot move? How likely is it that a chunk plays without a bump, at 2% for each tick? (Answer: $20/25 = 80\%$, and $0.98^{20} = 67\%$.)

**3. By hand.** Two policies run from 30 positions. On 6 exactly one of them succeeds, and it is always A. Is A better? (Answer: $2 \times 1/2^6 = 3\%$. By this test, yes, although only 6 positions count.)

**4. Choose.** Leaves flicker, a clock ticks, and a cup stands on the table. Which of the three can a pixel model, a feature model and a value model leave out? (Answer: the pixel model none. The feature model the leaves. The value model the leaves and the clock.)

**5. In code.** In `guarded_loss`, remove the guard and keep the slow copy. Then remove the slow copy and keep the guard. Which one prevents collapse in this lab? Look at the spread first, then at the score.

## Check yourself

<details>
<summary>Why may a model that predicts features beat one that predicts pixels, although it knows less about the picture?</summary>

Its small state is not filled with things that cannot be predicted. What is left is closer to what the task needs.
</details>

<details>
<summary>Dreamer imagines only a few steps. How can it care about a reward far away?</summary>

The critic gives the last imagined state a value, and that value contains later rewards.
</details>

<details>
<summary>A policy scores 97% in a simulator. Name two checks before you believe it.</summary>

Give it a wrong instruction and see if the score falls. Move the objects to positions that the training data does not contain. Then count real tries, in pairs with a simple baseline.
</details>

## Summary

- A world model can be checked on pixels, on features or on rewards. Pixels waste room, features can collapse, rewards tie you to one task.
- Dreamer trains its actor in short imagined walks, with a critic for the rest. Real data must correct the model.
- Generated worlds are useful for ranking policies, if you check them against real tries.
- Robot policies are clones with large pretrained networks. They write tokens or draw movements by flow matching.
- A chunk saves thinking time and makes the robot blind. Tune its length.
- Count tries in pairs, report ranges, and test whether the instruction matters.

**Next: [5.43 How Much Evidence Is Enough?](43-how-much-evidence.md)** A robot test of twenty tries was hard enough to read. Now somebody wants to switch the system on for everybody, and asks you one question: how do you know?

## Further reading

- Ha and Schmidhuber, [*World Models*](https://arxiv.org/abs/1803.10122) (2018). An agent that trains inside its own dream, and what happens when it cheats there.
- Terver and others, [*What Drives Success in Physical Planning with Joint-Embedding Predictive World Models?*](https://arxiv.org/abs/2512.24497) (2025). Which design choices matter when you plan with features.
- Physical Intelligence, [*π0.7: a Steerable Generalist Robotic Foundation Model*](https://arxiv.org/abs/2604.15483) (2026). A recent large robot policy. Read it with section 6 in hand.
