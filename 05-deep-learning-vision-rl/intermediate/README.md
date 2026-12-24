<p align="center">
  <img width="100%" src="../images/banner.svg" alt="Deep Learning, Vision and RL cover">
</p>

<h1 align="center">5. Deep Learning, Vision and RL: Intermediate</h1>

<p align="center">Networks that you can trust, vision that works outside the test set, and agents that learn by acting.</p>

<p align="center">
  <a href="#lessons">Lessons</a> · <a href="#check">Check yourself</a> · <a href="../README.md">The whole course</a> · <a href="../../README.md">All courses</a>
</p>

| | |
| --- | --- |
| Start here | 5.15 [Optimisers: from SGD to AdamW](15-optimisers.md) |
| Size | 20 lessons, 3 of them projects. About 42 hours for the lessons, and 4 to 5 days for the projects |
| One path only | Vision: 32 hours and 3 days of projects. Reinforcement learning: 17 hours and a project of 1 to 2 days |
| Before you start | The [Beginner](../beginner/README.md) level, or some practice with your own training loops in PyTorch |
| Tools used | PyTorch, torchvision, Gymnasium, pytest |
| Install | [Set up once](../README.md#setup) |
| Next level | [Advanced](../advanced/README.md) |

## Who this is for

You have trained a network or two. Now you want to know why a run fails, to build models that find things in pictures, or to train agents, and to be sure of your results.

**Start here if you can** write a training loop from memory, say what each line does, work out the output size of a convolution, and tell overfitting from a bug.

Take the check below. If you miss one or two questions, do the lessons that are named and come back. If you miss five or more, start with [Beginner](../beginner/README.md).

**You need a little more before these lessons:**

| Before lesson | Do this first |
| --- | --- |
| 5.16 | [2.11 Expectation, Variance and Covariance](../../02-maths-for-ml/beginner/11-expectation-and-variance.md) |
| 5.21, 5.27 and 5.33 | [7.5 Build the Test First](../../07-llm-applications/beginner/05-build-the-test-first.md), for a fair comparison of two models |
| 5.22 | [4.11 Scores, Thresholds and Rare Classes](../../04-machine-learning/beginner/11-scores-thresholds-rare-classes.md) |
| 5.29 | [2.15 Is It Luck? Permutation Tests](../../02-maths-for-ml/beginner/15-permutation-tests.md) |

<a id="lessons"></a>
## Lessons

| Lesson | What you get | Time | Vision only | RL only |
| --- | --- | --- | --- | --- |
| 5.15 [Optimisers: from SGD to AdamW](15-optimisers.md) | what is inside the optimiser, and how to compare two of them fairly | 3 h | yes | yes |
| 5.16 [Keeping Signals Alive](16-signals-and-initialisation.md) | why a signal dies in a deep network, and how to start it well | 2 h, plus training | yes | yes |
| 5.17 [Normalisation Layers](17-normalisation.md) | layers that keep sizes right, and the bug they bring | 2 h, plus training | yes | helps |
| 5.18 [When Training Goes Wrong](18-broken-training.md) | a fixed order of checks for a sick training run | 2 h, plus training | yes | yes |
| 5.19 [Residual Connections](19-residual-networks.md) | why one addition lets a network be deep | 2 h, plus training | yes | helps |
| 5.20 [Faster Training: 16-bit and Compile](20-faster-training.md) | a faster run with the same answers | 2 h | yes | helps |
| 5.21 **[Project 3: A Trainer You Can Trust](21-project-trainer.md)** | one command that trains, resumes, tests and reports | about a day | yes | helps |
| 5.22 [Scoring a Detector: IoU, NMS and mAP](22-iou-nms-map.md) | how to score boxes, by hand | 2 h | yes | no |
| 5.23 [Build a One-Stage Detector](23-one-stage-detector.md) | a network that draws the boxes | 3 h, plus training | yes | no |
| 5-NEW-1 [Detectors Today: One Stage, Two Stages, or a Set](NEW-1-detector-families.md) | who owns an object: one stage, two stages, or a set without NMS | 2.5 h | yes | no |
| 5.24 [Segmentation with a U-Net](24-segmentation.md) | a label for every pixel | 3 h, plus training | yes | no |
| 5.25 [Vision Transformers](25-vision-transformers.md) | attention for pictures, and when it beats a CNN | 3 h, plus training | yes | no |
| 5.26 [Video: Pictures in Time](26-video.md) | motion, tracking, and what an average of frames cannot see | 3 h | yes | no |
| 5.27 [A Vision Model in Use](27-vision-in-use.md) | why a good model fails above a real table, and what to do | 2.5 h, plus one run | yes | no |
| 5.28 **[Project 4: A Pet Photo Inspector](28-project-pet-inspector.md)** | a tool that names a pet, draws it, and says "not sure" | about 2 days | yes | no |
| 5.29 [Policy Gradients Derived](29-policy-gradients.md) | learning the policy itself | 2 h, plus training | no | yes |
| 5.30 [Actor-Critic and PPO](30-ppo.md) | the method that many agents are trained with | 2 to 3 h, plus training | no | yes |
| 5.31 [Continuous Actions: from DDPG to SAC](31-continuous-actions.md) | agents that turn a knob and do not press a button | 2.5 h, plus training | no | yes |
| 5.32 [A World to Learn In: Environments, Rewards and the Gap to Reality](32-environments-and-rewards.md) | worlds, rewards, and a simulator that is wrong | 2.5 h | no | yes |
| 5.33 **[Project 5: An Agent That Sees](33-project-agent-that-sees.md)** | from pixels to moves, and why an agent fails | 1 to 2 days | no | yes |

**One path only.** For **vision**, read 5.15 to 5.28. You have then finished this level. For **reinforcement learning**, read 5.15, 5.16 and 5.18, then 5.29 to 5.33. Lessons 5.17 and 5.19 to 5.21 help, and nothing in your path needs them.

Many labs train small networks on a CPU, and a lesson says when a run takes long. Project 4 is made for a GPU. Without one, use its short version, or fewer photos and one seed.

<a id="shared"></a>
## What the lessons share

The labs import each other. If you start here, these are the pieces that you meet again and again.

| File | What it holds | Explained in |
| --- | --- | --- |
| [`training_lab.py`](../code/training_lab.py) | `fashion_loaders` (small grey pictures of clothes in ten classes), `fit` (the training loop, keeps the best epoch), checkpoints | [5.6](../beginner/06-training-loop.md) |
| [`cnn_lab.py`](../code/cnn_lab.py) | `SmallCNN`: two convolutions with pooling, a mean over the map, one last layer. 19,466 weights | [5.9](../beginner/09-small-cnn.md) |
| [`transfer_lab.py`](../code/transfer_lab.py) | `BreedNet`: a pretrained ResNet-18 with a new last layer, for photos of 37 breeds of cats and dogs | [5.10](../beginner/10-transfer-learning.md) |
| [`grid_lab.py`](../code/grid_lab.py) | `GridWorld`: a floor of 5 by 5 cells with walls and a goal, and `value_iteration`, which finds the best way | [5.12](../beginner/12-values-and-bellman.md) |

Lessons 5.27 and 5.32 tell of the **returns desk**, an invented clothes shop. A camera above a table names each item that comes back. A small cart brings it to the right shelf. On a normal day 200 items come. A person needs 15 seconds to name one. An item on the wrong shelf costs 5 minutes.

**Words we use without explaining them again**

| Word | Meaning | Lesson |
| --- | --- | --- |
| logits | the raw scores of a network, before they become chances | [5.4](../beginner/04-many-classes.md) |
| epoch | one pass over the training data | [5.6](../beginner/06-training-loop.md) |
| seed | the number that fixes all random choices of a run | [5.6](../beginner/06-training-loop.md) |
| backbone and head | the reused part of a network, and its new last layer | [5.10](../beginner/10-transfer-learning.md) |
| policy | the rule that picks an action in each state | [5.12](../beginner/12-values-and-bellman.md) |
| return and value | the sum of later rewards, and its average from a state | [5.12](../beginner/12-values-and-bellman.md) |
| terminated, truncated | the task has ended, or only the time was up | [5.13](../beginner/13-q-learning.md) |

<a id="check"></a>
## Check yourself before you start

Questions 1 to 6 are for everybody. Question 7 is for the vision path, and 8 to 10 are for the reinforcement learning path.

<details>
<summary>1. A new network has ten classes. Which loss do you expect before training?</summary>

Near ln 10 = 2.3, the loss of a network that gives each class the same chance. Gap: lesson [5.4](../beginner/04-many-classes.md).
</details>

<details>
<summary>2. Predictions have the shape (128, 1) and targets (128,). You take the mean of the squared differences. What goes wrong?</summary>

Each prediction is compared with each target, and no error appears. Gap: lesson [5.5](../beginner/05-tensors-and-shapes.md).
</details>

<details>
<summary>3. You forget <code>optimizer.zero_grad()</code>. What does each step use?</summary>

The sum of all gradients since the start. Gap: lesson [5.6](../beginner/06-training-loop.md).
</details>

<details>
<summary>4. The training loss falls and the validation loss rises. Name two things to try.</summary>

For example more data or augmentation, keeping the best epoch, weight decay, a pretrained network. Gap: lesson [5.7](../beginner/07-overfitting.md).
</details>

<details>
<summary>5. A map of 32 by 32 goes through a 3 by 3 convolution with padding 1 and stride 2. What size comes out?</summary>

16 by 16. Gap: lesson [5.8](../beginner/08-convolution.md).
</details>

<details>
<summary>6. How many input pixels, side to side, can one value see after two 3 by 3 convolutions with stride 1?</summary>

5. Each layer adds 2. Gap: lesson [5.9](../beginner/09-small-cnn.md).
</details>

<details>
<summary>7. (Vision.) All weights of the backbone are frozen, and its features still change during training. Why?</summary>

BatchNorm updates its running averages in training mode. They are not weights. Gap: lesson [5.10](../beginner/10-transfer-learning.md).
</details>

<details>
<summary>8. (Agents.) A reward of 1 comes with the third move. The discount is 0.9. What is it worth now?</summary>

0.9 x 0.9 = 0.81. The first reward is not discounted. Gap: lesson [5.12](../beginner/12-values-and-bellman.md).
</details>

<details>
<summary>9. (Agents.) Q is 2, the reward is 1, the best next value is 3, the discount 0.9 and the learning rate 0.5. What is the new Q?</summary>

The target is 1 + 0.9 x 3 = 3.7. Half of the way from 2 is 2.85. Gap: lesson [5.13](../beginner/13-q-learning.md).
</details>

<details>
<summary>10. (Agents.) An episode stops because the time is up. Do you still count the value of the next state?</summary>

Yes. The task would have gone on. Only a real ending removes the future. Gap: lesson [5.13](../beginner/13-q-learning.md).
</details>

## What you can do at the end

- explain what the optimiser, the first weights and the normalisation do, and find the cause when a run fails
- build a training program whose result another person can check
- *vision:* build and score detectors, segmentation models and vision transformers, and follow objects through a video
- *vision:* find out why a model with a good test score fails behind a real camera, and collect the data that repairs it
- *agents:* derive the policy gradient, train agents with PPO and SAC, and compare them with several seeds
- *agents:* build and test an environment, write a reward that cannot be cheated in the obvious way, and work with a simulator that is wrong
- say with evidence whether an agent sees badly or acts badly

You will have up to three projects to show: a trainer, a photo inspector, and an agent that sees.

## What this level does not make you ready for

- **C++ and the hardware.** Many vision and robot jobs ask for C++, and for code that runs on a car, a camera or a robot. This course stays in Python. Lesson [7.38](../../07-llm-applications/advanced/38-export-and-small-devices.md) shows how a model gets onto a small device.
- **Other sensors.** Lidar and radar are not here. Lesson [5.36](../advanced/36-three-dimensions.md) starts with the geometry of a camera.
- **A real robot.** You practise on small worlds and in simple simulators.
- **Deciding what to build**, and how much proof a release needs. That is [Advanced](../advanced/README.md).

With this level and your projects you can apply for work in which somebody more experienced sets the direction. Adverts without a word such as Senior in the title still asked for 3 years in the middle (37 adverts that gave a number, read on 24 December 2026). Work on real data counts there, also when it was not called vision.
