<p align="center">
  <img width="100%" src="images/banner.svg" alt="Deep Learning, Vision and RL cover">
</p>

<h1 align="center">5. Deep Learning, Vision and RL</h1>

<p align="center">Three levels, from a single neuron to systems that see, act, and are ready to be used.</p>

<p align="center">
  <a href="#levels">Choose a level</a> · <a href="#paths">Choose a path</a> · <a href="#lessons">Lessons</a> · <a href="../README.md">All courses</a> · <a href="../docs/faq.md">FAQ</a>
</p>

| | |
| --- | --- |
| Start here | [Choose a level](#levels), then [a path](#paths) |
| Size | 46 lessons in 3 levels, 6 of them projects |
| Level | Beginner, Intermediate, Advanced |
| Before you start | Beginner needs Python, some maths, and four lessons of course 4. The page of each level says exactly which lessons |
| Tools used | NumPy, PyTorch, torchvision, Gymnasium, Matplotlib, Pillow |
| Code | [code/](code/) |

A deep learning engineer trains networks, and finds out why a network does not learn. A computer vision engineer turns pictures into decisions: what is in the photo, where, and how sure are we? A reinforcement learning or robot learning engineer builds agents that act, and the worlds in which they practise. The three jobs share one base, and this course teaches it first.

The work grows in the same way in all three. First you train a model that somebody else has planned. Then you own a model, from the raw data to the day when it is used, and you repair it. Later you decide what should be built at all, what counts as proof that it works, and what happens when it is wrong.

<a id="levels"></a>
## Choose a level

| | [Beginner](beginner/README.md) | [Intermediate](intermediate/README.md) | [Advanced](advanced/README.md) |
| --- | --- | --- | --- |
| Start here if you can | write Python, find a slope by hand, and explain logistic regression | write a training loop, explain a CNN, and tell overfitting from a bug | train and debug networks, and measure a gain with a fair test |
| You learn to | build and train networks, use a pretrained one, teach an agent in a small world | make training reliable, build detectors and agents, bring them into use | choose, defend and release systems, and work with new methods |
| Lessons | 5.1 to 5.14 | 5.15 to 5.33 | 5.34 to 5.44 |
| Time | about 29 hours and two projects of 1 to 2 days | about 42 hours and three projects, 4 to 5 days together | about 30 hours and a project of 4 to 6 days |
| At the end | a classifier for your own pictures, and a cart that learns | a trainer you can trust, a photo inspector, and an agent that sees | a system with a budget, a release decision and an incident |

**Not sure?** The page of each level has a short check. Each question names the lesson that closes the gap. You may start at any level, and stop at the end of any level.

<a id="paths"></a>
## Choose a path

You do not have to learn everything. Lessons 5.1 to 5.9 are for everybody. After that, take one path, or both.

| Path | Beginner | Intermediate | Advanced |
| --- | --- | --- | --- |
| **Everything** | 5.1 to 5.14 | 5.15 to 5.33 | 5.34 to 5.44 |
| **Vision only** | 5.1 to 5.11 | 5.15 to 5.28 | 5.34 to 5.39, then 5.43 and 5.44 |
| **Reinforcement learning only** | 5.1 to 5.9, then 5.12 to 5.14 | 5.15, 5.16, 5.18, then 5.29 to 5.33 | 5.34, then 5.41 to 5.44 |
| **On the way to language models** | 5.1 to 5.7 | 5.15 to 5.21, now or when a training run goes wrong | go on with [course 6](../06-llms-from-scratch/README.md) |

- **Why do agents need lessons 5.8 and 5.9?** Many robots and games are seen through a camera. Project 5 needs a small network that reads a picture.
- Each path has its own project in Beginner and in Intermediate. The Final Project has two doors, one for each path.
- At the places where the paths part, the last line of the lesson tells you where to go on.
- Lesson 5.40, networks on graphs, belongs to no path. Read it if your data is a network of people, roads or molecules.
- Reinforcement learning for language models is in lesson [7.35](../07-llm-applications/advanced/35-grpo.md).

**Is this enough for a job?** Beginner alone is not. We read public job adverts on 24 December 2026, most of them from US companies that build cars, robots or AI models. 76 had vision, perception, robots, planning or reinforcement learning in the title and no word such as Senior. 37 of these gave a number of years, and the middle value was 3. The junior titles were nearly all internships. Many adverts also ask for C++ or a master's degree. This course has no C++ and no real robot. Each page says what its level makes you ready for, and what it does not.

## How to take the course

1. Choose a level with its check, and a path from the table above.
2. Read the lessons of your path in order. In Beginner, skip what is marked optional.
3. Do the sums on paper before you read the answer.
4. Run the scripts yourself. A lesson gives the command and says how to read the result. Long runs have a short version, often `--quick`.
5. Build the project of your path before you go on. Put it in a repository of your own.

No lesson needs a paid service. A GPU makes some labs faster, and no project needs one.

<a id="setup"></a>
### Set up once

Course 1 starts scripts with `uv run`. Here we write `python`, so make one environment for the whole course. In a terminal, go to the folder `05-deep-learning-vision-rl/` and type:

```bash
uv venv
source .venv/bin/activate        # on Windows: .venv\Scripts\activate
python code/job_lab.py
```

Type the `activate` line again in each new terminal. All commands in the lessons run from this folder. Lesson 5.1 needs nothing else. Before lesson 5.2, add the packages of the course:

```bash
uv pip install numpy torch torchvision gymnasium pillow matplotlib scikit-learn pytest
```

On Linux, the usual PyTorch package brings the parts for NVIDIA cards along and is large. The [PyTorch page](https://pytorch.org/get-started/locally/) shows the command for a computer without one. A few lessons need one more package for one extra command, and say so. Data goes to `data/`, results to `runs/`. What an environment is: lesson [1.18](../01-python-software-engineering/beginner/18-packages-and-environments.md).

<a id="lessons"></a>
## Lessons

### [Beginner](beginner/README.md)

- 5.1 [The Job: Networks That See and Act](beginner/01-the-job.md)
- 5.2 [One Neuron and What It Cannot Do](beginner/02-one-neuron.md)
- 5.3 [A Gradient Engine from Scratch](beginner/03-gradient-engine.md)
- 5.4 [A Classifier for Many Classes](beginner/04-many-classes.md)
- 5.5 [Tensors, Shapes and Shape Errors](beginner/05-tensors-and-shapes.md)
- 5.6 [Modules, Data and the Training Loop](beginner/06-training-loop.md)
- 5.7 [Overfitting and What to Do](beginner/07-overfitting.md)
- 5.8 [Convolution by Hand](beginner/08-convolution.md)
- 5.9 [A Small CNN](beginner/09-small-cnn.md)
- 5.10 [Transfer Learning and Augmentation](beginner/10-transfer-learning.md)
- 5.11 **[Project 1: A Classifier for Your Own Pictures](beginner/11-project-own-pictures.md)**
- 5.12 [Values and the Bellman Equation](beginner/12-values-and-bellman.md)
- 5.13 [Q-learning and DQN](beginner/13-q-learning.md)
- 5.14 **[Project 2: A Cart in a Small World](beginner/14-project-cart.md)**

### [Intermediate](intermediate/README.md)

- 5.15 [Optimisers: from SGD to AdamW](intermediate/15-optimisers.md)
- 5.16 [Keeping Signals Alive](intermediate/16-signals-and-initialisation.md)
- 5.17 [Normalisation Layers](intermediate/17-normalisation.md)
- 5.18 [When Training Goes Wrong](intermediate/18-broken-training.md)
- 5.19 [Residual Connections](intermediate/19-residual-networks.md)
- 5.20 [Faster Training: 16-bit and Compile](intermediate/20-faster-training.md)
- 5.21 **[Project 3: A Trainer You Can Trust](intermediate/21-project-trainer.md)**
- 5.22 [Scoring a Detector: IoU, NMS and mAP](intermediate/22-iou-nms-map.md)
- 5.23 [Build a One-Stage Detector](intermediate/23-one-stage-detector.md)
- 5-NEW-1 [Detectors Today: One Stage, Two Stages, or a Set](intermediate/NEW-1-detector-families.md)
- 5.24 [Segmentation with a U-Net](intermediate/24-segmentation.md)
- 5.25 [Vision Transformers](intermediate/25-vision-transformers.md)
- 5.26 [Video: Pictures in Time](intermediate/26-video.md)
- 5.27 [A Vision Model in Use](intermediate/27-vision-in-use.md)
- 5.28 **[Project 4: A Pet Photo Inspector](intermediate/28-project-pet-inspector.md)**
- 5.29 [Policy Gradients Derived](intermediate/29-policy-gradients.md)
- 5.30 [Actor-Critic and PPO](intermediate/30-ppo.md)
- 5.31 [Continuous Actions: from DDPG to SAC](intermediate/31-continuous-actions.md)
- 5.32 [A World to Learn In: Environments, Rewards and the Gap to Reality](intermediate/32-environments-and-rewards.md)
- 5.33 **[Project 5: An Agent That Sees](intermediate/33-project-agent-that-sees.md)**

### [Advanced](advanced/README.md)

- 5.34 [From a Vague Request to a System That Sees or Acts](advanced/34-from-request-to-system.md)
- 5.35 [Learning Without Labels](advanced/35-learning-without-labels.md)
- 5.36 [From Flat Pictures to 3D](advanced/36-three-dimensions.md)
- 5.37 [Diffusion from Scratch](advanced/37-diffusion.md)
- 5.38 [Latent Diffusion and Guidance](advanced/38-latent-diffusion.md)
- 5-NEW-2 [Inside an Image Generator: Diffusion Transformers](advanced/NEW-2-diffusion-transformers.md)
- 5.39 [Image and Video Generation Today](advanced/39-image-and-video-generation.md)
- 5.40 [Networks on Graphs](advanced/40-networks-on-graphs.md)
- 5.41 [Learning from Recordings, and Planning Ahead](advanced/41-recorded-data-and-planning.md)
- 5.42 [World Models and Robot Policies](advanced/42-world-models-and-robots.md)
- 5.43 [How Much Evidence Is Enough?](advanced/43-how-much-evidence.md)
- 5.44 **[Final Project: The Returns Desk](advanced/44-final-project.md)**
