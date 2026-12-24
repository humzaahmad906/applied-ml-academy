<p align="center">
  <img width="100%" src="images/banner.svg" alt="LLMs from Scratch cover">
</p>

<h1 align="center">6. LLMs from Scratch</h1>

<p align="center">Three levels, from a table of counts to a training run that you plan, defend and keep alive.</p>

<p align="center">
  <a href="#levels">Choose a level</a> · <a href="#lessons">Lessons</a> · <a href="../README.md">All courses</a> · <a href="../docs/faq.md">FAQ</a>
</p>

| | |
| --- | --- |
| Start here | [Choose a level](#levels) |
| Size | 44 lessons in 3 levels, 4 of them projects |
| Level | Beginner, Intermediate, Advanced |
| Before you start | Python, [course 2](../02-maths-for-ml/README.md) and lessons 5.2 to 5.7 and 5.15 to 5.18 of [course 5](../05-deep-learning-vision-rl/README.md). The page of each level says what it needs |
| Tools used | PyTorch, NumPy, regex. Transformers for a few checks |
| Code | [code/](code/) |

A research engineer on language models turns a question about a model into runs and numbers that other people can trust, and writes the code that trains, scores and serves the model. The work comes in three families, by what is handed over: **pre-training** hands over a base model and its cost, **post-training** a model that follows requests and the tests that show it, **inference** a server that writes the same text faster and cheaper. The job grows in three steps. First you build parts that someone else has specified. Then you choose how to test a change, find where the time goes, and serve a model at scale. At senior level you decide which run is worth the compute, and what to do when a long run breaks. This course follows that path, on a model small enough for a laptop.

<a id="levels"></a>
## Choose a level

| | [Beginner](beginner/README.md) | [Intermediate](intermediate/README.md) | [Advanced](advanced/README.md) |
| --- | --- | --- | --- |
| Start here if you can | train a small network in PyTorch, and use gradients, softmax and probability | build and train a small transformer, and say why its loss starts where it does | test a change against luck, profile a step, and serve a model you trained |
| You learn to | build every part of a language model and train it on a budget fixed in advance | test changes fairly, make training and serving fast, score models, reason about training at scale | plan a run from a vague goal, weigh architectures, keep a long run alive, run RL as a system |
| Lessons | 6.1 to 6.13 | 6.14 to 6.31 | 6.32 to 6.41 |
| Time | about 26 hours plus training, and a project of 1 to 2 days | about 38 hours plus training, and two projects of 2 to 3 days each | about 28 hours plus training, and a project of 4 to 5 days |
| At the end | a story model that beats a fair baseline on every seed | five changes tested one at a time, and a small inference engine | a model trained to a budget, a plan you defended, a run that went wrong and how you found out why |

**Not sure?** The page of each level begins with a short check. Each question names the lesson that closes the gap. You may start at any level, and stop at the end of any level.

**Is this enough for a job?** Not on its own, and not at the start. We read 104 adverts for this job on 24 December 2026. Almost none were junior: people usually come in through a fellowship, a residency or a research internship, or from a neighbouring job such as machine learning engineer or software engineer on inference. 32 of the 104 adverts gave a number of years, and the middle value was 5. Most of those 32 were senior or staff roles; only 12 of the 70 adverts without a level word gave a number at all. Each level page says what it makes you ready for, and what it does not.

## How to take the course

1. Take the check on the page of a level, and start where you miss only a few questions.
2. Read the lessons of a level in order. In Beginner, skip what is marked optional.
3. Do the sums on paper before you read the answer.
4. Run the scripts yourself. A lesson gives the command and says how to read the result. Everything runs on a laptop; no GPU and no paid account are needed.
5. Fix the pass mark of an experiment before you run it.
6. Build the project at the end of the level before you go on. Put it in a repository of your own.

<a id="setup"></a>
### Set up once

Make one environment for the whole course. In a terminal, go to the folder `06-llms-from-scratch/` and type:

```bash
uv venv
source .venv/bin/activate        # on Windows: .venv\Scripts\activate
uv pip install numpy torch regex huggingface_hub
python code/job_lab.py check
```

Type the `activate` line again in each new terminal. All commands in the lessons run from this folder. Before lesson 6.2, download the stories that every model of the course learns from, about 1.9 GB, once:

```bash
hf download roneneldan/TinyStories TinyStories-train.txt TinyStories-valid.txt --repo-type dataset --local-dir data
```

The folder `data/` is ignored by git. A few checks compare our code with a standard implementation; for them, add `uv pip install transformers`. Lessons that need more say so. What an environment is: lesson [1.18](../01-python-software-engineering/beginner/18-packages-and-environments.md).

**No GPU?** Every lesson and project runs on a CPU. Project 1 shows how to choose a smaller budget if training would take too long, and the later projects follow that choice.

<a id="lessons"></a>
## Lessons

### [Beginner](beginner/README.md)

- 6.1 [The Job: From a Question to a Trained Model](beginner/01-the-job.md)
- 6.2 [Counting: the Bigram Model](beginner/02-bigram-model.md)
- 6.3 [A Byte-Level BPE Tokenizer](beginner/03-bpe-tokenizer.md)
- 6.4 [From Counts to a Trained Model](beginner/04-neural-next-token.md)
- 6.5 [Word Vectors](beginner/05-word-vectors.md)
- 6.6 [Attention by Hand](beginner/06-attention-by-hand.md)
- 6.7 [Many Heads and Positions: RoPE and Long Context](beginner/07-heads-and-rope.md)
- 6.8 [The Transformer Block](beginner/08-transformer-block.md)
- 6.9 [Counting the Cost: FLOPs and Memory](beginner/09-flops-and-memory.md)
- 6.10 [Training the Model](beginner/10-training-loop.md)
- 6.11 [Choosing the Next Token](beginner/11-decoding.md)
- 6.12 [The KV Cache](beginner/12-kv-cache.md)
- 6.13 **[Project 1: A Story Model from Scratch](beginner/13-project-story-model.md)**

### [Intermediate](intermediate/README.md)

- 6.14 [An Experiment That Answers a Question](intermediate/14-an-experiment-that-answers.md)
- 6.15 [Fast Attention](intermediate/15-fast-attention.md)
- 6.16 [Find the Slow Part: Profiling a Training Step](intermediate/16-find-the-slow-part.md)
- 6.17 [Smaller Attention: MQA, GQA, MLA and Windows](intermediate/17-smaller-attention.md)
- 6.18 [Reading Papers, with a Glossary and a Timeline](intermediate/18-papers-glossary-timeline.md)
- 6.19 **[Project 2: Faster and Better](intermediate/19-project-modern-model.md)**
- 6.20 [Evaluating a Base Model](intermediate/20-evaluating-base-models.md)
- 6.21 [Scaling Laws](intermediate/21-scaling-laws.md)
- 6.22 [Data for Pretraining](intermediate/22-pretraining-data.md)
- 6.23 [Encoders: BERT, Labels and Tags](intermediate/23-encoders.md)
- 6.24 [Training on Many GPUs in PyTorch](intermediate/24-many-gpus.md)
- 6.25 [From Base Model to Assistant: the Theory](intermediate/25-post-training-theory.md)
- 6.26 [Distillation](intermediate/26-distillation.md)
- 6.27 [Open a Released Model and Prove It Matches](intermediate/27-open-a-released-model.md)
- 6-NEW-1 [What Changed Since GPT-2: Six Models on One Drawing](intermediate/NEW-1-what-changed-since-gpt-2.md)
- 6.28 [Quantised Inference](intermediate/28-quantised-inference.md)
- 6.29 [Serving Internals](intermediate/29-serving-internals.md)
- 6.30 [Speculative Decoding and Multi-Token Prediction](intermediate/30-speculative-decoding.md)
- 6.31 **[Project 3: A Small Inference Engine](intermediate/31-project-inference-engine.md)**

### [Advanced](advanced/README.md)

- 6.32 [From a Vague Goal to a Run Plan](advanced/32-from-goal-to-run-plan.md)
- 6.33 [Mixture of Experts](advanced/33-mixture-of-experts.md)
- 6.34 [Before Attention: Recurrent Networks, LSTM and Seq2seq](advanced/34-recurrent-networks.md)
- 6.35 [Linear Attention, State Space Models and Hybrids](advanced/35-hybrids.md)
- 6.36 [Sparse Attention and New Residual Paths](advanced/36-sparse-attention-and-new-residuals.md)
- 6-NEW-2 [Diffusion Language Models](advanced/NEW-2-diffusion-language-models.md)
- 6-NEW-3 [Open Models Side by Side](advanced/NEW-3-open-models-side-by-side.md)
- 6.37 [When a Long Run Goes Wrong](advanced/37-when-a-long-run-goes-wrong.md)
- 6.38 [Reasoning Models and Test-Time Compute](advanced/38-reasoning-models.md)
- 6.39 [Inside an RL Run: Rollouts, Judges and Stale Weights](advanced/39-inside-an-rl-run.md)
- 6.40 [Looking Inside a Model](advanced/40-looking-inside-a-model.md)
- 6.41 **[Final Project: The Best Model for a Fixed Budget](advanced/41-final-project.md)**
