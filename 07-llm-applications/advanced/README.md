<p align="center">
  <img width="100%" src="../images/banner.svg" alt="LLM Applications cover">
</p>

<h1 align="center">7. LLM Applications: Advanced</h1>

<p align="center">Decide, set the standard, train when it pays, repair and defend.</p>

<p align="center">
  <a href="#lessons">Lessons</a> · <a href="#check">Check yourself</a> · <a href="../README.md">The whole course</a> · <a href="../../README.md">All courses</a>
</p>

| | |
| --- | --- |
| Start here | [7.27 From a Vague Request to a Decision](27-from-request-to-decision.md) |
| Size | 18 lessons, 2 of them projects. About 38 hours for the lessons, a day for Project 4 and 3 to 4 days for the final project. The [short route](#short-route) takes about 12 hours and the projects |
| Before you start | The [Intermediate](../intermediate/README.md) level, or a job in which you run a product with a language model. For the lessons on training also parts of courses 5 and 6, see below |
| Tools used | PyTorch, Transformers, PEFT, TRL, bitsandbytes, ONNX Runtime. The ideas of vLLM and llama.cpp |
| Install | [Set up once](../README.md#setup) |
| After this | Course [8, AI Agents and Security](../../08-ai-agents-security/README.md), and course [11, System Design to Principal](../../11-system-design/README.md) |

## Who this is for

You run a product with a language model at work, or you finished Intermediate. Now people ask you *whether* a thing should be built, how anybody would know that it is good, and whether you need a model of your own.

**Start here if you can** say whether the search or the model caused a wrong answer, price a request, choose a model by the cost of its mistakes, and find which of three changes did the damage.

**What you need from courses 4, 5 and 6**

| Before lesson | Do this first |
| --- | --- |
| 7.27 and 7.28 | Nothing more. These two are for everybody |
| 7.29 to 7.36 (training) | Course 5: [5.2](../../05-deep-learning-vision-rl/beginner/02-one-neuron.md) to [5.15](../../05-deep-learning-vision-rl/intermediate/15-optimisers.md), [5.7 Overfitting and What to Do](../../05-deep-learning-vision-rl/beginner/07-overfitting.md), and [5.5](../../05-deep-learning-vision-rl/beginner/05-tensors-and-shapes.md) to [5.18](../../05-deep-learning-vision-rl/intermediate/18-broken-training.md). Course 6: [6.3 A Byte-Level BPE Tokenizer](../../06-llms-from-scratch/beginner/03-bpe-tokenizer.md), [6.6](../../06-llms-from-scratch/beginner/06-attention-by-hand.md) to [6.8](../../06-llms-from-scratch/beginner/08-transformer-block.md), and [6.11 Choosing the Next Token](../../06-llms-from-scratch/beginner/11-decoding.md). Course 2: [2.22 Entropy, Cross-Entropy and KL](../../02-maths-for-ml/intermediate/22-entropy-and-cross-entropy.md) and [2.23 Softmax and Its Gradient](../../02-maths-for-ml/intermediate/23-softmax.md) |
| 7.30 | [2.25 SVD from Scratch](../../02-maths-for-ml/advanced/25-svd.md) and [2.20 The Chain Rule with Matrices](../../02-maths-for-ml/intermediate/20-matrix-chain-rule.md) |
| 7.31 | [5.20 Faster Training: 16-bit and Compile](../../05-deep-learning-vision-rl/intermediate/20-faster-training.md) helps |
| 7.38 | [6.12 The KV Cache](../../06-llms-from-scratch/beginner/12-kv-cache.md) and [6.28 Quantised Inference](../../06-llms-from-scratch/intermediate/28-quantised-inference.md) |
| 7-NEW-1 | [6.7 Many Heads and Positions: RoPE and Long Context](../../06-llms-from-scratch/beginner/07-heads-and-rope.md) helps, for the positions of image tokens |
| 7-NEW-2 | [5.37 Diffusion from Scratch](../../05-deep-learning-vision-rl/advanced/37-diffusion.md) and [5.39 Image and Video Generation Today](../../05-deep-learning-vision-rl/advanced/39-image-and-video-generation.md) help |

From course 4, the ideas are enough: a baseline, a fair split, no leakage. Lesson [7.5](../beginner/05-build-the-test-first.md) and section 5 of lesson [7.7](../beginner/07-embeddings.md) teach them for this course.

<a id="lessons"></a>
## Lessons

**Decide, and measure so that others believe it**

- 7.27 [From a Vague Request to a Decision](27-from-request-to-decision.md): "Put AI in the inbox." Four options, one page, and sometimes a no.
- 7.28 [An Evaluation Other Teams Can Trust](28-an-evaluation-others-trust.md): two teams, two scores, and no way to compare them. About 2.5 hours.

**A model of your own**

- 7.29 [Training Data: Templates, Masks and Leaks](29-training-data.md): what the model reads, what it is graded on, and one token that spoils everything. About 3 hours.
- 7.30 [LoRA from Scratch](30-lora.md): train a small part of a large model, and know why it works.
- 7.31 [QLoRA and Memory: What Fits on Your GPU](31-qlora-and-memory.md): the full memory sum, before you rent a machine.
- 7.32 [The Training Run: Reading a Loss Curve](32-the-training-run.md): faults that the curve shows, and faults that it hides.
- 7.33 [Preference Tuning: DPO](33-dpo.md): learn from "this answer is better than that one". About 3 hours.
- 7.34 [Beyond DPO: IPO, KTO and ORPO](34-beyond-dpo.md): when there are no pairs, or when DPO does not know when to stop. About 3 hours.
- 7.35 [Checkable Rewards: GRPO](35-grpo.md): learn from a check in code, and see how a model cheats it.
- 7.36 [Did It Get Better?](36-did-it-get-better.md): a fair comparison, and a search for lost skills.
- 7.37 [Run Your Tuned Model Yourself](37-run-it-yourself.md): from a folder of weights to a program that answers.
- 7.38 [Export and Small Devices](38-export-and-small-devices.md): phones, places without Python, and what gets lost on the way. About 3 hours.
- 7.39 **[Project 4: A Small Model Against a Big Prompt](39-project-small-model.md)**: quality, time and cost, with a rule fixed before the first score. About a day.

**Vision models, one step further**

- 7.40 [Other Ways to Build a Vision Model](40-other-vlm-designs.md): an album, a box around the damage, an hour of video. About 2.5 hours.
- 7-NEW-1 [Comparing Vision-Language Models: Open Any Config and Place It](NEW-1-comparing-vlms.md): open any config, place the model on one drawing, and count what a page costs. About 2.5 hours.
- 7-NEW-2 [Models That See, Draw and Speak](NEW-2-models-that-draw-and-speak.md): one model that looks, draws and answers aloud, against a chain of four. About 2 hours.
- 7.41 [Fine-Tuning a VLM: Which Part Should Learn?](41-fine-tuning-a-vlm.md): a reading problem or a habit problem? About 2.5 hours.

**Everything together**

- 7.42 **[Final Project: Ship One Product](42-final-project.md)**: a brief, a bar, a release gate, something that breaks, and questions that you must answer. 3 to 4 days, or 6 if you tune a model.

The other lessons take about 2 hours each. Training runs and downloads come on top. Without a GPU, do the sums, the small settings and the exercises: they hold the decisions. Neither project needs a GPU.

<a id="short-route"></a>
**The short route.** Read 7.27, 7.28, 7.29, 7.30, 7.36, 7.39 and 7.42. You then know when tuning pays, and you have done it once. Take the others when your work asks for them: 7.31 and 7.32 before your first real training run, 7.33 to 7.35 when you have preferences or checks instead of right answers, 7.37 and 7.38 when you host the model yourself, 7.40 to 7.41 when you work with pictures.

**Do you never train models?** Then read 7.27, 7.28 and 7.42. The final project lets you decide against tuning, and asks you to defend that.

<a id="the-shop"></a>
## The shop in one page

Many examples come from one invented shop, Oddwell Tool Hire. It lends tools to people. This is one page of its handbook:

> Cement mixer, model Drumlin 120. One day costs 31 pounds. We take a deposit of 100 pounds and give it back when the tool returns clean. If it comes back late, we charge 18 pounds for each hour. Staff will find it on shelf H783. To keep it longer, the customer must ring extension 7585 before noon.

There is one such page for each tool. Delivery costs 15 pounds. A program turns messages from customers into JSON with the fields `tool`, `days` and `delivery`. The lessons on training use public sets: questions with their SQL query, pairs of answers that people compared, small number puzzles, and photos of receipts.

**Words we use without explaining them again**

| Word | Meaning | Lesson |
| --- | --- | --- |
| range, paired test | how far a score can be trusted, and how to compare two systems on the same questions | [7.5](../beginner/05-build-the-test-first.md) |
| kappa | how far two judges agree beyond luck | [7.5](../beginner/05-build-the-test-first.md) |
| data leakage | the test, or a near copy of it, was in the training data | [7.7](../beginner/07-embeddings.md) |
| the price rule | answer only if you are sure enough for what a mistake costs | [7.9](../beginner/09-answers-you-can-check.md) |
| faithful | every claim in the answer is supported by the passages | [7.15](../intermediate/15-testing-rag.md) |
| gate | a rule fixed in advance that stops a bad change | [7.15](../intermediate/15-testing-rag.md) |
| KV cache | the memory that each running conversation takes on the GPU | [7.18](../intermediate/18-serving-and-cost.md) |

<a id="check"></a>
## Check yourself before you start

Questions 1 to 7 matter now. Questions 8 to 10 matter only before lesson 7.29.

<details>
<summary>1. Why can you not add a BM25 score to a cosine?</summary>

They have different scales. BM25 has no upper limit and changes from question to question. A cosine is never above 1. Join the *ranks*, or bring both to one scale first. Gap: lesson [7.13](../intermediate/13-hybrid-and-reranking.md).
</details>

<details>
<summary>2. The right passage was found and sent, and the answer is still wrong. What do you work on, and what do you leave alone?</summary>

On the prompt or the model. A better search cannot repair this answer. Gap: lesson [7.15](../intermediate/15-testing-rag.md).
</details>

<details>
<summary>3. A person calls 90 of 100 answers good. A model as judge calls all 100 good. They agree on 90%. How good is the judge?</summary>

Worthless. Its kappa is 0: it agrees no more than luck would, and it found none of the bad answers. Gap: lesson [7.5](../beginner/05-build-the-test-first.md).
</details>

<details>
<summary>4. A wrong answer costs 8 pounds, a needless refusal costs 2. How sure must the assistant be before it answers?</summary>

More than $8 / (8 + 2) = 80\%$. Gap: lesson [7.9](../beginner/09-answers-you-can-check.md), section 4.
</details>

<details>
<summary>5. A GPU has room for the model, and still it can serve only a few long conversations at once. What fills the memory?</summary>

The KV cache. Each conversation keeps numbers for every token that it has read or written. Gap: lesson [7.18](../intermediate/18-serving-and-cost.md).
</details>

<details>
<summary>6. Model A is right on 90% and costs 20 times as much per call as model B, which is right on 84%. Which number do you need before you can choose?</summary>

What a wrong answer costs you. If that is much more than the price of a call, A is the cheaper one. Gap: lesson [7.19](../intermediate/19-choosing-a-model.md).
</details>

<details>
<summary>7. The score fell from 92 to 71 after a new index, a new prompt and a new model. With the old index it is 90, with the old prompt 72. What do you conclude, and when would you test more?</summary>

The index caused almost all of it. If the old prompt had also repaired most of it, the two would fail only together, and you would test all four combinations. Gap: lesson [7.21](../intermediate/21-find-the-cause.md).
</details>

<details>
<summary>8. The right token had probability 0.25. What is the loss?</summary>

$-\ln 0.25 = 1.39$. Gap: lesson [2.22](../../02-maths-for-ml/intermediate/22-entropy-and-cross-entropy.md).
</details>

<details>
<summary>9. What happens in one training step, in order?</summary>

Clear the old gradients, run the batch through the model, work out the loss, go backwards for the gradients, change the weights. Gap: lesson [5.6](../../05-deep-learning-vision-rl/beginner/06-training-loop.md).
</details>

<details>
<summary>10. In attention, what do the query, the key and the value of a token do?</summary>

The query asks, the keys of the tokens say how well each one fits, and the values are what gets mixed, more from those that fit better. Gap: lesson [6.6](../../06-llms-from-scratch/beginner/06-attention-by-hand.md).
</details>

If you miss three or more of questions 1 to 7, begin with [Intermediate](../intermediate/README.md). If you have never searched for the cause of a drop under time pressure, read lesson 7.21 before the final project in any case.

## What you can do at the end

- turn a vague wish into a one-page decision with numbers, and say no with a reason
- write a test that several teams use, and refuse to compare scores that do not belong together
- decide between a better prompt, a better search and a tuned model, and say what would change your mind
- prepare data, tune a small model, and find out honestly whether it got better
- work out what fits on a GPU, and move a model to the place where it has to run
- take a product through a release gate, find the fault when it breaks, and write down what the team should learn
- answer hard questions about your own choices

The final project shows these in one repository. In an interview, the report with its incident and its defence says more than the code.

## What this level does not make you ready for

- **The years.** Of the 63 adverts we read on 24 December 2026, 43 gave a number of years, and the middle value was 5. A course can show you the decisions. It cannot give you a team that you coached, or a product that you kept alive for two years.
- **Agents, and the attacks on them.** Course [8](../../08-ai-agents-security/README.md) covers both, and most of the adverts ask for agents.
- **The whole system around the model.** Releases, clusters, chat services and the choice to build or to buy are in courses [10](../../10-mlops/README.md) and [11](../../11-system-design/README.md).
- **Research and very large training runs.** You tune models that exist. Building one from the ground up starts in course [6](../../06-llms-from-scratch/README.md), and doing it at full size is another job.
