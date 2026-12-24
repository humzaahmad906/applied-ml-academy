<p align="center">
  <img width="100%" src="../images/banner.svg" alt="Deep Learning, Vision and RL cover">
</p>

<h1 align="center">5. Deep Learning, Vision and RL: Advanced</h1>

<p align="center">Decide what to build, work with new methods, and prove that a system is ready.</p>

<p align="center">
  <a href="#lessons">Lessons</a> · <a href="#check">Check yourself</a> · <a href="../README.md">The whole course</a> · <a href="../../README.md">All courses</a>
</p>

| | |
| --- | --- |
| Start here | 5.34 [From a Vague Request to a System That Sees or Acts](34-from-request-to-system.md) |
| Size | 12 lessons, 1 of them a project. About 30 hours for the lessons and 4 to 6 days for the project |
| One path only | Vision: 22 hours and the project. Reinforcement learning: 10 hours and the project |
| Before you start | The [Intermediate](../intermediate/README.md) level, or a job in which you train networks |
| Tools used | PyTorch, NumPy, scikit-learn. The ideas of diffusion models, world models and robot models |
| Install | [Set up once](../README.md#setup) |
| After this | Course [6, LLMs from Scratch](../../06-llms-from-scratch/README.md), or course [11, System Design to Principal](../../11-system-design/README.md) |

## Who this is for

You train and repair networks at work, or you finished Intermediate. Now people ask you *what* should be built, whether a new method is worth it, and whether the system may be switched on.

**Start here if you can** find the cause of a training run that fails, compare two models on the same test data with a range, and explain either a detector or PPO to a colleague.

You do not have to read all lessons in a row. Lessons 5.37 to 5.39 belong together, and so do 5.41 and 5.42. The Final Project needs 5.34 and 5.43, and two or three lessons of your path.

**You need a little more before these lessons:**

| Before lesson | Do this first |
| --- | --- |
| 5.35 | [2.25 SVD from Scratch](../../02-maths-for-ml/advanced/25-svd.md), and the part on the loss in [7.7 Embeddings: Search by Meaning](../../07-llm-applications/beginner/07-embeddings.md) |
| 5.38 | [2.22 Entropy, Cross-Entropy and KL](../../02-maths-for-ml/intermediate/22-entropy-and-cross-entropy.md) |
| 5.40 | [4.10 Gradient Boosting: Fit What Is Left](../../04-machine-learning/beginner/10-gradient-boosting.md) |
| 5.42 | [7.23 Inside a VLM: From Pixels to Tokens](../../07-llm-applications/intermediate/23-inside-a-vlm.md) |
| 5.43 | [2.14 Confidence Intervals and the Bootstrap](../../02-maths-for-ml/beginner/14-confidence-intervals.md) and [7.5 Build the Test First](../../07-llm-applications/beginner/05-build-the-test-first.md) |

<a id="lessons"></a>
## Lessons

| Lesson | What you get | Time | Vision only | RL only |
| --- | --- | --- | --- | --- |
| 5.34 [From a Vague Request to a System That Sees or Acts](34-from-request-to-system.md) | a one-page design, and sometimes a good reason to build nothing | 2 h | yes | yes |
| 5.35 [Learning Without Labels](35-learning-without-labels.md) | networks that learn from pictures nobody labelled | 3 h | yes | no |
| 5.36 [From Flat Pictures to 3D](36-three-dimensions.md) | depth, camera geometry, and scenes in 3D | 3 h | yes | no |
| 5.37 [Diffusion from Scratch](37-diffusion.md) | a network that draws, derived step by step | 3 h, plus training | yes | no |
| 5.38 [Latent Diffusion and Guidance](38-latent-diffusion.md) | large pictures, and pictures on request | 3 h, plus training | yes | no |
| 5-NEW-2 [Inside an Image Generator: Diffusion Transformers](NEW-2-diffusion-transformers.md) | what replaced the U-Net, and how words steer a picture | 2.5 h, with training | yes | no |
| 5.39 [Image and Video Generation Today](39-image-and-video-generation.md) | few steps, following instructions, and video | 3 h | yes | helps |
| 5.40 [Networks on Graphs](40-networks-on-graphs.md) | networks for people, roads and molecules | 3 h | no | no |
| 5.41 [Learning from Recordings, and Planning Ahead](41-recorded-data-and-planning.md) | learning from a log, and thinking before acting | 2.5 h | no | yes |
| 5.42 [World Models and Robot Policies](42-world-models-and-robots.md) | learned worlds, robot models, and tests of a few tries | 2.5 h | no | yes |
| 5.43 [How Much Evidence Is Enough?](43-how-much-evidence.md) | what a test result allows you to claim | 2.5 h | yes | yes |
| 5.44 **[Final Project: The Returns Desk](44-final-project.md)** | a request, a budget, a release, and a week in which something changes | 4 to 6 days | yes | yes |

**One path only.** For **vision**, read 5.34 to 5.39, then 5.43 and 5.44. For **reinforcement learning**, read 5.34, then 5.41 to 5.44. Lesson 5.39 is worth your time too, because many robot models use the same flow matching. Lesson 5.40 stands alone.

<a id="the-desk"></a>
## The returns desk in one page

Lessons 5.34, 5.43 and 5.44 tell of one invented clothes shop. Parcels come back. A camera above a table looks at each item, and a program names it: one of ten kinds, from T-shirt to ankle boot. A small cart brings the item to its shelf.

| Quantity | Value |
| --- | --- |
| Items on a normal day | 200 |
| A person names one item | 15 seconds, so 50 minutes a day |
| An item on the wrong shelf | 5 minutes to find |
| A program that is right on 90% | 20 mistakes, so 100 minutes a day: worse than no program |

The pictures are [Fashion-MNIST](https://github.com/zalandoresearch/fashion-mnist), small grey pictures of clothes. The floor of the cart is the small grid of lesson [5.12](../beginner/12-values-and-bellman.md): cells, shelves in the way, one goal. The code that the labs share is listed on the [Intermediate page](../intermediate/README.md#shared).

<a id="check"></a>
## Check yourself before you start

Questions 1 to 3 are for everybody, 4 to 7 for the vision path, and 8 to 10 for the reinforcement learning path.

<details>
<summary>1. A new network does not learn. Which test with 30 pictures do you run first, and what does it tell you?</summary>

Can it learn these 30 by heart? If not, there is a bug or a bad learning rate, and more data will not help. Gap: lesson [5.18](../intermediate/18-broken-training.md).
</details>

<details>
<summary>2. A network with 50 plain layers has a higher training error than one with 20. Is that overfitting?</summary>

No. Overfitting has a low training error. The deep network is hard to train, and shortcuts repair it. Gap: lesson [5.19](../intermediate/19-residual-networks.md).
</details>

<details>
<summary>3. Two models are right on 90% and 91% of the same 500 pictures. How do you compare them?</summary>

In pairs: for each picture, subtract one result from the other, and give the mean with its range. Only the pictures on which they differ count. Gap: lesson [7.5](../../07-llm-applications/beginner/05-build-the-test-first.md).
</details>

<details>
<summary>4. (Vision.) One box goes from (0, 0) to (10, 10), the other from (5, 0) to (15, 10). What is their IoU?</summary>

The overlap is 50, both together cover 150, so 1/3. Gap: lesson [5.22](../intermediate/22-iou-nms-map.md).
</details>

<details>
<summary>5. (Vision.) A tumour covers 1% of the pixels. A model marks nothing. What is its pixel accuracy, and what do you report instead?</summary>

99%. Report IoU or Dice for the tumour. Gap: lesson [5.24](../intermediate/24-segmentation.md).
</details>

<details>
<summary>6. (Vision.) A photo of 224 by 224 is cut into patches of 16 by 16. How many tokens? And at twice the side length?</summary>

196, and 784. Attention then costs about 16 times as much. Gap: lesson [5.25](../intermediate/25-vision-transformers.md).
</details>

<details>
<summary>7. (Vision.) A picture comes every 100 ms and the work takes 130 ms. What happens after an hour?</summary>

The queue grows all the time, and each answer is older than the last. Drop old pictures, or do less work for each one. Gap: lesson [5.27](../intermediate/27-vision-in-use.md).
</details>

<details>
<summary>8. (Agents.) Why does PPO limit how far the chance of an action may move in one update?</summary>

The batch was played by the old policy. Far away from it, the estimate can no longer be trusted. Gap: lesson [5.30](../intermediate/30-ppo.md).
</details>

<details>
<summary>9. (Agents.) SAC trains two critics and believes the lower one. Why?</summary>

The actor looks for the action with the highest guess, and so finds the critic's mistakes. The lower of two guesses is less optimistic. Gap: lesson [5.31](../intermediate/31-continuous-actions.md).
</details>

<details>
<summary>10. (Agents.) You pay a small bonus for each step toward the goal, and nothing for a step away. How can that go wrong?</summary>

The agent can step away and back for ever and collect the bonus. Pay a difference of potentials instead. Gap: lesson [5.32](../intermediate/32-environments-and-rewards.md).
</details>

If you miss one or two questions of your path, read the lessons that are named. If you miss three or more, take [Intermediate](../intermediate/README.md) first. It is faster than reading Advanced twice.

## What you can do at the end

- turn a vague request into a one-page design with a needed score, and say when a scanner or a fixed rule is enough
- judge a new method from its paper, and test it in two days
- *vision:* use pictures without labels, get depth from a photo, and explain how current image and video models work
- *agents:* learn from recordings, plan with a model of the world, and read the claims of robot papers with care
- say what a test proves, how many independent cases it holds, and what was not tested
- decide on a release, notice a change in a running system, find its cause, and write it up

The Final Project asks for all of this at once. You get the request, not the steps.

## What this level does not make you

- **Senior by itself.** Adverts for Senior titles in vision, robots and reinforcement learning asked for 4 years in the middle (23 adverts that gave a number, read on 24 December 2026), and Staff titles and above for 6 (25 adverts). These lessons give you the decisions to practise. The years give you the judgement.
- **A researcher.** Many research roles ask for a doctoral degree or published papers. You can read the papers now, and repeat small parts of them.
- **A robot or car engineer.** C++, control, lidar, and the safety rules of an industry are jobs of their own.
- **Somebody who may sign a safety case.** Lesson 5.43 teaches how evidence works. For machines near people there are laws and standards, and experts who know them.
