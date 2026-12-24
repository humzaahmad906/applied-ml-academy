<p align="center">
  <img width="100%" src="images/banner.svg" alt="Maths for ML cover">
</p>

<h1 align="center">2. Maths for ML</h1>

<p align="center">Three levels, from two flats on a list to the maths inside a research paper.</p>

<p align="center">
  <a href="#levels">Choose a level</a> · <a href="#lessons">Lessons</a> · <a href="../README.md">All courses</a> · <a href="../docs/faq.md">FAQ</a>
</p>

| | |
| --- | --- |
| Start here | [Choose a level](#levels) |
| Size | 31 lessons in 3 levels, 4 of them projects |
| Level | Beginner, Intermediate, Advanced |
| Before you start | Beginner needs school maths and Python up to lesson 1.8, then NumPy (lessons 1.11 and 1.12). The page of each level says what it needs |
| Tools used | NumPy, SciPy, scikit-learn, Pillow |
| Code | [code/](code/) |

People who build models use maths for three things. They read what a model does. They find out why it does not train. And they judge whether a result is real or luck. This course follows the way that use grows: first you follow the maths of a simple model and test its score, then you train and repair networks, then you read papers and derive things yourself. Every idea is worked by hand first and then built in a few lines of NumPy.

<a id="levels"></a>
## Choose a level

| | [Beginner](beginner/README.md) | [Intermediate](intermediate/README.md) | [Advanced](advanced/README.md) |
| --- | --- | --- | --- |
| Start here if you can | solve an equation from school and use NumPy arrays | find a gradient, choose a learning rate and put a range on a score | train a network and derive the gradient of a layer |
| You learn to | read a model, train it, and say how sure you are | find out why training is slow, stuck or wrong | take a table apart, work with noise, and check a paper |
| Lessons | 2.1 to 2.16 | 2.17 to 2.24 | 2.25 to 2.31 |
| Time | about 30 hours and a 1-day project | about 14 hours and a half-day project | about 11 hours and 1.5 days of projects |
| At the end | a decision: is a blood test worth it? | a classifier with a gradient you can trust | an image compressor, and a report on two models |

**Not sure?** The page of each level has a short check. Each question names the lesson that closes the gap. You may start at any level, and stop at the end of any level.

**How much do you need?** That depends on where you want to go.

| You want to | Take |
| --- | --- |
| do course [4, Machine Learning](../04-machine-learning/README.md) | Beginner. One lesson there ([4.19](../04-machine-learning/intermediate/19-odd-ones-and-maps.md)) also uses lesson 2.22 |
| do courses [5, Deep Learning](../05-deep-learning-vision-rl/README.md) and [6, LLMs from Scratch](../06-llms-from-scratch/README.md) | Beginner and Intermediate |
| work with models but not train them (courses 7 to 11) | Beginner, and the rest when a lesson names it |
| read papers and build your own methods | all three |

**Is this enough for a job?** Maths alone is not a job. We read adverts for machine learning and data science on 24 December 2026. They ask for statistics, experiments and judging uncertainty far more often than for linear algebra or calculus by name. That is why ranges and tests are in the first level here. Some adverts also ask for a degree in a subject with a lot of maths. This course does not replace a degree.

## How to take the course

1. Take the check on the page of a level, and start where you miss only a few questions.
2. Read the lessons of a level in order. In Beginner, skip what is marked optional.
3. Do the sums on paper before you read the answer. This matters more here than in any other course.
4. Run the scripts yourself. A lesson gives the command and says how to read the result.
5. Build the project at the end of the level before you go on.

<a id="setup"></a>
### Set up once

Course 1 starts scripts with `uv run`. Here we write `python`, so make one environment for the whole course. In a terminal, go to the folder `02-maths-for-ml/` and type:

```bash
uv venv
source .venv/bin/activate        # on Windows: .venv\Scripts\activate
uv pip install numpy scipy scikit-learn pillow
python code/vectors_lab.py
```

Type the `activate` line again in each new terminal. All commands in the lessons run from this folder. The datasets and photos of the projects come with scikit-learn, so there is nothing to download, and no lesson needs a GPU. To draw the heat map of lesson 2.11 you also need `matplotlib`. What an environment is: lesson [1.18](../01-python-software-engineering/beginner/18-packages-and-environments.md).

<a id="lessons"></a>
## Lessons

### [Beginner](beginner/README.md)

- 2.1 [Turning Things into Vectors](beginner/01-vectors.md)
- 2.2 [Dot Products, Angles and Projection](beginner/02-dot-products.md)
- 2.3 [A Matrix Is a Map](beginner/03-matrices-as-maps.md)
- 2.4 [Batches, Shapes and Einsum](beginner/04-batches-and-einsum.md)
- 2.5 [Derivatives](beginner/05-derivatives.md)
- 2.6 [The Chain Rule, Exp, Log and Sigmoid](beginner/06-chain-rule-exp-log.md)
- 2.7 [Gradients: Slopes in Many Directions](beginner/07-gradients.md)
- 2.8 [Gradient Descent and the Learning Rate](beginner/08-gradient-descent.md)
- 2.9 [Conditional Probability and Bayes](beginner/09-probability-and-bayes.md)
- 2.10 [Random Variables and Distributions](beginner/10-distributions.md)
- 2.11 [Expectation, Variance and Covariance](beginner/11-expectation-and-variance.md)
- 2.12 [Samples and the Central Limit Theorem](beginner/12-sampling-and-clt.md)
- 2.13 [Maximum Likelihood](beginner/13-maximum-likelihood.md)
- 2.14 [Confidence Intervals and the Bootstrap](beginner/14-confidence-intervals.md)
- 2.15 [Is It Luck? Permutation Tests](beginner/15-permutation-tests.md)
- 2.16 **[Project 1: Is the Blood Test Worth It?](beginner/16-project-blood-test.md)**

### [Intermediate](intermediate/README.md)

- 2.17 [Rank: How Much a Matrix Really Says](intermediate/17-rank.md)
- 2.18 [Least Squares: The Best Wrong Answer](intermediate/18-least-squares.md)
- 2.19 [Eigenvalues: What Happens If You Repeat It](intermediate/19-eigenvalues.md)
- 2.20 [The Chain Rule with Matrices](intermediate/20-matrix-chain-rule.md)
- 2.21 [Better Steps: Noise, Momentum and Adam](intermediate/21-momentum-and-adam.md)
- 2.22 [Entropy, Cross-Entropy and KL](intermediate/22-entropy-and-cross-entropy.md)
- 2.23 [Softmax and Its Gradient](intermediate/23-softmax.md)
- 2.24 **[Project 2: A Classifier and Its Gradient Checker](intermediate/24-project-classifier.md)**

### [Advanced](advanced/README.md)

- 2.25 [SVD from Scratch](advanced/25-svd.md)
- 2.26 [PCA: Directions That Matter](advanced/26-pca.md)
- 2.27 **[Project 3: An Image Compressor](advanced/27-project-image-compression.md)**
- 2.28 [The Bell Curve in Many Dimensions](advanced/28-multivariate-normal.md)
- 2.29 [The Slope of an Average](advanced/29-slope-of-an-average.md)
- 2.30 [Read the Maths in a Paper](advanced/30-read-the-maths-in-a-paper.md)
- 2.31 **[Final Project: Which Model Do We Ship?](advanced/31-final-project.md)**
