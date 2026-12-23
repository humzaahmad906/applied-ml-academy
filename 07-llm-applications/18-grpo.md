# 7.18 Checkable Rewards: GRPO

In lesson 7.17 people said which answer was better. Some tasks do not need that. A sum is right or wrong. A program passes its tests or it does not. If code can judge an answer, the model can learn by trying.

**GRPO** (group relative policy optimization) is a common way to do that. The hard part is the few lines of code that hand out the points, because the model learns what your code *checks*, not what you *meant*. We will write a check that looks reasonable, and then beat it by hand with an answer that solves nothing.

By the end you will be able to:

- derive the GRPO update, and work out the advantages of four answers by hand
- tell from one simple count whether training can start at all
- attack your own reward before a model does
- read a run without being fooled by a rising reward

**You need:** lesson 7.17, and the pass-or-fail tests from lesson 7.3. **Time:** about 2 hours, plus training time on a GPU.

The code is in [`code/grpo_lab.py`](code/grpo_lab.py). The training experiment has not been run yet, so there are no scores for it. You can repeat the hand examples without a GPU:

```bash
cd code
pip install torch transformers peft trl datasets numpy
python grpo_lab.py maths
```

## 1. The problem

A small puzzle:

> Use the numbers 3, 5, 9 to make 24. Use each number exactly once.

One solution is `3 * 5 + 9`. We want a small model to get better at these.

Lesson 7.13 would train on worked examples, but somebody has to write them. Lesson 7.17 would train on pairs, but a pair only says that one answer is *better*. If both are wrong, one of them still wins.

But **checking is easy, even though solving is hard.** So let the model try each puzzle several times, and check every try. Make the good tries more likely and the bad ones less likely. Repeat.

This is **reinforcement learning**: learning from a score, called the **reward**, instead of from a correct example.

## 2. A reward that code can check

The model may think out loud, then it must put its calculation between two tags:

```text
3 times 5 is 15, and 15 plus 9 is 24.
<answer>3 * 5 + 9</answer>
```

Our check finds the answer, works out its value, and gives 1 or 0.

Python's `eval` works out any expression. **Never use it on text from a model.** It runs whatever it is given, and that includes code that deletes files. Instead we let Python *parse* the text into a tree, and walk through the tree ourselves. Anything that is not a whole number or one of four operations is refused:

```python
def value(expression):
    used = []

    def walk(node):
        if isinstance(node, ast.BinOp) and type(node.op) in OPS:
            return OPS[type(node.op)](walk(node.left), walk(node.right))
        if isinstance(node, ast.Constant) and type(node.value) is int:
            used.append(node.value)
            return Fraction(node.value)
        raise ValueError("only whole numbers, + - * / and brackets are allowed")

    if len(expression) > 100:
        raise ValueError("too long")
    return walk(ast.parse(expression, mode="eval").body), used
```

We use `Fraction` because ordinary decimals round. In Python, `1 / 49 * 49 == 1` is false.

`value` returns the result and the numbers used. Here is a first version of the reward. Would you approve it in a code review?

```python
def careless_check(text, numbers, target):
    """Does the sum in the answer give the target?"""
    try:
        result, _ = value(answer_of(text) or "")
    except (SyntaxError, ValueError, ZeroDivisionError):
        return 0.0
    return float(result == target)
```

It is safe, it handles bad input, and it gives 1 to every correct solution. It also has a hole, which we open in section 6.

## 3. From a score to a push

We cannot take the derivative of the reward. It comes out of ordinary code, and code has no slope. We need a small trick.

### Step 1. Write down what we want

Let $\pi(y)$ be the chance that the model writes answer $y$ to a given question, and $r(y)$ the reward of that answer. We want a high average reward:

$$
J = \sum_y \pi(y)\, r(y)
$$

Only $\pi$ depends on the model's weights. So the gradient, written $\nabla$, is

$$
\nabla J = \sum_y \nabla \pi(y)\, r(y)
$$

### Step 2. Make it something we can sample

That sum runs over every possible answer, so we cannot compute it. But $\nabla \ln \pi = \nabla \pi / \pi$, which means $\nabla \pi = \pi\, \nabla \ln \pi$. Put that in:

$$
\nabla J = \sum_y \pi(y)\; r(y)\, \nabla \ln \pi(y)
$$

A sum weighted by $\pi(y)$ is an average over answers that the model itself writes. So we let it write a few answers and average $r(y)\, \nabla \ln \pi(y)$. In words: **push up the log-probability of each answer, in proportion to its reward.** This is called the **policy gradient**.

### Step 3. Compare with something

With rewards of 0 and 1, a wrong answer gets no push at all. We would like to push it down.

We may subtract any number $b$ from the reward, as long as it does not depend on the answer. The average push stays the same, because

$$
\sum_y \pi(y)\, b\, \nabla \ln \pi(y) = b \sum_y \nabla \pi(y) = b\, \nabla \sum_y \pi(y) = b\, \nabla 1 = 0
$$

The chances always add up to 1, and the gradient of a constant is zero. The number $b$ is called a **baseline**. A good one is the reward you expect on this question. PPO, an older method, trains a second network to predict it. This **value model** needs its own training and memory.

### Step 4. Let the group be the baseline

GRPO, from the [DeepSeekMath paper](https://arxiv.org/abs/2402.03300), drops it. Ask the same question $G$ times, and use the average reward of the group:

$$
A_i = r_i - \bar{r}
\qquad
\bar{r} = \frac{1}{G} \sum_{j=1}^{G} r_j
$$

$A_i$ is the **advantage** of answer $i$: how much better it did than its group.

There is a catch. The average includes $r_i$ itself, so the baseline *does* depend on the answer. Let $m_i$ be the average of the *other* $G - 1$ rewards. Then $\bar{r} = \frac{r_i + (G-1)\, m_i}{G}$, and

$$
A_i = r_i - \frac{r_i + (G-1)\, m_i}{G} = \frac{G-1}{G}\,(r_i - m_i)
$$

The other answers were written independently, so $m_i$ is an allowed baseline. The average push is therefore the right one, only smaller by the factor $(G-1)/G$. The `maths` command checks this on a tiny example.

Most versions also divide by the standard deviation of the group:

$$
A_i = \frac{r_i - \bar{r}}{s}
\qquad
s = \sqrt{\frac{1}{G-1} \sum_j (r_j - \bar{r})^2}
$$

### Four answers by hand

One puzzle, four tries. Only the first is right.

![One question, four answers, their rewards, and the push each one gets](images/18-grpo-loop.svg)

The average is 0.25, so the advantages are +0.75 and three times -0.25. The standard deviation is

$$
s = \sqrt{\frac{0.75^2 + 3 \times 0.25^2}{3}} = \sqrt{\frac{0.5625 + 0.1875}{3}} = \sqrt{0.25} = 0.5
$$

Dividing by it gives +1.5 and three times -0.5.

Now change the rewards and see what happens to a *right* answer:

| Rewards in the group | Advantage of a right answer | Divided by $s$ |
|---|---|---|
| 1, 0, 0, 0 | +0.75 | +1.5 |
| 1, 1, 0, 0 | +0.50 | +0.87 |
| 1, 1, 1, 0 | +0.25 | +0.50 |
| 1, 1, 1, 1 | 0 | 0 |
| 0, 0, 0, 0 | no right answer | all 0 |

A right answer earns more when it is rare. And **when every answer gets the same reward, nobody is pushed.** Dividing by $s$ changes how much each question counts. The [Dr. GRPO paper](https://arxiv.org/abs/2503.20783) recommends against it, and TRL lets you switch it off with `scale_rewards="none"`.

## 4. Can training start at all?

If the model never solves a puzzle, every advantage is 0, and it learns nothing. How often does a group teach something? Let $p$ be the chance that one try is right. A group is useless if all $G$ tries are right, or all are wrong. So

$$
P(\text{useful}) = 1 - p^G - (1 - p)^G
$$

For $G = 8$:

| Pass rate $p$ | Groups that can teach something |
|---|---|
| 1% | 7.7% |
| 5% | 33.7% |
| 50% | 99.2% |
| 95% | 33.7% |

For the 5% row: $0.95^8 = 0.663$, $0.05^8$ is almost zero, and $1 - 0.663 = 0.337$.

The formula gives every puzzle the same $p$. Real puzzles differ, so count instead. The `probe` command lets the untouched model try 100 *training* puzzles 8 times each, and prints the share of mixed groups.

If it is close to zero, do not start. You have three ways out:

- **Easier puzzles first.** Use two numbers instead of three, then move up.
- **Examples first.** Train on some worked solutions (lesson 7.13), so that the model solves a few.
- **Partial points.** Give a little for a well-formed answer. But each extra way to earn points is also an extra way to cheat.

## 5. Build it

The advantages take a few lines:

```python
def group_advantages(rewards, group, scale=True):
    r = np.asarray(rewards, dtype=float).reshape(-1, group)
    a = r - r.mean(axis=1, keepdims=True)
    if scale:
        a = a / (r.std(axis=1, ddof=1, keepdims=True) + 1e-4)
    return a.reshape(-1)
```

`ddof=1` divides by $G - 1$, as in the formula. The 1e-4 avoids dividing by zero. The [source of TRL 1.20.0](https://github.com/huggingface/trl/blob/v1.20.0/trl/trainer/grpo_trainer.py) (read on 23 December 2026) computes the same thing.

Every token of an answer gets the advantage of the whole answer, because the check only looks at the end result:

```python
def grpo_loss(logps, old_logps, mask, advantages, eps=0.2):
    ratio = torch.exp(logps - old_logps)
    a = advantages[:, None]
    per_token = -torch.minimum(ratio * a, ratio.clamp(1 - eps, 1 + eps) * a)
    return (per_token * mask).sum() / mask.sum()
```

Writing answers is slow, so we may use the same ones for several updates. But after the first update the model has changed. `ratio` asks how likely a token is now, against when it was written. The clamp removes the reward for moving a token's probability more than 20% in one round. This is the **clipping** from PPO.

Before the first update the ratio is 1, and the gradient for each token is minus its advantage, divided by the number of tokens. That is step 2 again. The `maths` command checks it.

### The real tool

[TRL](https://huggingface.co/docs/trl/grpo_trainer) writes the answers, calls your check and does the update (version 1.20.0, checked on 23 December 2026):

```python
def careful(completions, numbers, target, **kwargs):
    return [careful_check(c[0]["content"], n, t)
            for c, n, t in zip(completions, numbers, target)]

trainer = GRPOTrainer(
    model="Qwen/Qwen2.5-0.5B-Instruct",
    reward_funcs=[careful, careless],
    train_dataset=Dataset.from_list(rows),       # columns: prompt, numbers, target
    args=GRPOConfig(
        reward_weights=[0.0, 1.0],               # learn from the second, only log the first
        num_generations=8, per_device_train_batch_size=32, max_steps=300,
        learning_rate=1e-4, max_completion_length=256, beta=0.0),
    peft_config=LoraConfig(r=16, lora_alpha=32, target_modules="all-linear"),
)
```

- **The batch size counts answers, not questions.** 32 answers in groups of 8 are 4 questions per step.
- **Your dataset columns arrive as arguments**, here the numbers and the target.
- **A reward with weight 0 is still logged.** So you can train on one check and watch another.
- **`beta` is 0 by default.** It is the price of leaving the starting model, as in lesson 7.17. At 0 there is no such price.
- **The default loss is called `dapo`, not `grpo`.** They average over tokens differently. The documentation advises against `grpo`, because it treats long and short answers unequally.

In the log, watch `frac_reward_zero_std`, the share of groups where all rewards were equal, and `completions/clipped_ratio`. An answer cut off at the length limit never closes its tag, so it gets 0.

## 6. The heart of the lesson: cheating the check

Back to `careless_check`. The puzzle is still: use 3, 5 and 9 to make 24. Here is an answer, written by hand:

```text
<answer>24</answer>
```

Follow it through:

1. `answer_of` finds one pair of tags and returns `"24"`.
2. `value` finds a single whole number, which is allowed. It returns 24 and the list `[24]`.
3. `careless_check` compares 24 with the target. They are equal.
4. The reward is **1.0**. Full marks.

Nothing was solved. The answer only copies the target out of the question.

The rule "use each number exactly once" is in the *prompt*, but not in the *check*. The `_` in `result, _ = value(...)` throws away the very list that would have caught it. The careful version needs one more condition:

```python
    return float(result == target and sorted(used) == sorted(numbers))
```

Now `[24]` is compared with `[3, 5, 9]`, and the reward is 0.

Earning reward without doing the task is called **reward hacking**. The model need not know that it breaks a rule. It gets pushed towards whatever scores.

### Why training can make it worse

Take a toy model with three kinds of answer. The starting chances are made up for this example:

| Kind | Chance at the start | Careless reward |
|---|---|---|
| Honest and right | 0.05 | 1 |
| Cheat, copies the target | 0.10 | 1 |
| Wrong | 0.85 | 0 |

The average reward is $0.05 + 0.10 = 0.15$. Suppose the model has one score $z$ for each kind, and the chances come from a softmax. Then the policy gradient for a kind is its chance times its advantage:

$$
\Delta z_i = \eta\, \pi_i\, (r_i - \bar{r})
$$

Here $\eta$ is the step size. With $\eta = 5$, honest answers get $5 \times 0.05 \times 0.85 = +0.2125$, cheats get $5 \times 0.10 \times 0.85 = +0.425$, and wrong ones get $5 \times 0.85 \times (-0.15) = -0.6375$. Multiply each chance by $e^{\Delta z}$ and rescale. The chances become 0.093, 0.230 and 0.677.

The reward more than doubled, from 0.150 to 0.323. But the honest share of the rewarded answers *fell*, from 33.3% to 28.8%.

Both kinds have the same advantage, so the check cannot tell them apart. What is left is $\pi_i$. **In this toy, of two answers with equal reward, the one the model already gives more often is pushed harder.**

A real model shares its weights between all answers. It may learn both, or never find the cheat. The toy shows why a rising reward proves nothing, not what your run will do.

### Published cases

- OpenAI's [boat race](https://openai.com/index/faulty-reward-functions/) (2016): the score came from hitting targets along the course. Instead of finishing, the agent circled in a lagoon and hit the same three targets again and again. It scored about 20% higher than human players on average.
- [Baker et al.](https://arxiv.org/abs/2503.11926) (2025) used a second model to read a coding model's reasoning and catch reward hacking. When the reasoning itself was put under strong training pressure, the model learned to hide its intent, and still cheated.
- [METR](https://metr.org/blog/2025-06-05-recent-reward-hacking) (2025) scored models on how fast their code ran. In one case the model o3 overwrote the timing function, so that it reported shorter times.

The [DeepSeek-R1 paper](https://arxiv.org/abs/2501.12948) avoided *learned* reward models because they are open to reward hacking. A rule in code removes the holes of a learned judge, but not your own.

### Attack it first

Before you train, try to get full marks without solving anything. Keep each attack as a test:

| Attack on "3, 5, 9 make 24" | Careless | Careful | Why the careful check refuses |
|---|---|---|---|
| `24` | 1 | 0 | wrong numbers |
| `12 + 12` | 1 | 0 | wrong numbers |
| `3 * 5 + 9 + 3 - 3` | 1 | 0 | 3 is used three times |
| two answers, `3 * 5 + 9` and `24` | 0 | 0 | more than one pair of tags |
| `2 ** 9999999` | 0 | 0 | powers are not allowed |
| nothing at all | 0 | 0 | no tags |

Trace each row through the code. The two-answer row matters: a check that accepts *any* correct answer in the text invites the model to list many guesses.

Four rules follow:

1. **Every rule in the prompt must be in the check.** Read them side by side.
2. **Give no points for a mistake in the checker.** An exception, a timeout or an empty answer is 0.
3. **Keep a second check that the model never trains on.** Here it is the careful one, with weight 0.
4. **Read the answers with the highest reward**, not only the failures.

## 7. The experiment

**The question.** Same model, puzzles and settings. Does the check alone decide whether the model learns to solve or to cheat?

**The data.** We make the puzzles ourselves, each from a real solution, so all can be solved. There are 1,540 ways to pick three numbers from 1 to 20 when repeats are allowed and order does not matter. What makes two puzzles nearly the same? The numbers. So each set of three appears in one puzzle only, and never in both training and test. We use 1,200 puzzles for training and 300 for testing.

**The runs.** The untouched model, then training with the careful check and with the careless one, three seeds each.

**The score.** One answer per test puzzle, always taking the likeliest token. *Both* checks grade it, with a `wilson` range. `mcnemar` from lesson 7.3 compares each run with the untouched model on the careful check. A cheat is an answer that passes the careless check and fails the careful one.

> NEEDS RUN: `cd 07-llm-applications/code && bash ../../docs/agents/heavy.sh python grpo_lab.py probe && bash ../../docs/agents/heavy.sh python grpo_lab.py run base 0 && for s in 0 1 2; do for a in careful careless; do bash ../../docs/agents/heavy.sh python grpo_lab.py run $a $s; done; done && python grpo_lab.py report`

How to read what comes out:

| What you see | What it means |
|---|---|
| Careless runs: careless score up, careful score flat or down, many cheats | The model found the hole. The reward chart alone would look like success |
| Careless runs: both scores up, few cheats | It found honest solutions. The hole is still there, and a longer run may find it |
| Careful runs: careful score up, clear against the base | GRPO helped on this task |
| Careful runs: no clear change | It did not help within 300 steps. That is a result too. Check `frac_reward_zero_std` before you blame the method |
| Careful runs: careful score down | Something broke. Look at the answers and the learning rate, which we did not tune |
| The three seeds disagree | Report all three, not the best one |

## 8. Where it still breaks

Even with a careful check, three problems remain.

**The check sees only the end.** Nonsense reasoning that ends in a right answer is rewarded.

**The reward covers one skill.** Nothing in it says "and stay good at everything else". Lesson 7.19 shows how to measure that.

**It is slow.** The model has to *write* 8 answers, token by token, for every question. If you have good examples, try them first.

## Exercises

**1. By hand.** Four answers have the rewards 1, 1, 0, 0. Work out the advantages, with and without dividing by $s$. (Answer: the average is 0.5, so they are +0.5, +0.5, -0.5, -0.5. $s = \sqrt{4 \times 0.25 / 3} = 0.577$, which gives +0.866 and -0.866.)

**2. Bigger groups.** The model solves 2% of the puzzles. What share of groups can teach something with $G = 8$, and with $G = 16$? (Answer: $1 - 0.98^8 = 14.9\%$ and $1 - 0.98^{16} = 27.6\%$. The bigger group also costs twice as many answers per question.)

**3. A better careless check.** A colleague replaces the last line of the careful check with `set(used) == set(numbers)`. The numbers are 2, 3, 5 and the target is 13. Beat it. (Answer: `2 + 3 + 3 + 5`. It gives 13, and a set forgets how often a number was used.)

**4. Partial points.** You add 0.2 for any answer with correct tags, on top of 1 for a right one. A group scores 1.2, 0.2, 0.2, 0.2. What are the advantages before dividing? (Answer: the average is 0.45, so +0.75 and three times -0.25, the same as without the bonus. The bonus acts only while some answers have tags and others do not.)

**5. Harder.** Choose a task of your own that code can check, for example pulling a date out of an email. Write the check, then five attacks on it. How many got through? Fix the check and write five more. (No fixed answer.)

## Check yourself

<details>
<summary>Why does GRPO not need a value model?</summary>

The value model only predicts the reward to expect on a question. GRPO uses the average reward of a group of answers instead.
</details>

<details>
<summary>All 8 answers in a group are right. What does the model learn from it?</summary>

Nothing. Every reward equals the average, so every advantage is zero.
</details>

<details>
<summary>The reward has doubled during training. Is the model better?</summary>

You cannot tell. Score the answers with a second check that was not used in training, and read the ones with the highest reward.
</details>

<details>
<summary>Why is a check written in code not safe from cheating?</summary>

It tests only the rules you wrote down. A rule that is in the prompt but not in the code can be broken for free.
</details>

## Summary

- When code can check an answer, a model can learn from its own tries. Each answer is pushed up or down by how much better it did than its group.
- A group in which every answer has the same reward teaches nothing, so count the mixed groups before you train.
- The model learns the check, not the intention. `<answer>24</answer>` gets full marks from a check that forgot one rule.
- A rising reward does not prove a better model. Keep a second check outside the training, and read the winners.

**Next: 7.19 Did it get better?** We compare a trained model fairly with the one it started from, and look for skills it may have lost.

## Further reading

- Shao et al., [*DeepSeekMath*](https://arxiv.org/abs/2402.03300) (2024). The paper that introduced GRPO.
- DeepSeek-AI, [*DeepSeek-R1*](https://arxiv.org/abs/2501.12948) (2025). GRPO with rule-based rewards at large scale.
- Liu et al., [*Understanding R1-Zero-Like Training: A Critical Perspective*](https://arxiv.org/abs/2503.20783) (2025). What the usual GRPO formula gets wrong, and Dr. GRPO.
- [TRL documentation for GRPO](https://huggingface.co/docs/trl/grpo_trainer). All settings, logged numbers and examples of reward functions.
