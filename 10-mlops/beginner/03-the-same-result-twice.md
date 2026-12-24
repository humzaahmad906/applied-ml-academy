# 10.3 The Same Result Twice

You train the model from lesson 10.1, write the score in a message, and go home. The next morning a colleague runs the same notebook and gets a different score. Not by much. Whose number is right?

It gets worse when you compare the lists. The two scores are close, but some of the 100 customers to call are different people. So "about the same score" did not mean "about the same model".

Something was different. If you cannot say what, you also cannot say whether your next improvement is real.

By the end you will be able to:

- name the inputs of a training run and freeze each one
- explain why the order of a sum changes its last digits, and pick a sensible tolerance
- say what a seed fixes and what it does not
- give each run a fingerprint, and compare two runs by their predictions

**You need:** [lesson 10.1](01-a-notebook-is-not-a-product.md), Git, and lesson 1.18 (Packages and environments). **Time:** about 2 hours with the lab.

## 1. Two promises that sound alike

"Reproducible" is used for two different things. Keep them apart.

**Rerun:** same data, same code, same settings, same environment, same kind of machine. We expect the same predictions. If they differ, something is out of control.

**Repeat the finding:** new data, or another seed, or another person's code. We expect the same *conclusion*, for example "boosting beats the baseline". The numbers will differ, and they should.

This lesson is about the first. It does not make a model good. A bad model can be rerun perfectly. But without a rerun you cannot search for causes. Lesson 10.4 deals with the second.

## 2. The inputs of a run

A training run is a function. Predictions come out, and these things go in:

| Input | Typical surprise | How we freeze it |
|---|---|---|
| Data | The file was exported again last night | a hash of its content |
| Code | An edit that was never committed | the Git commit, plus a check for changes |
| Settings | A value typed into a cell | one frozen config object |
| Libraries | `pip install` found a newer version | a lock file |
| Chance | No seed, or one more random draw | seeds passed by hand |
| Machine | Another processor, another number of threads | write it down, and compare with a tolerance |

The first four can be frozen completely, the fifth within one version of the libraries. The last cannot be frozen at all, and that is why we need a tolerance.

## 3. One command, one config

The first step has nothing to do with mathematics. **There must be one command that goes from the raw data to the predictions.** Not "run the first four cells, skip the fifth". If a step needs a person, the person is an input that you cannot freeze.

Next, collect the settings in one place:

```python
@dataclass(frozen=True)
class Config:
    kind: str = "boosting"
    seed: int = 0
    max_iter: int = 100
    learning_rate: float = 0.1
    max_leaf_nodes: int = 31
    early_stopping: bool = False
```

`frozen=True` makes Python raise an error when some function tries to change a value on the way. To try something else, you make a changed copy with `replace(config, learning_rate=0.05)`, and the original stays what it was.

Notice that `max_iter=100` is written down although it is the library's default. A default is a setting that somebody else may change.

Passwords do not belong here, and neither do paths on your own machine. Only the content behind a path changes the model.

## 4. The lock file

Your project says "I need scikit-learn, 1.8 or newer". That is a **wish**, and many versions satisfy it. scikit-learn itself needs NumPy, SciPy and others, again as wishes. When you install, a program picks one version of each, so that all wishes hold. This is called resolving. Do it again in three months, and new versions exist, so the answer can be another one. Nobody changed a line of your code.

A **lock file** stores the answer: the exact version of every package, also of those that you never asked for by name. With [uv](https://docs.astral.sh/uv/concepts/projects/layout/), the tool from lesson 1.18, run this once in the course folder:

```bash
uv init --bare
uv python pin 3.13
uv add numpy pandas scikit-learn pyarrow openpyxl
git add pyproject.toml uv.lock .python-version
```

- `pyproject.toml` holds the wishes. `uv add` writes them with a lower bound, such as `>=`.
- `uv.lock` holds the answer. The uv documentation says that it should be checked into version control and not edited by hand.
- `.python-version` holds the version of Python. People forget it, and it matters as much as a library.

To run the training:

```bash
uv run --locked python code/repeat_lab.py
```

Without `--locked`, `uv run` updates the lock file by itself when it does not match `pyproject.toml`. That is handy at your desk and wrong for a run that you want to trust. With `--locked`, uv stops with an error instead. A similar option, `--frozen`, uses the lock file without checking whether it still matches. It will not tell you that somebody added a package and forgot to lock. ([uv documentation](https://docs.astral.sh/uv/concepts/projects/sync/), read 23 December 2026.)

New releases do not make a lock file outdated. You move to newer versions when you decide to, with `uv lock --upgrade`, in a commit of its own. Then rerun the training and compare predictions. If they moved, you know why.

**What the lock file does not hold:** the operating system, its own libraries, the processor. A container image fixes the first two (lesson 9.6, Images that build fast and stay small). Nothing fixes the processor.

## 5. Seeds

A computer's random numbers come from a formula. Each number is computed from the one before. The start value is the **seed**. Same seed, same formula, same order of calls: same numbers.

### A tiny generator by hand

Take the rule: the next number is $(5x + 3) \bmod 16$. "mod 16" means the remainder after dividing by 16. Start with the seed 1.

- $5 \times 1 + 3 = 8$, remainder 8
- $5 \times 8 + 3 = 43$, remainder 11
- $5 \times 11 + 3 = 58$, remainder 10
- $5 \times 10 + 3 = 53$, remainder 5

The stream is 8, 11, 10, 5, and always will be. Real generators have a much better formula and a much larger state, but they work in the same way.

Now your script uses this stream twice. The first number picks the rows for a quick plot, the second one starts the model. The model gets 11. A week later someone deletes the plot. The first number now goes to the model, and it gets 8. **The seed is the same, and the model is different.** No setting changed, and the plot looks unrelated.

The repair: give each use its own generator, and do not share a global one.

```python
rows_rng  = np.random.default_rng([seed, 1])
model_rng = np.random.default_rng([seed, 2])
```

Now nothing that happens to the first can move the second. In scikit-learn, pass `random_state=seed` to every object that takes it, with an integer.

### What a seed does not fix

**Another version of the library.** NumPy says plainly that the stream of its new `Generator` may change between feature releases. It promises equal numbers only for the same build, in the same environment, on the same machine ([compatibility policy](https://numpy.org/doc/stable/reference/random/compatibility.html), read 23 December 2026). So a seed without a lock file is half a promise.

**Another device.** PyTorch writes that completely reproducible results are not guaranteed across releases, commits or platforms, and that CPU and GPU can differ even with the same seed ([notes on randomness](https://docs.pytorch.org/docs/2.16/notes/randomness.html), read 23 December 2026).

**The order of a set of strings.** Python mixes a secret random number into the hash of each string, and a new one at each start. So `list({"uk", "france", "spain"})` can come out in another order tomorrow. If your columns come from a set, the model sees them in another order. Many tutorials put `os.environ["PYTHONHASHSEED"] = "0"` at the top of the script. That does nothing for the running program, because Python reads the variable when it starts. The real repair is `sorted(...)`.

**The order of files.** `os.listdir` and `glob` promise no order. Sort here, too.

### Do we need a seed at all?

Look at what our model does with it. The scikit-learn page for `HistGradientBoostingClassifier` lists two uses of `random_state`: drawing a sample of rows when it sets the bin limits, and splitting off rows for early stopping. We switched early stopping off in lesson 10.1. In version 1.8, the source code draws the sample only when there are more than 200,000 rows. Below that, **our seed should change nothing at all.** Turn early stopping on, and it should change every prediction. The lab checks both. So before you set a seed, ask where the randomness enters.

## 6. The last digits

Freeze everything above, change the machine, and the predictions may still differ, somewhere far behind the decimal point. No randomness is involved. It comes from the way computers add.

### By hand

A computer stores a number with about 16 significant digits. To see the effect, take a machine that keeps only three. It rounds after each step. Add 100, 0.4 and 0.4:

- From left to right: 100 + 0.4 = 100.4, stored as 100. Then 100 + 0.4 = 100.4, stored as 100. **Result: 100.**
- Small ones first: 0.4 + 0.4 = 0.8. Then 100 + 0.8 = 100.8, stored as 101. **Result: 101.**

Same numbers, another order, another sum. In real Python, with its 16 digits, `(0.1 + 0.2) + 0.3` gives 0.6000000000000001, while `0.1 + (0.2 + 0.3)` gives 0.6.

Training is made of sums over all rows. With several threads, each thread adds up a part, and the parts are added at the end. Another number of threads means other parts, so another order. Another processor or another build of the math library may group the numbers differently, too.

### Which tolerance?

We use **$10^{-9}$**. That is far above rounding, and far below any difference that could matter to somebody who calls customers.

> Optional, go deeper: where this number comes from. You can jump to **Two warnings**.

Each step rounds by at most a share of $2^{-53} \approx 1.1 \times 10^{-16}$. In a sum of $n$ positive numbers, these errors can add up to about $n$ times that share. For 100,000 rows:

$$
100{,}000 \times 1.1 \times 10^{-16} = 1.1 \times 10^{-11}
$$

That is the worst case for one sum, and usually far less happens, because roundings go up and down. A chance is built from many such sums, so leave room. We use **$10^{-9}$**, about 90 times the worst case of a single sum. A difference below it cannot matter to anyone who calls customers. A difference above it needs an explanation.

Two warnings:

**A tolerance does not cover decisions.** A tree picks the split with the best gain. If two splits are almost equal, the last digit decides which one wins. From there on the trees are different, and some predictions move by a lot. So a tiny cause can have a large effect, now and then. Then those predictions were a coin flip, and that is worth knowing.

**Do not raise the tolerance until the check is green.** If two runs differ by 0.01, writing 0.02 into the test repairs nothing.

### On a GPU (optional)

> Optional, go deeper. You can skip this now and come back in Intermediate.

Our shop model trains on the CPU. A neural network on a GPU adds two more reasons for a changed last digit, and in training a last digit grows: it changes a weight, which changes the next gradient, and so on for thousands of steps.

**Parts finish in any order.** A GPU adds with thousands of threads. In some operations each thread adds its part to the sum when it happens to be ready. That is the sum of 100, 0.4 and 0.4 again, in another order each time. The library may also *time* several algorithms and take the one that is fastest today.

You can ask PyTorch for fixed choices:

```python
import torch

torch.manual_seed(seed)
torch.use_deterministic_algorithms(True)
torch.backends.cudnn.benchmark = False
order = torch.Generator().manual_seed(seed)        # give this to DataLoader(generator=order)
```

Start the program with `CUBLAS_WORKSPACE_CONFIG=:4096:8` in front of the command. [NVIDIA's page](https://docs.nvidia.com/cuda/cublas/index.html) names this setting for repeatable matrix products when several streams share one handle.

`use_deterministic_algorithms(True)` does something useful: if an operation has no repeatable version, it **stops with an error** and names it. PyTorch's [own page](https://docs.pytorch.org/docs/2.16/generated/torch.use_deterministic_algorithms.html) adds that this setting alone is not always enough. If your data loader uses several workers and random augmentation, seed the workers too, as its [notes on randomness](https://docs.pytorch.org/docs/2.16/notes/randomness.html) show. (Pages read on 23 December 2026. The code was tried on a CPU only.)

**The neighbours in the batch matter.** Many GPU programs split a sum differently for a batch of 1 and a batch of 32. So the same row can get another last digit because of the rows next to it. For a language model, one digit can decide which word wins, and all later words follow from it. [He and others](https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/) (2025) sent one prompt 1,000 times to a large model, with the random choice of words switched off, and got 80 different answers. Their explanation is that the batch size changed with the load on the server. If you rent a model, you cannot fix this. Test it with repeated calls (lesson 7.5, [Build the Test First](../../07-llm-applications/beginner/05-build-the-test-first.md)).

**When is it worth it?** Switch the fixed choices on to search for a bug, or for a small test that must give the same numbers every night. For the long run, accept the last digits, and compare several seeds as in section 10.

## 7. Compare predictions, not scores

Most people compare two runs by their score. Here is why that is too weak.

Two customers both buy again. Run A gives them 0.9 and 0.6. Run B gives them 0.6 and 0.9. The log loss is $(-\ln 0.9 - \ln 0.6)/2 = (0.105 + 0.511)/2 = 0.308$ in both runs. The scores are equal to the last digit, and every single prediction moved by 0.3. If the team can call one customer, run A sends them to the second and run B to the first.

An average lets errors cancel. So `compare` in our script reports, from strict to loose:

| Number | Question it answers |
|---|---|
| `same_bits` | Are all predictions identical? |
| `largest_gap` | How far did the worst row move? |
| `rows_beyond_tolerance` | How many rows moved more than rounding explains? |
| `score_change_per_row` | How much did the loss of a typical row move, in either direction? |
| `score_change` | How much did the average move? |
| `list_changed` | What share of the people to call are different? |

Read the first three to find out *whether* something changed. Read the last to find out whether anybody would *notice*.

## 8. The fingerprint

We now have four inputs that can be written down exactly. Put them together, and turn them into one short name.

A **hash** function takes any bytes and returns a number of fixed length. The same bytes always give the same hash. Change one letter, and the hash looks completely different. We use SHA-256, which gives 64 hexadecimal characters. Nobody has a practical way to find two different files with the same one.

```python
def fingerprint(config, data_path, lock_path, code=None):
    parts = {"code": code or code_version(), "config": asdict(config),
             "data": file_hash(data_path), "lock": file_hash(lock_path)}
    text = json.dumps(parts, sort_keys=True, separators=(",", ":"))
    return {**parts, "fingerprint": hashlib.sha256(text.encode()).hexdigest()}
```

Three details matter:

- **`sort_keys=True`.** `{"a": 1, "b": 2}` and `{"b": 2, "a": 1}` mean the same but are different text, so they would get different hashes. Sorting gives each meaning one spelling.
- **We keep the parts.** The single hash tells you *that* two runs differ. The parts tell you *which* input differs. Always save both.
- **`code_version` looks for uncommitted work.** The commit alone would lie if you edited a file and did not commit. So the function asks Git for the changes since the last commit, and for new Python files that Git does not know. If there are any, it adds `+changed-` and a hash of them. You can still tell two such runs apart. But you cannot get the code back, because it was never stored. For a model that goes live, refuse to train in this state.

**What the fingerprint promises.** Equal fingerprints mean equal inputs. They do not promise equal predictions, because the machine is not in it. Write the machine next to it (processor, operating system, number of threads), as a note. If we put it inside, a run on your laptop and one on the server could never share a fingerprint, and we could not ask the interesting question: same inputs, other machine, same predictions?

**What it does not know.** If the script reads a second file, or downloads something, or uses today's date, the fingerprint misses it. The list of inputs is only as complete as you are honest. Today's date is the most common one: `pd.Timestamp.now()` inside a feature makes every run unique. Pass the date in as a setting.

## 9. The experiment

The script [`code/repeat_lab.py`](../code/repeat_lab.py) trains a reference model. Then it changes **one suspect at a time**, trains again, and compares the predictions on the validation rows of lesson 10.1.

```bash
python code/repeat_lab.py --toy    # an invented shop, a few seconds
python code/repeat_lab.py          # the real data
```

| Suspect | What you should expect, and what it means if you are wrong |
|---|---|
| Nothing changed | Identical bits. If not, stop here and find the hidden input. Every other row is meaningless until this one is clean |
| Another seed | Nothing, by the argument in section 5. A difference means that randomness enters somewhere you did not know |
| Another seed, with random early stopping | A real difference. Look at `list_changed`: this is how much of the list hung on a random split |
| Training rows in another order | At most rounding. A larger gap means that two splits were nearly equal |
| One thread | The same |
| One week of orders missing | A real difference. Compare `score_change` with `score_change_per_row` |
| Learning rate 0.11 | A real difference. It gives you a feeling for how much a small setting moves the list |

> Run it yourself: `python code/repeat_lab.py`

**How to read it.** Look for the rows where `score_change` is tiny while `list_changed` is not. There the score says "no difference", and the team would call other people. If the reordered rows and the single thread give identical bits, be glad, and do not take it as a law. It holds for this model, this version and this machine. Lesson 5.20 (Faster training: 16-bit and compile) shows a setting where fewer digits are kept, and the effect is easier to see.

**Two machines or two library versions.** Save the predictions in each place, then compare the files:

```bash
python code/repeat_lab.py save here.npz
# on the other machine, or in the other environment:
python code/repeat_lab.py save there.npz
python code/repeat_lab.py compare here.npz there.npz
```

The script first checks that both runs scored the same customers, on the same Mondays, with the same labels. If not, it stops, because the difference is then in the data and not in the model.

**When two real runs disagree,** use the same idea. Compare the parts of the two fingerprints. If several differ, change them back one at a time. Changing all of them at once teaches you nothing.

## 10. Where this breaks

**One lucky seed.** A fixed seed makes a run repeatable. It does not make it typical. Suppose five seeds give log losses of 0.500, 0.504, 0.498, 0.503 and 0.495 (example values). The mean is 0.500, and the standard deviation is 0.0037. A new idea that scores 0.497 with one seed is well inside that spread, so it has shown nothing yet. If your model does depend on a seed, train with several, and compare the averages. And never treat the seed as a setting to tune. Picking the best of 50 seeds is picking luck, as lesson 10.4 shows.

**Perfect repeats can cost speed.** On a GPU, deterministic operations can be slower, and some operations have none. For a large network you may accept small differences and compare the *spread* of scores over a few runs instead. That is fine if you decide it and write it down.

**A lock file grows old.** Frozen versions do not receive security repairs. Upgrade on a fixed rhythm, with a comparison each time, and not only when something forces you.

**The data hash is too strict.** Save the same table with another version of the Parquet writer, and the bytes can differ while every value is the same. The hash then reports a change that nobody can find. Lesson 10.5 deals with this.

**The data may be gone.** The fingerprint tells you that March's model used a certain file. It does not give you the file. That is also lesson 10.5.

## Exercises

**1. By hand.** Continue the generator from section 5: which two numbers follow 5? After how many steps must any generator with this rule repeat itself, at the latest? (Answer: $5 \times 5 + 3 = 28$, remainder 12. $5 \times 12 + 3 = 63$, remainder 15. There are only 16 possible values, and each one decides the next, so it repeats after 16 steps at the latest.)

**2. Three digits.** On the machine with three significant digits, add 1,000, 4, 4 and 4 from left to right, and then with the small ones first. (Answer: 1,004 is stored as 1,000, each time, so the first result is 1,000. The small ones give 12, and 1,012 is stored as 1,010.)

**3. The same score.** One customer buys and one does not. Run A gives the buyer 0.3 and the other one 0.6. Run B gives the buyer 0.96. Which chance must run B give the other one, so that both runs have the same log loss? Who is lowest in each run? (Answer: run A gives $0.3 \times 0.4 = 0.12$ to what happened. Run B needs $0.12/0.96 = 0.125$, so the other one gets 0.875. In run A the buyer is lowest, in run B the other one is. The score is the same, and the call goes to somebody else.)

**4. Find the hidden input.** Add a feature to a copy of the script that uses `pd.Timestamp.now()`. Does the fingerprint notice between two runs? Which row of the experiment can? (Answer: the fingerprint does not. The code is the same text in both runs. The row "nothing changed" can, because it trains twice at different moments. But if the feature is, say, the days from `as_of` to now, both runs differ only by a tiny equal shift in every row, and neither trees nor a scaled logistic regression care about that. So the row may stay clean. Search the code for `now` as well.)

**5. Harder (optional).** Create two environments with different versions of scikit-learn, for example with `uv run --with "scikit-learn==1.8.0"` and one other version. Save the predictions in both and compare. If they differ, read the change log of the newer version and find the reason.

## Check yourself

<details>
<summary>Your colleague gets another score. What do you ask first?</summary>

Whether the same command gives the same bits twice on *one* machine. If not, there is a hidden input. If yes, compare the parts of the two fingerprints.
</details>

<details>
<summary>You set the seed, and the result still changed after you deleted a plot. How?</summary>

The plot took numbers from a shared generator, so all later draws moved up. Give each use its own generator.
</details>

<details>
<summary>Why do we not demand identical bits between two machines?</summary>

Adding the same numbers in another order can change the last digits, and threads, processors and math libraries choose the order. So we use a tolerance that comes from the size of rounding.
</details>

<details>
<summary>Two runs have the same fingerprint and different predictions. What is left?</summary>

Something that is not in the fingerprint: the machine, the number of threads, a file or date that the script reads without telling, or randomness without a seed.
</details>

## Summary

- A run has six inputs: data, code, settings, libraries, chance and machine. Freeze the first five, and write down the sixth.
- A lock file stores the exact versions, and `--locked` refuses to run when it does not fit.
- A seed fixes the stream, not who takes from it. Give each use its own generator, and know where randomness enters.
- The order of a sum changes the last digits. Use a tolerance you can explain, here $10^{-9}$.
- Compare predictions and the list, because equal scores can hide different models.

**Next: [10.4 Tracking Experiments](04-tracking-experiments.md).** You can now repeat any single run. After 60 runs, which one was the good one, and was it good or lucky?

## Further reading

- Python tutorial, [Floating-point arithmetic: issues and limitations](https://docs.python.org/3/tutorial/floatingpoint.html). Why 0.1 is not 0.1, with `math.isclose` and `math.fsum`.
- uv, [Locking and syncing](https://docs.astral.sh/uv/concepts/projects/sync/). The exact meaning of `--locked` and `--frozen`.
- PyTorch, [Reproducibility](https://docs.pytorch.org/docs/2.16/notes/randomness.html). The list of switches for neural networks, and what they cost.
- Dodge et al., [Fine-Tuning Pretrained Language Models: Weight Initializations, Data Orders, and Early Stopping](https://arxiv.org/abs/2002.06305) (2020). The same settings with different seeds, hundreds of times.
