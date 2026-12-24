# 10.7 Project 1: A Model Anyone Can Rebuild

In August somebody trains the model that decides which customers get a phone call. In November a customer complains, and a manager asks how the model was made. The person who trained it has left. There is a file called `model.joblib`, a notebook with cells run in an unknown order, and an Excel file that has been replaced since.

The model still works. But nobody can make it again, so nobody can safely change it.

In this project you train the shop model with one command. Then a second person gets **only the run id**, rebuilds the model without asking you anything, and proves that it is the same one.

**You need:** lessons [10.1](01-a-notebook-is-not-a-product.md) to [10.6](06-data-checks.md). **Time:** about half a day, plus an hour for the second person.

The code is [`code/project_rebuild/rebuild.py`](../code/project_rebuild/rebuild.py). It was tried on an invented shop only, never on the real workbook, so this lesson reports no results.

## The task

**In:** the raw Online Retail II workbook from lesson 10.1, a file with settings, and a lock file with the package versions.

**Out:** one tracked run. From its id alone, another person can find the data, the code, the settings and the packages, train again, and compare.

The path: the raw file goes into the data store and gets a key, a fresh copy comes back out and is checked, the model is trained, its predictions on the test rows are stored, and one run file records all of it.

## The starting point

| Function | From | Job here |
|---|---|---|
| `load_orders`, `make_rows`, `train_model`, `predict`, `baseline` | [10.1](01-a-notebook-is-not-a-product.md) | from the workbook to a scored model |
| the fingerprint idea | [10.3](03-the-same-result-twice.md) | one short name for everything that decides the model |
| `log_run`, `load_runs` | [10.4](04-tracking-experiments.md) | write the run down and find it again |
| `put`, `get` | [10.5](05-data-versions.md) | store a file under the hash of its content |
| `check_orders` | [10.6](06-data-checks.md) | refuse a broken delivery |

Put the workbook at `data/online_retail_II.xlsx` in the course folder, as in lesson 10.1. Then create the lock file:

```bash
cd code/project_rebuild
uv lock
git add config.json pyproject.toml uv.lock
git commit -m "Lock the environment for the rebuild project"
```

This project has an environment of its own, so it uses `uv run` and not the one of the course.

`pyproject.toml` says which packages we want. `uv.lock` says which exact versions we got. We start every command with `uv run --locked`, which stops with an error if the two files no longer agree. Plain `uv run` would quietly update the lock file instead ([uv documentation](https://docs.astral.sh/uv/concepts/projects/sync/), read 23 December 2026).

## Step 1: Write the pass mark first

Decide now what would prove "anyone can rebuild it" wrong.

| Part | Mark |
|---|---|
| Same model | every prediction on the test rows is equal within $10^{-9}$, on the same machine |
| Same rows | the same customers and dates, in the same order |
| Sensitive | a change in the code, the settings, the data or the lock file changes the fingerprint |
| Not nervous | when nothing changed, the fingerprint does not change |
| Guarded | a file with a planted fault is refused before any training |
| Handed over | the second person asked you no question |

### Why not compare the score?

It is tempting to say "the log loss is the same, so it is the same model". Here is a tiny case where that fails. Two customers both bought again, so both labels are 1:

| | Model A | Model B |
|---|---|---|
| Customer 1 | 0.9 | 0.6 |
| Customer 2 | 0.6 | 0.9 |

The log loss of each model is

$$
-\frac{\ln 0.9 + \ln 0.6}{2} = \frac{0.105 + 0.511}{2} = 0.308
$$

The scores are identical. But the team calls the customer with the *lowest* chance: customer 2 for model A, customer 1 for model B. An average hides who got what. So we compare row by row and report the **largest** difference.

### Why not compare the model file?

A saved model holds more than the numbers that make predictions. A library version written inside can change its bytes while every prediction stays the same. The file hash answers "is this the same file?". We need "does it make the same decisions?".

### Why a tolerance?

Lesson 10.3 showed that adding the same numbers in another order can change the last digit. Several threads may add in a different order each time. A tolerance of $10^{-9}$ is far above that kind of rounding and far below any difference that matters to a phone list. If you have to raise it to $10^{-3}$, you have found a real difference.

Notice that we compare test **predictions**, but `train` prints no test **score**. Looking at predictions without labels tells you nothing about how good the model is, so the frozen test set stays unopened.

## Step 2: Say what decides the model

Four things decide the predictions: our code, the settings, the data and the installed packages. Each gets its own hash, and the fingerprint is the hash of the four together.

```python
def parts(code_files, config, data_key, lock):
    code = {f.name: sha(f.read_bytes()) for f in code_files}
    return {"code": sha(json.dumps(code, sort_keys=True).encode()),
            "config": sha(json.dumps(config, sort_keys=True).encode()),
            "data": data_key,
            "lock": sha(Path(lock).read_bytes())}
```

We store the four hashes as well as the fingerprint. The fingerprint says that something is different. The parts say **which** thing.

`sort_keys=True` matters. The settings `{"kind": ..., "seed": ...}` and `{"seed": ..., "kind": ...}` mean the same thing. Without sorting they would get two different hashes, and the alarm would ring for nothing.

### Which files count as code?

`rebuild.py` imports `shop_lab.py`, which computes the features. If someone changes `spend_90d` there, `rebuild.py` itself does not change. So hashing one script is not enough, and a hand-written list gets out of date. The script asks Python which files it has loaded:

```python
def own_code():
    files = {Path(m.__file__).resolve() for m in list(sys.modules.values()) if getattr(m, "__file__", None)}
    return sorted(f for f in files if f.suffix == ".py" and f.is_relative_to(CODE) and ".venv" not in f.parts)
```

`sys.modules` lists every module that this process has imported. We keep those inside our own `code/` folder. The installed packages are covered by the lock file.

This hashes text, not meaning. Fix a typo in a comment and the fingerprint changes, although the model would be the same. That is the safe side to be wrong on.

### The hash is not the address

A hash can tell you that you have the right code. It cannot **give** you the code. So the run keeps two things:

- the **commit**: where to find the files
- the **code hash**: whether what you have now is what was used

Why not put the commit itself in the fingerprint? In this project the run file itself gets committed *after* the training. That makes a new commit, although no line of code changed. The code hash stays the same, so the rebuild also works from the newer commit.

The commit is worthless if you trained with edits that you never committed. So the script refuses to train while any of the hashed files has changes:

```python
dirty = git("status", "--porcelain", "--untracked-files=all", "--", *names)
```

## Step 3: Train from the store, never from the original

```bash
uv run --locked python rebuild.py train --why "first full run"
```

First, `train` puts the raw workbook in the store. Then it takes a copy **back out** and trains on that copy. This detour has two reasons.

**The key must describe the bytes that were used.** Suppose we read the original and then stored it. If somebody saved the workbook between those two moments, the key would belong to another file.

**An old copy may be lying next to the file.** Reading Excel is slow, so `load_orders` saves a Parquet copy and uses it next time. That copy was made by the code of that day. If you have changed `load_orders` since, the copy is out of date and nothing tells you. So the script deletes any old copy and reads the workbook again.

A broken file gets a key as well, so being in the store does not mean being approved. **Approval is the run.** Only data that passed the checks has one.

### The checks

`check_newest` takes the last four weeks that can reach a feature in this project: 4 to 31 July 2011. The last test snapshot is Monday 1 August, and it sees only lines from before that day. The year before those four weeks is the reference, which tells `check_orders` what is usual.

Try the three planted faults from lesson 10.6. Each one spoils the last week only:

```bash
uv run --locked python rebuild.py train --why "test" --fault pence
uv run --locked python rebuild.py train --why "test" --fault no_customer
uv run --locked python rebuild.py train --why "test" --fault late_day
```

Each command must stop with a sentence that names the problem, and the `runs/` folder must not grow. If a fault slips through, the script says `the checks MISSED the fault` and still does not train. Then your work is in `data_checks_lab.py`, not here.

The normal run must pass the same checks. If it is refused, do not loosen a limit at once. Read the sentence, look at those lines, and decide whether the data is odd or the rule is wrong.

### What the run file holds

| Field | Why the second person needs it |
|---|---|
| all settings | to train with the same ones |
| data key | to fetch the same file |
| commit | to fetch the same code |
| four hashes and the fingerprint | to check that they really have it |
| key of the stored predictions | to compare with |
| machine, system and Python version | to explain a small difference |
| validation log loss, model and baseline | to see whether the model was worth making |
| `why` | to understand it in November |

`--why` is required. A machine can collect the other fields, but not the reason, and that is the first thing people forget.

If the model does not beat the recency baseline on the validation rows, you have a repeatable model that nobody should use. Write that in the report. This project tests whether a result can be made again, not whether it is good.

Commit the run file, so that others can find it:

```bash
git add -f runs
git commit -m "Track the first full run"
```

`-f` is needed because this repository ignores folders with the name `runs`.

The data store does **not** go into Git. It holds the workbook, and lesson 10.5 explained why large files do not belong there. Share the folder in another way: a shared drive, or a disk you hand over.

## Step 4: Hand it over

Find a second person. If you have nobody, play the part yourself, in a new folder and on another day. Give them the repository, the shared store and runs folders, and the run id. Then stay quiet.

They do this from `code/project_rebuild`:

```bash
uv run --locked python rebuild.py --store /shared/store --runs /shared/runs rebuild RUN_ID
```

The script does these steps in this order:

1. **Find the run** and take the settings from it. The local `config.json` is ignored, because it may have changed since.
2. **Compare the code and the lock file** with the hashes in the run. If one differs, stop before training, name it, and print the commit to fetch.
3. **Restore the data** by its key. `get` checks the hash, so a damaged store is noticed here.
4. **Check, build the rows and train**, with the same function that `train` used.
5. **Compare** every prediction with the stored ones.

If step 2 stops them, the message gives them a `git worktree add` command. That puts the old commit in a new folder. They go to `10-mlops/code/project_rebuild` in that folder and give the same command. `uv run --locked` installs the packages from the old lock file.

Note that `rebuild` trains a **new** model. It never opens the saved `model.joblib`. Loading a pickled model runs whatever code is inside it, which lesson [10.17](../intermediate/17-the-registry.md) treats in full, and comparing a file with itself would prove nothing.

### How to read the outcome

| What you see | What it means | What to do |
|---|---|---|
| `REBUILT` | all predictions agree within the tolerance | fill in the report |
| stops on `code` or `lock` | they have other files than you had | fetch the commit in the message |
| `the rows differ` | the data path changed, before any training | look at `load_orders` and `make_rows`, not at the model |
| a tiny difference, just above $10^{-9}$ | probably threads or another processor | the test below |
| a large difference with four equal hashes | an input that the fingerprint does not see | the most useful result: go and find it |

**The thread test.** Train once and rebuild once with a single thread, by putting `OMP_NUM_THREADS=1` in front of both commands. If the difference disappears, adding in another order was the cause. If it stays, look for something else. The boosting model uses OpenMP threads, and this variable limits them ([scikit-learn documentation](https://scikit-learn.org/stable/computing/parallelism.html), read 23 December 2026).

**Another machine.** The pass mark says "on the same machine" on purpose, because another processor may round differently. Rebuild there as well, and write down the largest difference. That is information, not a failure.

## Step 5: Test the fingerprint

```bash
uv run --locked python rebuild.py probe
```

`probe` works on toy files. It changes one part at a time and checks that the fingerprint moves for the code, a setting, the data and the lock file. It also checks two cases where it must **not** move: when nothing changed, and when the settings are only written in another order.

Now do it by hand on the real run. Make each change of the table in `report.md`, run `rebuild`, read the message, and undo the change. The seed is a special case: `rebuild` ignores the local `config.json`, so it must still succeed, while a new `train` gets a new fingerprint. For the data file, change one byte in a **copy** of the store. The refusal should come from `get`.

## Step 6: Write the report

Fill in the blank form [`report.md`](../code/project_rebuild/report.md). Every question that the second person had to ask is a missing line in your README or run file, so fix the file too. Keep the number of minutes to the verdict: you need it again in lesson [10.28](../intermediate/28-incidents.md), when a model has to be restored under pressure.

## Where it breaks

- **Inputs that nobody hashed.** The fingerprint covers what we listed. An environment variable, today's date, or a file that a function opens on its own are all invisible to it. If the four hashes match and the model does not, one of these is the usual suspect.
- **The lock file is a wish, not a photo.** It says what *should* be installed. If someone runs `pip install` by hand inside the environment, the lock file does not change. Always start with `uv run --locked`.
- **Packages can disappear.** The lock file holds names and hashes, not the packages. If a version is removed from the index, you cannot install it. For models that must live for years, keep a copy of the packages or a container image.
- **People made the label.** Ours follows from the orders. If people decide it, their label table and the version of their guide (lesson [10.15](../intermediate/15-labels.md)) are inputs too, and need a hash.
- **Someone cleans the store.** Without its data, a run cannot be rebuilt. Before you delete a key, search the run files for it.
- **A customer asks to be forgotten.** Then you may have to delete data that a run needs, and that run can no longer be rebuilt. Lesson 10.5 discusses it.
- **We check only the newest four weeks.** Older weeks go in unchecked. Idea 1 below looks at this.

## Go further

1. **Check the older weeks too.** Move the four-week batch back in time, one week per step, as far as the reference allows. How many ordinary batches are refused? Which ones would you expect to be odd in a shop?
2. **Hide an input.** Add a line to `build` that reads an environment variable and drops some training rows if it is set. Commit it. Train with the variable set and rebuild without it. What does each part of the script say?

<details>
<summary>What to expect</summary>

1. Look first at the days around Christmas and New Year, when a shop may be closed. The reference holds at most one earlier Christmas, so it can hardly know what is usual there. That is a limit of the reference, not proof of bad data.
2. All four hashes match, because the variable is in none of them. Training runs to the end, and only the comparison of predictions can catch it. This is why the pass mark needs both a fingerprint and a comparison.
</details>

## Check yourself

<details>
<summary>Two runs have the same validation log loss to ten digits. Are they the same model?</summary>

Not necessarily. A score is an average over rows, so different predictions can give the same score. Compare the predictions row by row.
</details>

<details>
<summary>Why keep both a commit and a hash of the code?</summary>

The commit tells you where to get the files. The hash tells you whether the files you have are the ones that were used. A commit alone says nothing about edits that were never committed.
</details>

## Summary

- A model can be rebuilt when its data, code, settings and packages can all be found and checked.
- The fingerprint says whether something changed. Its four parts say what.
- Compare predictions row by row. Equal scores and different file hashes prove little.
- The real test is another person who has only the run id and no chance to ask you.

**Next: [10.8 Run It Every Monday](08-run-it-every-monday.md).** Anyone can now make your model again. But no customer has been called yet. Next the list has to be there every Monday, also when you are on holiday.
