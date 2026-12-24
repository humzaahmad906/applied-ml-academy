# 10.11 A Pipeline That Skips Work

You change one training setting and start the script. It reads the workbook again, builds the features again, and only then begins the one thing you wanted to try. So people take shortcuts: they comment out the slow parts and reuse a file from yesterday. One day that file is from the day before a bug was fixed, and nobody notices.

This lesson builds a small runner that skips work safely. It decides by looking at what goes into each step, not by asking you to remember.

By the end you will be able to:

- cut one long script into steps with declared inputs and outputs
- explain what belongs in a cache key, and what happens when something is missing from it
- work out by hand which steps rerun after a change
- test that a skipped result is the same as a rebuilt one
- write the same pipeline for DVC

**You need:** file hashes from [lesson 10.5](../beginner/05-data-versions.md) (the same bytes always give the same hash, and one changed byte gives another), and the idea of a task graph: each step names the steps it needs, so the order follows by itself. Lesson 3.20 (SQL models you can test) shows it in full. If you start the course here, read [the shop in one page](README.md#the-shop) first. **Time:** about 2 hours with the lab.

The code is [`code/pipeline_lab.py`](../code/pipeline_lab.py). [Project 3](19-project-pipeline.md) builds on it.

## 1. The problem: one script does everything

Our shop model needs four pieces of work. The minutes are example values, chosen to make the sums easy:

| Step | Reads | Writes | Minutes |
|---|---|---|---|
| `load` | the workbook | clean order lines | 1 |
| `features` | order lines | one row per customer and Monday | 6 |
| `train` | the training rows | the model | 10 |
| `report` | the validation rows and the model | the scores | 2 |

One script takes 19 minutes, whatever you change. There are two easy ways to save time, and both fail.

**Skip a step if its output file exists.** The file `rows.parquet` is there, so `features` is skipped. But you fixed a bug in the features this morning. The file is from last night. You now train on rows made by code that no longer exists, and nothing warns you.

**Skip a step if its output is newer than its inputs.** The build tool `make` does this. It is better, but a time is not content. Check out another branch in Git, and the files get today's time though they are old. And a training setting such as `max_iter = 200`, passed on the command line, has no file time at all.

The right question is: **has this exact work been done before?** So we must say what "this exact work" means.

## 2. A step and its key

A step is a function that reads some files and writes one file. If it behaves well, its output depends on only three things:

1. **the code** of the step
2. **the settings** it was given
3. **the contents** of its input files

So we hash the three together. The result is the **cache key**: a short name for this exact work. We store the output under that name:

$$
\text{key} = H(\text{code},\ \text{settings},\ H(\text{input}_1),\ H(\text{input}_2),\ \dots)
$$

Before a step runs, we compute its key and look for a file with that name. If it is there, the work was done before, last night or last month, and we use the file. If not, we run the step.

```python
def cache_key(step, paths):
    parts = {"code": inspect.getsource(step.func), "params": step.params,
             "inputs": [file_hash(p) for p in paths]}
    return hashlib.sha256(json.dumps(parts, sort_keys=True).encode()).hexdigest()[:16]
```

Two details:

- `sort_keys=True` means that `{"seed": 0, "max_iter": 100}` and the same settings in another order give the same key.
- The inputs stay in order. `report(rows, model)` is not the same work as `report(model, rows)`.

Nothing is ever overwritten. A new setting gives a new key and a new file. If you go back to the old setting, the old file is still there and `train` is skipped.

## 3. Which steps rerun? Work it out by hand

The graph is short: `load` feeds `features`, `features` feeds `train` and `report`, and `train` feeds `report`.

**A new training setting.**

- `load`: same code, same workbook. Skipped.
- `features`: same code, same input. Skipped.
- `train`: a setting changed, so the key changed. Runs, 10 minutes.
- `report`: its code is the same, but one input, the model, has new contents. Runs, 2 minutes.

Total: 12 minutes instead of 19.

**A comment in the features code.** The text of the function changed, so its key changed and `features` runs again: 6 minutes. The runner cannot know that a comment does nothing.

What about `train`? It reads the rows. The new rows file has *the same contents* as the old one, byte for byte. So the hash of the input is the same, the key of `train` is the same, and `train` is skipped. `report` too. Total: **6 minutes**.

![Which steps run after a new training setting, and after a comment in the features code](../images/pipeline-what-reruns.svg)

This is called **early cutoff**: the change stops spreading at the first step whose output comes out the same. It works because we hash the *contents* of the input. Suppose we had built the key of `train` from the *key* of `features`. Then a new key at the top gives new keys all the way down, and the comment costs 6 + 10 + 2 = 18 minutes.

The price of early cutoff is a condition. The same work must write the same bytes. If `features` puts the current time in its file, or writes customers in a random order, every rerun looks like a change, and everything after it runs.

### How much does it save in a week?

Do not expect too much. Say a week has ten training changes, three real features changes and one new workbook. With one script that is 14 × 19 = 266 minutes. With the pipeline:

$$
10 \times 12 + 3 \times 18 + 1 \times 19 = 120 + 54 + 19 = 193
$$

We save 73 minutes, about a quarter. The reason is simple: skipping saves only what comes **before** the change. A training change saves `load` and `features`, 7 minutes. A features change saves only `load`, 1 minute.

So put slow, stable work early, and the things you change often late.

The larger gain is not in the sum: nobody trains on yesterday's rows by mistake any more.

## 4. Build the runner

A step is a small record. Its inputs are file paths, or names of other steps:

```python
@dataclass
class Step:
    name: str
    func: callable       # func(*input_paths, out_path, **params) writes one file
    inputs: list
    params: dict = field(default_factory=dict)
```

And this is the runner:

```python
def run(steps, folder="cache"):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    by_name = {s.name: s for s in steps}
    if len(by_name) < len(steps):
        raise ValueError("two steps have the same name")
    graph = {s.name: [i for i in s.inputs if i in by_name] for s in steps}
    result = {}
    for name in TopologicalSorter(graph).static_order():
        step = by_name[name]
        paths = [result[i]["path"] if i in by_name else str(i) for i in step.inputs]
        out = folder / f"{name}-{cache_key(step, paths)}"
        cached = out.exists()
        if not cached:
            part = folder / f"{out.name}.{os.getpid()}.part"
            step.func(*paths, str(part), **step.params)
            if not part.exists():
                raise RuntimeError(f"step {name} did not write the path it was given")
            os.replace(part, out)
        result[name] = {"path": str(out), "cached": cached}
    return result
```

**The order.** Lessons 3.20 and 3.23 sorted a graph by hand. Python has this built in: [`graphlib.TopologicalSorter`](https://docs.python.org/3/library/graphlib.html) takes a dictionary from each name to the names it needs. If two steps wait for each other, it raises `CycleError`. You can list the steps in any order.

**We cannot compute all keys at the start.** The key of `train` needs the contents of the rows, and they do not exist until `features` has run. So the loop goes step by step: find the key, run or skip, go on.

**The step does not choose its own file name.** It gets a path and writes there. The runner passes a temporary name and renames the file when the step has finished. Without this, a step that dies halfway leaves half a file under the final name. The next run finds it and says "done before". [Lesson 10.12](12-when-a-run-fails-halfway.md) is about that problem.

**A failed run keeps its good work.** If `report` crashes, the rows and the model are already in the cache. Fix the bug, start again, and only `report` runs.

## 5. The shop pipeline

Now the four real steps. They are thin, because [`shop_lab.py`](../code/shop_lab.py) from lesson 10.1 does the work:

```python
def features(orders, code, out):
    orders = pd.read_parquet(orders)
    parts = [make_rows(orders, split).assign(split=split) for split in ("train", "valid")]
    pd.concat(parts, ignore_index=True).to_parquet(out)

def train(rows, code, out, kind, seed, **settings):
    rows = pd.read_parquet(rows)
    joblib.dump(train_model(rows[rows["split"] == "train"], kind=kind, seed=seed, **settings), out)
```

Neither function uses its parameter `code`. Here is why.

`inspect.getsource(features)` returns the lines of that one function and nothing more. The real work is in `make_rows`, in another file. Suppose you fix a bug in how `make_rows` counts returns. The text of `features` is still the same. The key is the same. The step is skipped, and you keep the rows with the bug in them.

So we make the other file an **input**:

```python
code = str(Path(__file__).with_name("shop_lab.py"))
return [Step("load", load, [workbook, code]),
        Step("features", features, ["load", code]),
        Step("train", train, ["features", code], settings),
        Step("report", report, ["features", "train", code])]
```

Now the contents of `shop_lab.py` are in every key. The function receives the path and ignores it.

This is coarse. Change one line of the report code in `shop_lab.py`, and all four steps run, though three did not need it. We accept that. Compare the two ways to be wrong:

| The key is... | What happens | What it costs |
|---|---|---|
| too wide | a step runs without need | some minutes |
| too narrow | a step is skipped though its result changed | a wrong model, and no message |

The two mistakes are not equally bad. **When in doubt, put it in the key.** If the minutes begin to hurt, split the shared file into smaller ones.

The library versions belong here as well. A new scikit-learn can train another model from the same code. Add the lock file from [lesson 10.3](../beginner/03-the-same-result-twice.md) as one more input.

The test weeks are not in this pipeline at all. Printing the test score on every change invites you to tune on it.

## 6. Does it skip the right things? The lab

A cache that is wrong is worse than no cache. So we need a test, and there is a very good one: **build everything again in an empty folder and compare.** If each file is the same, the skipping was right. If a file differs, something the step depends on is missing from its key.

```python
def differs_from_fresh(steps, result):
    with tempfile.TemporaryDirectory() as empty:
        clean = run(steps, empty)
        return [n for n in result if file_hash(result[n]["path"]) != file_hash(clean[n]["path"])]
```

The first part of the lab uses four lines of toy orders. It makes one change after another in the same cache folder. After each one it prints which steps ran and which files differ from a fresh build.

> Run it yourself: `python code/pipeline_lab.py demo`

Before you look, write down your own answer for each line, with the rules of section 3:

- **Training setting, then back to the old one.** The second change should cost nothing. If you expected `train` to run again, remember that nothing was overwritten.
- **Comment in the features code, and blank lines in the raw file.** Both test early cutoff, at two different steps. The toy `load` drops blank lines and sorts the rest.
- **One new order.** It must go all the way through.
- **The hidden file changes.** This is the trap. Look at the last column, not at the list of steps.

The hidden file is a mistake that people really make. The step takes the *path* of a file as a setting:

```python
def toy_features_rate(orders, out, rate_file):
    rate = int(Path(rate_file).read_text())
```

The path is in the key. What the file *says* is not. Change the rate from 1 to 100 and the key stays as it was. The rule: **a path never goes into the settings. It goes into the inputs.**

The second part is the real pipeline:

> Run it yourself: `python code/pipeline_lab.py shop`, then the same command again, then `python code/pipeline_lab.py shop --max-iter 200`, and last `python code/pipeline_lab.py shop --fresh`

How to read it:

- The second command should skip all four steps. If one runs, something in its key moves by itself. Look for a date or a random order.
- The third should run `train` and `report` only.
- `--fresh` names the files that differ. If only the model differs and its predictions are the same, the bytes are not stable but the work is. [Lesson 10.3](../beginner/03-the-same-result-twice.md) says what to compare then. If the rows differ, stop and find out why before you trust anything else.

A clean result covers only the changes you tried. So also rebuild everything from nothing on a schedule, for example once a week, and compare.

## 7. Where it breaks

**The clock inside a step.** A step that computes "days since the last order, counted from today" with `now()` gives another answer each day. The key does not move, because today's date is in neither the code nor the settings nor the inputs. So the first answer is kept for ever. The date must be a setting: `params={"as_of": "2011-05-02"}`. Then Monday has its own key.

**A cache inside a cache.** `load_orders` in `shop_lab.py` keeps a Parquet copy next to the workbook, because reading Excel is slow. It uses the copy when it is newer than the workbook: the file-time rule from section 1. Now fix a bug in the code that cleans the sheets. Our runner sees new code and runs `load`. But `load` calls `load_orders`, which finds its old copy and returns lines made by the old code. Even `--fresh` would be fooled. That is why our `load` step first copies the workbook to an empty folder:

```python
def load(workbook, code, out):
    with tempfile.TemporaryDirectory() as empty:
        load_orders(shutil.copy(workbook, empty)).to_parquet(out)
```

If two layers remember, the inner one can lie to the outer one. Downloads that a library keeps in your home folder do the same.

**Reading "the latest" from outside.** A step that queries a database has an input we cannot hash. Make the export its own step or its own job, store it with a date, and let the pipeline start from the stored file. That is the snapshot of [lesson 10.5](../beginner/05-data-versions.md).

**Side effects.** Sending the call list to the team writes no useful file. In a cached step, the second run sends nothing, even when you wanted it to. Forced to run, it sends the list twice. Keep sending out of the pipeline.

**The cache hides randomness.** A training step without a fixed seed gives a different model each time, but you never see that, because it runs once and is then skipped. The fresh build shows it.

**The cache grows.** Every setting you ever tried leaves a model behind. Deleting the whole folder is always safe, because everything in it can be made again. It only costs time. This is true only if the raw data is *not* in there. Never let the cache be the only home of anything.

## 8. The tool: DVC

[Lesson 10.5](../beginner/05-data-versions.md) uses DVC for data versions (`uv pip install dvc`). It also runs pipelines. The four steps go in a file called `dvc.yaml`, where they are called **stages**:

```yaml
stages:
  load:
    cmd: python code/pipeline_lab.py step load data/online_retail_II.xlsx code/shop_lab.py work/orders.parquet
    deps: [data/online_retail_II.xlsx, code/shop_lab.py, code/pipeline_lab.py]
    outs: [work/orders.parquet]
  features:
    cmd: python code/pipeline_lab.py step features work/orders.parquet code/shop_lab.py work/rows.parquet
    deps: [work/orders.parquet, code/shop_lab.py, code/pipeline_lab.py]
    outs: [work/rows.parquet]
  train:
    cmd: python code/pipeline_lab.py step train work/rows.parquet code/shop_lab.py work/model.joblib
    deps: [work/rows.parquet, code/shop_lab.py, code/pipeline_lab.py]
    params:
      - params.json: [train.kind, train.seed, train.max_iter]
    outs: [work/model.joblib]
  report:
    cmd: python code/pipeline_lab.py step report work/rows.parquet work/model.joblib code/shop_lab.py work/report.json
    deps: [work/rows.parquet, work/model.joblib, code/shop_lab.py, code/pipeline_lab.py]
    outs: [work/report.json]
```

The settings are in `params.json`:

```json
{"train": {"kind": "boosting", "seed": 0, "max_iter": 100}}
```

Both files go into the course folder.

> Run it yourself: `mkdir -p work && dvc repro`, in the course folder, after `dvc init --subdir` (the course folder is not the top of its Git repository)

These facts come from the DVC pages on [`dvc repro`](https://doc.dvc.org/command-reference/repro) and [`dvc.yaml`](https://doc.dvc.org/user-guide/project-structure/dvcyaml-files), read on 23 December 2026:

- `deps`, `params` and `outs` are our inputs, settings and output. DVC writes their hashes to a file called `dvc.lock`. Commit it to Git. Then a commit says not only which code you had, but which data and model belonged to it.
- `params` can name single values in a YAML, JSON, TOML or Python file. A change to another value in that file does not touch the stage.
- Early cutoff is the default. There is an option, `--force-downstream`, for people who do *not* want it.
- Every finished run is remembered with its result, in the [run cache](https://doc.dvc.org/user-guide/pipelines/run-cache). Go back to an old setting, and the old model is restored.
- The outputs of a stage are deleted before the stage runs. So while `dvc repro` works, `work/model.joblib` may be missing. Do not let a live service read from that folder.

The big difference is the code. DVC never looks inside a command. It knows only the files you list. We listed `pipeline_lab.py` for each stage, so a comment in `report` reruns all four commands. Our runner looks at one function and would rerun one. To get the finer rule in DVC, put each step in its own script.

DVC has our blind spot too: forget `shop_lab.py` in `deps`, and a fix there reruns nothing.

### Which one should you use?

- **One script** is right while it runs in a minute or two. Keep it a script.
- **DVC** fits a project with a few steps, one repository and results you want to tie to a commit. It has no clock and no retries.
- **A scheduler** such as Prefect or Airflow starts things on time, tries again and shows who failed. That is [lesson 10.12](12-when-a-run-fails-halfway.md). Be careful with its caching. In Prefect, for example, the default key is built from the task's inputs, its code and *the id of the current run*, so results are not shared between runs unless you choose another policy ([Prefect: caching](https://www.prefect.io/docs/v3/concepts/caching), read on 23 December 2026). And if a task takes a path as text, the input is the text of the path. That is our hidden file again.

Our small runner is for learning and for the projects of this course. It has no parallel steps, no shared cache and no clean-up.

## Exercises

**1. By hand.** Use the minutes of section 1. How many minutes does each change cost? (a) You change how `report` rounds its numbers. (b) The workbook gets one new line without a customer, and `features` ignores such lines. (c) You add a new feature.

*Answer:* (a) 2. (b) `load` runs because the workbook changed, and `features` runs because the order lines changed. The rows come out the same, so it stops there: 1 + 6 = 7. (c) 6 + 10 + 2 = 18.

**2. Find the hole.** Which of these can give a wrong skip in our runner? (a) `params={"seed": 0}`. (b) `params={"weights": "weights.csv"}`. (c) A function that reads `os.environ["REGION"]`. (d) A function that calls a helper in the same file.

*Answer:* b, c and d. For b, the content of the file is not in the key. For c, the variable is not. For d, `getsource` returns the step only, not the helper beside it.

**3. A quiet report.** In the last line of the toy lab, all totals are multiplied by 100. Look at `toy_train` and `toy_report`. Why can the final list of customers be right although the features are wrong? What does that say about a test that compares only the last file?

*Answer:* the cut is a share of the average, so it is multiplied by 100 as well, and the same customers fall below it. A test on the last file alone would pass. Compare every step, as `differs_from_fresh` does.

**4. Harder: why did this run?** Save the three parts of the key in a small JSON file beside each result. Then write `why(name, folder)`, which compares the two newest records of a step and says which part changed: the code, a setting, or the second input. Try it on a change in `shop_lab.py`.

*Hint:* save the record before the rename of the result. Otherwise a crash between the two leaves a result with no record.

## Check yourself

<details>
<summary>What are the three parts of a cache key, and why is the output file's date not one of them?</summary>

The step's code, its settings, and the contents of its inputs. A date says when a file was written, not what is in it. It changes when nothing changed, and can stay old when something did.
</details>

<details>
<summary>You add a comment to the features code. Why is training skipped?</summary>

The features step runs again and writes the same bytes. The key of the training step uses the contents of that file, so it does not change.
</details>

<details>
<summary>Your key is too wide. Your colleague's is too narrow. Who has the bigger problem?</summary>

Your colleague. You lose some minutes. They get an old result with no warning.
</details>

<details>
<summary>How do you test a cache?</summary>

Build everything in an empty folder and compare every file with the cached one. Do it again on a schedule, because new hidden inputs arrive with new code.
</details>

## Summary

- Name each result after the work that made it: code, settings and input contents.
- Hash contents, not times and not the keys of earlier steps. Then a change stops where the output stays the same.
- Skipping saves what comes before the change. Put slow, stable work early.
- Anything a step reads without saying so can give a silent wrong skip. Helpers, clocks, paths in settings and inner caches are the usual ones.
- A key that is too wide costs minutes. One that is too narrow costs trust.
- The test of a cache is a fresh build.

**Next: [10.12 When a Run Fails Halfway](12-when-a-run-fails-halfway.md).** The pipeline can now skip what is done. Next it dies in the middle of writing the call list, somebody starts it again, and some customers get two calls.

## Further reading

- Mokhov, Mitchell and Peyton Jones, [*Build Systems à la Carte*](https://simon.peytonjones.org/build-systems-a-la-carte/) (2018). Compares make, Excel, Bazel and others by how they order work and decide what to skip. Explains early cutoff.
- [DVC: running pipelines](https://doc.dvc.org/user-guide/pipelines/running-pipelines). More on `dvc repro`.
