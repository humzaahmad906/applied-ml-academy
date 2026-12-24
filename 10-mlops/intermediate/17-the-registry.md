# 10.17 The Registry

A customer complains: "Why did you call me last Monday?" You look for the model that made the list. On the server there is a file called `model.joblib`. It was overwritten on Wednesday. Nobody knows what was in it on Monday.

Now the account team says the new list is bad and wants the old model back. The old model was in the same file.

One file name had two jobs: to *be* a model, and to say *which* model is live. We take those jobs apart. Models are stored once and never change. A small name, called an **alias**, points at the live one. All moves of that name are written down.

By the end you will be able to:

- say what must be stored next to a model so that it can be used in a year
- build a registry with versions, aliases, a history and an undo
- answer "which version was live on this date?"
- explain why loading a model file can run somebody else's code, and what a hash does and does not prove

**You need:** content hashes from [lesson 10.5](../beginner/05-data-versions.md), and the gate from [lesson 10.16](16-the-model-gate.md). **Time:** about 2 hours with the lab.

The code is in [`code/registry_lab.py`](../code/registry_lab.py). It has been tried on toy files.

## 1. What is a model, apart from the file?

Suppose you find the right file, a year later. Can you use it? Try to answer these questions from a `.joblib` file alone:

- Which columns does it want, in which order, in pounds or in pence?
- Which code computed `spend_90d`? Did it subtract returns?
- With which version of scikit-learn was it trained?
- On which data?

The file cannot tell you all of this. So we store a **package**: the model file and a record.

| Part of the record | Why you need it |
|---|---|
| Code version (a commit) | rebuild the features in the same way |
| Data key ([lesson 10.5](../beginner/05-data-versions.md)) | train it again, or find out if a bad week is inside |
| Input schema: names, types, typical values | refuse wrong input before it becomes a wrong prediction |
| Environment: Python and package versions | load the file at all |
| Scores and the reasons from the gate | know why it was allowed |

The environment deserves a word. A scikit-learn file holds the inner state of Python objects. Another version of the library may arrange that state differently. The scikit-learn documentation says that loading a file with a different version [may work, but is entirely unsupported](https://scikit-learn.org/stable/model_persistence.html). An error would be the lucky case. The unlucky one is a model that loads and answers differently.

### Typical values catch what types cannot

Look at the schema again. The type of `spend_90d` is the same in pounds and in pence. So our record also keeps three numbers per feature, from the training rows: the median and the 1st and 99th percentiles.

```python
schema[name] = {"dtype": str(rows[name].dtype), "missing": float(column.isna().mean()),
                "p01": float(column.quantile(0.01)), "median": float(column.median()),
                "p99": float(column.quantile(0.99))}
```

Say the stored median is 300, and today's batch has a median of 30,000. (Both are example values.) The type is right, and the model will answer happily. The ratio of 100 tells you that somebody changed the unit. This is the fault that could slip past the score in lesson 10.16.

## 2. Two rules

**Rule 1: a version never changes.** Each model that we add gets the next number: 1, 2, 3. Its folder is written once. If you find a mistake in version 7, you make version 8.

Why so strict? Because everything else points at the number. The prediction log says "version 7 said 0.31". If version 7 can change, the log means nothing.

**Rule 2: aliases move.** The live service does not ask for version 7. It asks for `champion`. To release a model, you move the alias. The service needs no new code.

| Name | Meaning |
|---|---|
| `champion` | makes the real list |
| `challenger` | passed the gate, and is being compared with the champion |

You may also find **stages** in older guides: a model is "Staging" or "Production". That mixes up two things. A stage is a label *on the model*, from a fixed list, and nothing keeps two models from both saying "Production". An alias is a pointer *to* a model, so it can only point at one.

## 3. The way back: first try

Moving forward is easy: `champion` goes from 1 to 2. How do we go back? A common answer is a second alias, `previous`. When you release, copy the current version to `previous`, then move `champion`. To undo, swap the two.

Follow it by hand. We release versions 1, 2 and 3. Versions 2 and 3 both turn out to be bad.

| Step | `champion` | `previous` |
|---|---|---|
| release 1 | 1 | none |
| release 2 | 2 | 1 |
| release 3 | 3 | 2 |
| undo | 2 | 3 |
| undo again | **3** | 2 |

The second undo puts version 3, the bad one, back in front of customers. Two aliases remember only one step, so the swap goes back and forth between two bad models. And you only undo twice on a day when things are already going wrong.

There is a second fault. A release makes **two** writes: `previous`, then `champion`. If the program dies between them while releasing version 3, `previous` and `champion` both say 2. The way back to version 1 is gone, and nothing looks broken until you need it.

## 4. The way back: write down the moves

The repair is to store less. We do not store where the alias points. We store **what happened**, and work out the rest.

The history is a list of moves that only grows. Each move has a number, a time, an alias, an action, a version, and two fields that people like to skip: *who* and *why*.

To find the champion, we replay the moves on a stack, like a pile of plates:

- `point` puts a version on top
- `undo` takes the top one off
- the champion is whatever is on top now

Our example has five moves, one of them an undo:

| Move | Time | Action | Stack afterwards | Champion |
|---|---|---|---|---|
| 1 | 5 Sept, 08:00 | point to 1 | 1 | 1 |
| 2 | 19 Sept, 08:00 | point to 2 | 1, 2 | 2 |
| 3 | 3 Oct, 08:00 | point to 3 | 1, 2, 3 | 3 |
| 4 | 5 Oct, 11:30 | undo | 1, 2 | 2 |
| 5 | 24 Oct, 08:00 | point to 4 | 1, 2, 4 | 4 |

**Who was champion on 4 October?** Replay only the moves up to that moment: 1, 2 and 3. The answer is 3. On 10 October it is 2.

**What if we undo now?** The top, 4, goes, and we are back at 2. Not at 3, although 3 was released just before 4. Version 3 was taken off for a reason, and the stack remembers that. One more undo gives 1. We never land on a version that somebody has already rejected.

![Four model versions that never change, and the alias champion that points at version 4. A list of five moves, one of them an undo, says how it got there. The Monday job asks for the alias once.](../images/versions-and-alias.svg)

Only the yellow label moves: the versions and the history stay as they are.

The undo itself is a new line in the history. Nothing is erased. So the history can also answer "why did we leave version 3?".

### What this does not answer

The history says which model was *live* on a Monday. It does not say which model *made the list*. The job may have started late, or run again on Tuesday. So the scoring job must read the alias **once**, at its start, and write the version number into every line of the list. The alias is for finding a model. The number is for remembering it.

"Once" matters. If the job resolves `champion` at the start and again halfway, someone can move it in between, and half of the list comes from another model.

## 5. Build it

Adding a version copies the model and writes its record. Two things can go wrong: the program dies halfway, or two people add at the same time.

```python
def add(self, model_path, record):
    model_path = Path(model_path)
    draft = Path(tempfile.mkdtemp(prefix="draft-", dir=self.folder))
    try:
        target = draft / ("model" + model_path.suffix)
        shutil.copyfile(model_path, target)
        full = {**record, "file": target.name, "sha256": sha256(target), "added": self.now()}
        while True:
            version = max(self._numbers(self.versions), default=0) + 1
            full["version"] = version
            (draft / "record.json").write_text(json.dumps(full, indent=2, default=str))
            try:
                os.rename(draft, self.versions / str(version))   # all or nothing
                return version
            except OSError:                    # somebody else took this number
                if not (self.versions / str(version)).exists():
                    raise
    finally:
        shutil.rmtree(draft, ignore_errors=True)
```

We fill a draft folder first, where nobody looks. Then we rename it. A rename inside one file system happens completely or not at all, so no reader can see half a version. If two writers choose number 8, one rename succeeds. The other fails, because the folder is already there and is not empty, and that writer tries number 9.

An alias move is one small file, `history/5.json`. We write a draft and then *link* it to its final name:

```python
try:
    os.link(draft, self.moves / f"{number}.json")   # fails if the number is taken
except FileExistsError:
    raise RuntimeError("somebody moved an alias at the same moment. Look, then decide again.") from None
finally:
    os.unlink(draft)
```

`os.link` gives an existing file a second name, and refuses if that name is in use. So each move number exists once, and a release is **one** write. The crash between two writes from section 3 cannot happen. Table formats use the same idea, a numbered log where each number can be taken once (lesson 3.31, Table formats).

**Why do we not try again here,** as `add` does? Adding is harmless: your model gets another number. A move is a decision based on what you saw. Suppose Sam and Kim both see that version 3 is bad, and both press undo. If the slower one tries again automatically, the registry steps back twice, to version 1. So we stop and let a person look.

Reading is a replay:

```python
def _stack(self, alias, until=None):
    stack = []
    for move in self.history():
        if move["alias"] != alias or (until is not None and move["time"] > until):
            continue
        if move["action"] == "point":
            stack.append(move["version"])
        else:
            stack.pop()
    return stack
```

`resolve(alias)` returns the last item. `resolve_at(alias, when)` does the same with a time limit. One detail in `point`: if the alias is already at that version, we write nothing. Otherwise a job that runs twice would put version 4 on the stack twice, and the next undo would go from 4 to 4.

Using it looks like this:

```python
reg = Registry()
version = reg.add("model.joblib", make_record(train, FEATURES, code=commit, data=key))
reg.point("champion", version, "sam", "passed gate")
reg.undo("champion", "kim", "list looks wrong")
```

This works on one machine or one shared disk. Object stores in the cloud have no folder rename, so there you would use a database or a ready-made registry.

## 6. A model file is a program

`joblib.load("model.joblib")` looks like reading data. It is not. Joblib uses **pickle**, Python's own format for objects. A pickle is a list of instructions for rebuilding an object, and one of those instructions is "call this function with these arguments". The function can be any function that Python can import. The [Python documentation](https://docs.python.org/3/library/pickle.html) says it plainly: a pickle can be built to run arbitrary code while it is being loaded.

So looking at a model after loading is too late. Whoever can write to your model store can run code on every server that loads from it.

Three measures, in order of importance:

**1. Load only from your own store, and control who may write to it.** Never load a pickle from an email, a chat or an unknown website. Give the training job the right to add versions, and the service only the right to read.

**2. Check the hash before loading.** `reg.path(version)` computes the SHA-256 of the file again and compares it with the record:

```python
if sha256(file) != record["sha256"]:
    raise ValueError(f"version {version}: the file does not match its record. Do not load it.")
```

Be precise about what this proves. It proves that the file is the one that the record describes. That catches a damaged disk, a half-finished copy, and a colleague who "quickly repaired" a file. It does **not** stop an attacker who can write to the store, because they can change the record as well. Against that you need a hash kept somewhere else, or a signature made with a key that the attacker does not have.

**3. Prefer a format that is not pickle.** [skops](https://skops.readthedocs.io/en/stable/persistence.html) stores scikit-learn models as plain descriptions. When it loads a file, it builds only types that it trusts, or that you have named:

```python
import skops.io as sio

sio.dump(model, "model.skops")
unknown = sio.get_untrusted_types(file="model.skops")
print(unknown)                                      # read this list before you go on
model = sio.load("model.skops", trusted=unknown)
```

The third line is the whole point. If you pass on the list without reading it, you are back at "trust everything". For our boosting model, expect at least one name: `TreePredictor`. The authors of skops 0.16 [left it out of the trusted types on purpose](https://github.com/skops-dev/skops/blob/v0.16.0/skops/io/_trusted_types.py). The type itself is harmless, but scikit-learn follows the numbers inside it without checking them, so a crafted file could crash the process. For a model that you trained yourself, you can accept that name. Write the accepted names into your code, as a fixed list. Then a new name stops the load, and somebody looks.

So measure 3 lowers the damage. It does not replace measure 1.

## 7. The tool: MLflow

At work you will probably meet the MLflow registry. The words are the same as ours. (Read in the [documentation](https://mlflow.org/docs/latest/ml/model-registry/workflow/) and the source of version 3.19.0 on 23 December 2026.)

```python
import mlflow
from mlflow import MlflowClient

mlflow.set_tracking_uri("sqlite:///mlflow.db")
with mlflow.start_run():
    info = mlflow.sklearn.log_model(
        model, name="model", registered_model_name="buy-again",
        input_example=train[FEATURES].head(3),
        skops_trusted_types=ACCEPTED,       # the list you reviewed in section 6
        pyfunc_predict_fn="predict_proba")

client = MlflowClient()
client.set_registered_model_alias("buy-again", "champion", info.registered_model_version)
live = client.get_model_version_by_alias("buy-again", "champion")
model = mlflow.sklearn.load_model(f"models:/buy-again/{live.version}")
```

Notes on these lines:

- `input_example` lets MLflow work out the input schema and store it with the model.
- `pyfunc_predict_fn` sets what the general loader (`mlflow.pyfunc`) calls. Without it that loader uses `predict`, which gives 0 or 1 and not a chance.
- Outside Databricks, this version saves scikit-learn models with skops by default. If the model holds a type that is not trusted, `log_model` stops with an error and names it.
- `models:/buy-again@champion` loads through the alias in one step. We ask for the version first, so that we can write it into the list.
- Do not use stages in new code. They have been [deprecated since 2.9](https://mlflow.org/docs/latest/ml/model-registry/workflow/).

**What you must add yourself.** An alias in MLflow says where it points *now*. The Python client has calls to set, read and delete an alias, and none that lists its earlier positions. If you want to know who was champion in October, record each move yourself, for example with our `history` idea in a table. The data key, the feature code version and the gate's reasons do not appear by themselves either. Put them on the version as tags.

And the default setup has no login. Keep the server on your own machine (`127.0.0.1`) or behind something that checks who is asking. Whoever can register a model can run code where it is loaded.

## 8. The lab: practise the way back

> Run it yourself: `python code/registry_lab.py --orders data/online_retail_II.xlsx`

The first part plays the five moves from section 4 with toy files. Without `--orders`, you get only this part.

1. Before you look at the output, write down the champion on 12 September, 4 October, 10 October and 31 October. Compare. If one differs, replay the stack by hand up to that time.
2. The script then adds one character to the file of version 2 and asks for its path. It must refuse. If it returned the path, the hash check would be useless.

The second part trains two real models, registers both, and releases them one after the other. Then it loads the champion, undoes the release, and loads again.

3. Each time it compares the predictions with those from before saving. They must be *exactly* equal, because on the same machine nothing has changed but a trip to disk. If they differ, something outside the file takes part in the prediction. Find it before you trust any version.

Then do the real exercise, with a clock. Ask a colleague to say "the list is bad" at a moment you do not know. Measure the time until the old model has made a new list. The alias move takes a second. The rest is finding the command, the password and the person who may do it. Whatever takes longest is what you repair next.

## 9. Where it breaks

- **The service does not notice.** Many services load the model once, at start. After an alias move, they keep serving the old one until someone restarts them. Decide how your service learns about a move, and let it report its version ([lesson 10.20](20-batch-or-online.md)).
- **The old model meets new features.** You undo to version 2, but the feature code has changed since. Nobody has tested that mix. A rollback must bring back the model *and* the feature version in its record.
- **The model was not the fault.** If prices arrive in pence, every version gives a bad list. Going back changes nothing and costs time. [Lesson 10.28](28-incidents.md) starts there.
- **Everything is kept forever.** Versions fill the disk, so people delete old ones. Never delete a version that was ever live: its number is in your logs.
- **A model remembers people.** If a customer asks you to delete their data, old versions were still trained on it. What to do is a legal question. The data key in the record at least tells you *which* versions are concerned.

## Exercises

**1. By hand.** The moves are: point to 5, point to 6, undo, point to 7, point to 8, undo. What is the champion? What does one more undo give?

<details>
<summary>Answer</summary>

The stack goes: 5; 5, 6; 5; 5, 7; 5, 7, 8; 5, 7. The champion is 7. One more undo gives 5. Version 6 never comes back by an undo.
</details>

**2. The swap.** Play the same six moves with the two aliases from section 3. What is the champion, and what does one more undo give?

<details>
<summary>Answer</summary>

Written as champion/previous: 5/none, 6/5, 5/6, 7/5, 8/7, 7/8. The champion is 7, as before. One more undo gives 8, the version that was just rejected.
</details>

**3. Two aliases, one version.** `challenger` points at 9. You move `champion` to 9 as well. Then somebody undoes `champion`. What happens to `challenger`?

<details>
<summary>Answer</summary>

Nothing. Each alias has its own stack, because `_stack` skips moves of other aliases. Whether 9 should *stay* challenger after it failed as champion is a decision for people. Move it, and write down why.
</details>

**4. What does the hash prove?** Somebody copies a new model file over version 3 and also updates `sha256` in `record.json`. Does `path(3)` notice? Name one change that would make it notice.

<details>
<summary>Answer</summary>

No. File and record agree. Store the hash in a second place that this person cannot write to, for example inside each alias move in a separate, append-only log. Then compare the file with that one.
</details>

**5. Write one.** Write `check_input(record, rows)`. It returns one sentence for each feature that is missing, or whose median is more than 10 times larger or smaller than the stored one. What do you do with a stored median of 0?

<details>
<summary>Answer</summary>

```python
def check_input(record, rows):
    problems = []
    for name, seen in record["schema"].items():
        if name not in rows:
            problems.append(f"{name} is missing")
            continue
        now, then = float(rows[name].median()), seen["median"]
        if then > 0 and not then / 10 <= now <= then * 10:
            problems.append(f"{name}: median {now:g}, in training {then:g}")
    return problems
```

A median of 0 has no useful ratio, and `returns_90d` probably has one. This function skips such features. A better check compares the 99th percentile, or the share of zeros.
</details>

**6. Harder.** Your registry has 400 moves, and `resolve` reads 400 small files each time. Speed it up without storing the champion in a second place that can disagree with the history.

<details>
<summary>Answer</summary>

Keep a cache in memory: the last move number that you read, and the stacks at that point. On each call, look only for the next number, and apply it if it exists. The cache is worked out from the history and can be thrown away at any time, so it can never become a second truth. Old moves never change, which is what makes this safe.
</details>

## Check yourself

<details>
<summary>Why must a version never change, while an alias may?</summary>

Logs, lists and records point at version numbers, so the number must mean the same thing forever. The alias only answers "which one now?", and that answer is supposed to change.
</details>

<details>
<summary>What is wrong with a <code>previous</code> alias?</summary>

It remembers one step, so a second undo returns to the version that you just left. And it needs two writes, so a crash in between can lose the way back.
</details>

<details>
<summary>The hash of the file is correct. Is the model safe to load?</summary>

Only if you trust the place that the record came from. The hash proves that the file and the record belong together, not that either is honest.
</details>

## Summary

- A model is a package: the file, the feature code version, the input schema, the environment and the data key.
- Versions never change. Aliases move.
- Store the moves, not the position. Then the current version, the version on any date, and the way back all come from one list.
- A model file can run code when you load it. Control who writes to the store, check the hash, and prefer skops.
- Practise the undo before you need it.

**Next: [10.18 What Runs on Every Change](18-ci-cd-for-models.md).** We have a gate and a registry. Now something must use them every time the code or the data changes, without a person who has to remember.

## Further reading

- MLflow, [Model Registry workflows](https://mlflow.org/docs/latest/ml/model-registry/workflow/). Aliases, and how to leave stages behind.
- skops, [Secure persistence](https://skops.readthedocs.io/en/stable/persistence.html). Read the note on untrusted types.
- scikit-learn, [Model persistence](https://scikit-learn.org/stable/model_persistence.html). Which format for which need. Pages checked on 23 December 2026.
