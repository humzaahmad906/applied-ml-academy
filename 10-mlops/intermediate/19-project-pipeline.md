# 10.19 Project 3: From New Data to a Registered Model

It is Monday morning and new orders have arrived. Somebody has to check them, compute the features, train a model, compare it with the one in use, and decide which of the two makes the next call list. Done by hand, this is a morning of work with five chances to skip a step.

Now suppose a script does it, and the script dies after training. Is it safe to start it again? Will there be two copies of the same model? If the new model is bad, does it still get used? And if you go back to the old model on Tuesday, does the script put the bad one back on Wednesday?

In this project you build one dated run that has a good answer to all four questions. Then you try to break it.

**You need:** lessons [10.6](../beginner/06-data-checks.md), [10.11](11-a-pipeline-that-skips-work.md), [10.12](12-when-a-run-fails-halfway.md), [10.16](16-the-model-gate.md) and [10.17](17-the-registry.md). **Time:** about a day.

The code is [`code/project_pipeline/pipeline.py`](../code/project_pipeline/pipeline.py). It was tried on an invented shop only, never on the real workbook, so this lesson reports no results.

## The task

**In:** the order lines and a date, which must be a Monday.

**Out:** a new version in the registry, with a record of how it was made and judged. If it passed the gate, it is also the new `champion`.

```bash
python code/project_pipeline/pipeline.py run --date 2011-06-06
```

The run behaves as if it were that Monday at 00:00. It may use nothing that was not known then.

## The starting point

| Function | From | Job here |
|---|---|---|
| `snapshot`, `train_model`, `baseline` | [10.1](../beginner/01-a-notebook-is-not-a-product.md) | features, model, honest baseline |
| `check_orders` | [10.6](../beginner/06-data-checks.md) | refuse a broken week |
| `Step`, `run`, `load` | [10.11](11-a-pipeline-that-skips-work.md) | skip work that was done before |
| `gate` | [10.16](16-the-model-gate.md) | new model against the old one |
| `Registry`, `make_record` | [10.17](17-the-registry.md) | versions, promotion, undo |

## Step 1: Write the pass mark first

| Part | Mark |
|---|---|
| Rerun | the same command twice: every step is skipped, no new version, no new move |
| Broken week | each planted fault stops the run before training, and nothing is registered |
| Worse model | it gets a version and a record, but `champion` does not move |
| Way back | one command brings the old champion back, and a later rerun does not undo your undo |
| Crash | stop the run at any moment and start it again: it finishes, with one version at most |

The scores are not in this list. A new model that loses fairly and stays out is a success of the pipeline.

## Step 2: Which Mondays may the run use?

A row may be used only when its 30 days are over, as lesson 10.1 explained. The gate needs rows that neither model has learned from. So a run needs two groups of Mondays, and the date decides both.

Work it out for Monday 4 July 2011:

1. **Newest closed Monday.** 30 days before 4 July is Saturday 4 June. The last Monday up to then is **30 May**. Its label closed on 29 June.
2. **Gate weeks.** The five newest closed Mondays: **2 May to 30 May**.
3. **Last training Monday.** Its label must close before the first gate week starts. 30 days before 2 May is Saturday 2 April. The last Monday up to then is **28 March**.

These are exactly the training and validation weeks of the course's frozen time line. The same rule gives other weeks for other dates.

The four Mondays from 4 to 25 April are used by neither group. That gap has a price: on 4 July, the newest training week is already 14 weeks old. You could train once more on all closed weeks after the gate has passed, but then you would release a model that nobody has judged. We accept the older weeks instead.

Now do the same for 5 September 2011, the day the model goes live. You get gate weeks from 4 July to 1 August. **Those are the frozen test weeks.** So practise with the June and July dates as often as you like, and run 5 September once, at the end.

## Step 3: Five steps

| Step | Reads | Writes |
|---|---|---|
| `load` | the workbook | clean order lines |
| `check` | order lines, the date | the accepted lines from before the date |
| `features` | accepted lines | training rows and gate rows |
| `train` | training rows | the model |
| `gate` | gate rows, the model, the champion | the verdict |

### The check is a door, not a guard

A check could read the orders and print a warning, while `features` reads the same orders. Then one day someone reorders two lines, and training no longer waits for the check.

Here `check` **writes the orders that the next step reads**. `features` takes its input from `check` and from nowhere else. If the check refuses, that file does not exist, and nothing after it can start.

The same step cuts off every line from the run's date on. That puts the rule "nothing from the future" in one place, before any feature is computed.

What is compared with what? The newest four weeks are the batch, and the year before them is the reference. Why not only the newest week? The last Monday of August is a [bank holiday in England](https://www.legislation.gov.uk/ukpga/1971/80/schedule/1) (read 23 December 2026). If the shop was closed that day, a one-week batch would show a trading day with no lines at all, and a healthy delivery could be refused. In four weeks there are three other Mondays. The price is that a fault in one week is mixed with three good weeks, so a small fault is easier to miss.

### The champion is an input

The runner of lesson 10.11 skips a step when its code, settings and inputs have not changed. The verdict depends on the champion as well. So the champion's file is on the input list of `gate`:

```python
Step("gate", judge, ["features", "train", shop, gate_code, *champion])
```

If you leave it out, the runner returns a verdict against a model that is no longer in use. The files `shop_lab.py` and `gate_lab.py` are on the lists for the same reason. The runner hashes the code of the step itself, but it cannot see inside the modules that the step imports.

On the very first run there is no champion. Then `gate` gets `None`, and the model must beat the recency baseline.

## Step 4: The rerun that judges a model against itself

Declaring the champion as an input creates a new problem. Follow it by hand:

1. The run of 4 July finds champion 1. It trains a model, the gate compares it with version 1, and it passes. It becomes version 2 and is promoted.
2. You start the same run again. Now the champion is version 2.
3. The input of `gate` has changed, so `gate` runs again. It compares version 2 with version 2.

The rerun does new and useless work, and its verdict means nothing.

The cause is that the run asks a question, "who is the champion?", whose answer the run itself changes. The fix is to ask once per date and write the answer down:

```python
if not file.exists():
    ...
    draft.write_text(json.dumps({"champion": champion_now(registry)}))
    os.replace(draft, file)
pinned = json.loads(file.read_text())["champion"]
```

Every rerun for that date reads the saved answer.

## Step 5: Register once, promote once

The five steps only write files with new names. Running them twice does no harm. The registry is different, because it remembers. A second `add` makes a second version, and a second `point` moves the champion. So these two calls stay **outside** the cached steps, and each has its own protection.

**One version per piece of work.** Before adding, the script looks for a version with the same `run_key`:

```python
run_key = f"{Path(files['train']).name}, champion {pinned}, gate {file_hash(LIBRARIES['gate_lab'])[:16]}"
```

The key is made from what went **in**: the cached name of the training step, which covers its code, settings and rows, then the champion, then the gate's code. It is tempting to use the hash of the model file instead. But training again can write other bytes for a model that predicts the same, as project [10.7](../beginner/07-project-rebuild.md) discussed. Empty the cache, run again, and the same work would get a second version.

**Every model is registered, also the losers.** Next month somebody will ask, "Did we try a retrain in July?" The record answers it: which data, judged against whom, and why it was refused. A version costs little. Only the alias decides what is used.

**One promotion per version.** There are three conditions, and each one stops a different accident:

| Condition | The accident without it |
|---|---|
| the gate passed | a worse model makes the call list |
| the version was never champion before | you undo a promotion, a rerun puts the bad model back |
| the champion is still the one it was judged against | somebody promoted another model in the meantime, and this run replaces it without a comparison |

Look at the second one again. After an undo, the gate's file still says "passed". A pipeline that only reads the verdict fights with the person who made the decision. Here the history says that this version already had its turn, so it stays out until a human points at it.

### Crash by crash

| The run dies... | What the rerun does |
|---|---|
| in the middle of a step | the unfinished file has a temporary name, so the step runs again |
| after a step | that step is skipped |
| after `add`, before `point` | finds the version by its key, sees that it was never champion, promotes it |
| after `point` | finds both done, changes nothing |

## Step 6: The drill

Commit your code first, because the script refuses to run with uncommitted changes. Then work through this list and fill in [`report.md`](../code/project_pipeline/report.md) as you go.

```bash
python code/project_pipeline/pipeline.py run --date 2011-06-06
python code/project_pipeline/pipeline.py run --date 2011-06-06
python code/project_pipeline/pipeline.py run --date 2011-07-04 --fault pence
python code/project_pipeline/pipeline.py run --date 2011-07-04 --fault no_customer
python code/project_pipeline/pipeline.py run --date 2011-07-04 --fault late_day
python code/project_pipeline/pipeline.py run --date 2011-07-04 --spoil
python code/project_pipeline/pipeline.py run --date 2011-07-04
python code/project_pipeline/pipeline.py status
python code/project_pipeline/pipeline.py undo --who sam --why "practice"
python code/project_pipeline/pipeline.py run --date 2011-07-04
python code/project_pipeline/pipeline.py status
```

- **Lines 1 and 2.** The first run executes all steps and judges against the baseline. The second must print `skipped` five times and change nothing.
- **Lines 3 to 5.** `--fault` spoils the newest week inside the `check` step. Each run must stop with a sentence that names the problem. If a fault gets through, the script says `the checks MISSED the fault` and still stops.
- **Line 6.** `--spoil` shuffles the training labels, so the model learns nothing useful. It must be registered and not promoted. Read the reasons that the gate gives.
- **Line 7.** The honest run of the same date. `load`, `check` and `features` have been done in line 6 and must be skipped.
- **Lines 9 to 11.** After the undo, the rerun must leave the old champion in place.

If the honest model of line 1 or 7 does not pass, then `undo` has nothing to take back, and it says so. That is not a bug. To practise the way back, point at a version yourself in a **copy** of the registry folder, and write "practice" as the reason. Never loosen the gate to make the drill work.

Now the crash. Delete `work/cache/`, start line 7 again, and press Ctrl+C while `train` is running. Start it once more. Nothing may be registered twice. Deleting the cache is allowed at any time, because everything in it can be made again. Deleting `work/registry/` is not.

> Run it yourself: the eleven commands above, from `code/project_pipeline/`

When every line is ticked, run the last date once:

```bash
python code/project_pipeline/pipeline.py run --date 2011-09-05
```

### How to read the outcome

- **The new model passes.** It is not clearly better. The gate says that a loss above the margin is ruled out. Say it that way in the report.
- **It is refused with "does not rule out a loss".** The range is too wide or the model is worse. Look at both numbers.
- **It loses to the baseline on the first run.** Then there is no champion, and the honest list for Monday is the baseline's list. Write that down as the result.
- **A clean week is refused.** Read the sentence and look at the lines. If the week is really fine, change the rule in `data_checks_lab.py`, commit, and run again. The changed file is an input, so `check` runs again by itself. Do not add a flag that skips the check, because someone will use it on the wrong Monday.

## Step 7: Put it on a clock

The pipeline does not know when it is Monday. A scheduler starts it and passes the date, as in lesson [10.12](12-when-a-run-fails-halfway.md). Three points:

- **Pass the planned date, not today's date.** A run that is started on Wednesday for last Monday must still say Monday.
- **Start one run at a time.** The registry refuses two alias moves at the same moment, but two runs could still both register the same work.
- **A refusal is a message to a person.** A refused week ends with an error, so the scheduler can report it. A model that is not promoted ends normally, because the old champion is still fine. Send that text somewhere people read.

## Where it breaks

- **Old dates.** Ask for May after June has run, and the script refuses. The June champion may have learned from May's gate weeks, so it would look better than it is. A real backfill needs the champion of that time and a separate registry.
- **Many tries on the same weeks.** Try ten settings on one date and keep the one that passes, and you have chosen on the gate weeks. Lesson [10.4](../beginner/04-tracking-experiments.md) showed why the best of many is partly lucky. Compare settings on earlier weeks, and give the gate one candidate.
- **Slow decline.** Each new model may be a little worse than the last and still pass, because each stays inside the margin. Ten such steps add up. Now and then, compare the champion with the baseline and with a champion from half a year ago.
- **Changed packages.** The cache does not see that scikit-learn was updated. The record stores the versions, but `train` would still be skipped. After an update, delete the cache.
- **Good data, wrong meaning.** The checks compare with last year. If the shop changes what "cancelled" means and the shares stay normal, nothing here notices.

## Go further

1. **Add the call list.** Write a sixth step that takes the champion and writes the 100 customers with the lowest chance for the run's date. Should it use the pinned champion or the new one? Should sending the list be a step as well?
2. **Forget an input on purpose.** Remove `gate_code` from the `gate` step and `_gate` from `judge`. Commit and run. Then change `MARGIN` in `gate_lab.py`, commit, and run again. Which steps are skipped, and what does the registry do?
3. **Judge the slow decline.** Add a second check to `judge` that compares the new model with the baseline too, even when there is a champion. What should happen if it beats the champion and loses to the baseline?

<details>
<summary>Answers to compare with</summary>

1. The list must use the champion **after** the promotion, read once, and it must write down which version made it. Its key therefore depends on that version. Sending is a side effect, so it does not belong in a cached step. It needs its own "already sent for this date" note, as in lesson 10.12.
2. `gate` is skipped and returns the verdict made with the old margin. The registry key does contain the gate's code, so the script adds a second version for the same model, with an outdated verdict in its record. One forgotten input made two parts of the system disagree.
3. It means that the champion itself has become worse than the baseline. Promoting the new model is a small improvement, but the right message is an alarm: hold the model and use the baseline's list until someone has looked.
</details>

## Check yourself

<details>
<summary>Why does `check` write a file with the accepted orders?</summary>

So that `features` can only start from checked data. Without that file there is no input, and no one has to remember the order of the steps.
</details>

<details>
<summary>Why is the champion saved per date?</summary>

The run changes the champion. If a rerun asked again, it would compare the new model with itself. The saved answer makes every rerun judge the same pair.
</details>

<details>
<summary>The gate passed, but the script did not promote. Name two correct reasons.</summary>

The version was champion before and somebody undid it. Or the champion has changed since this model was judged, so the comparison no longer says anything about today's champion.
</details>

## Summary

- A date decides which weeks may be used, for training and for judging, with a gap between them.
- Let the check produce the file that training needs. Then a broken week cannot get past it.
- Steps that only write new files are safe to repeat. Calls that change a registry need a key and a look at the history.
- Register every model. Promote only one that passed, against the current champion, for the first time.
- An undo is a human decision. The machine must not reverse it.

**Next: [10.20 A List or a Service?](20-batch-or-online.md)** We have a champion. Now it has to reach the people who use it.
