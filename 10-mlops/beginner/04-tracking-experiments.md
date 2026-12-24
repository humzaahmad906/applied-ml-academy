# 10.4 Tracking Experiments

The folder looks like this: `model_final.pkl`, `model_final_v2.pkl`, `model_final_v2_best.pkl`, `model_final_v2_best_NEW.pkl`. The team wants to use the best one. Which data made it? Which settings? Best by which score, on which weeks? The person who knew has gone on holiday.

So somebody searches the chat for the number 0.497, finds two messages that mention it, and guesses.

That is the smaller problem. A few lines of code will solve it. The larger one stays, even with perfect notes: **you tried 60 things and kept the best. How much of "best" was luck?** A tracker that only sorts runs by score makes this worse, because it puts the luckiest run on top and prints it in bold.

By the end you will be able to:

- build an experiment tracker with one file per run
- decide what belongs in a run, so that it can be found, compared and repeated
- work out how often the best of many useless ideas looks like a winner
- choose a winner on validation and report it honestly
- log the same runs in MLflow

**You need:** [lesson 10.3](03-the-same-result-twice.md). Lesson 4.8 (Cross-validation and tuning) helps: it shows how a search for settings works. **Time:** about 2 hours with the lab.

## 1. What belongs in a run

A **run** is one training with its result. Ask what you will want to know in three months, when you have forgotten everything:

| Question later | Field | Example |
|---|---|---|
| Can I make it again? | `tags`: code version, data hash, lock hash | from the fingerprint in lesson 10.3 |
| What was different? | `params`: every setting, also the defaults you rely on | `{"kind": "boosting", "max_iter": 200}` |
| Was it good? | `metrics`: numbers, with the name of the split | `valid_log_loss`, not `loss` |
| How sure are we? | `metrics`: the ends of the range | `valid_gain_low`, `valid_gain_high` |
| Why did we try it? | `tags`: one sentence | "trees seem too deep for rare buyers" |

Two of these are often forgotten.

**The split in the name of the score.** "Log loss 0.497" on validation and on test are different facts. If both are called `loss`, someone will put them in one table one day.

**The reason.** This is the only field that no program can fill in for you. After 60 runs, the reasons tell you which ideas were tried and died. Without them the team tries the same dead idea again every half year. One sentence is enough, and it must be written *before* the result is known. A reason written afterwards is a story.

**Log the failures too.** A run that crashed, or scored badly, is a result. It also belongs to the count of things you tried, and section 4 shows why that count matters. If you delete the ugly runs, you delete the evidence that the pretty one was lucky.

What does not belong in a run: passwords, and rows about real customers. A tracker is read by many people and kept for years. Lesson 7.20, [Keeping It Healthy](../../07-llm-applications/intermediate/20-keeping-it-healthy.md), covers what must never be logged.

## 2. Build it

The tracker in [`code/tracker_lab.py`](../code/tracker_lab.py) writes one JSON file per run. Here is the core:

```python
def log_run(params, metrics, tags, folder="runs"):
    for name, value in metrics.items():
        if not math.isfinite(value):
            raise ValueError(f"metric {name} is {value}: log the run without it, "
                             "and say what happened in a tag")
    now = datetime.now(timezone.utc)
    run_id = f"{now:%Y%m%d-%H%M%S}-{uuid.uuid4().hex[:6]}"
    run = {"id": run_id, "time": now.isoformat(), "params": dict(params),
           "metrics": dict(metrics), "tags": dict(tags)}
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    unfinished = folder / f"{run_id}.tmp"
    unfinished.write_text(json.dumps(run, indent=2, sort_keys=True, default=_plain))
    os.replace(unfinished, folder / f"{run_id}.json")
    return run_id
```

It is short, but each choice has a reason:

- **One file per run, never one big table.** Two trainings can finish in the same second. If both rewrite the same table, one result is lost. Two different files cannot collide. They also merge in Git without a conflict.
- **The id has a time and a random part.** The time makes the files sort by age. The random part separates two runs from the same second. The id says nothing about quality: no "best", no "v2". Such words are opinions, and they grow old.
- **Write first, rename after.** If the program dies while writing, there is a `.tmp` file, which `load_runs` ignores. A half-written run can never look like a real one.
- **Time in UTC.** Otherwise the runs of two people in two countries sort in the wrong order.
- **Infinite or missing scores are refused.** Standard JSON has no value for "not a number", and in Python every comparison with it is false, so sorting gives nonsense. A run that blew up is logged with a tag that says so.

A run is never edited. If you find a mistake, log a new run and say in its reason which one it replaces.

### Comparing two runs

`load_runs` reads all files. The most useful function on top of it does not sort. It answers "what is different between these two?":

```python
for part in ("params", "tags", "metrics"):
    for key in sorted(a[part].keys() | b[part].keys()):
        left, right = a[part].get(key, "not logged"), b[part].get(key, "not logged")
        if left != right:
            different[f"{part}.{key}"] = (left, right)
```

The words "not logged" are important. If one run has no `max_leaf_nodes`, it used some default. That is a difference that you cannot judge, and the output should say so and not hide it.

Look at the length of the answer. If one setting differs and the data hash is equal, the change in score belongs to that setting, up to luck. If the data hash differs too, you compared nothing. Two scores on different validation rows are like two exam results from different exams.

## 3. Searching for settings

Now use it. We want better settings for the boosted trees: learning rate, number of trees, leaves per tree, smallest leaf, penalty. Lesson 4.8 (Cross-validation and tuning) explains why random draws usually beat a grid. We draw 20 random settings, train each on the training weeks, and score it on the five validation weeks.

For each setting, the script stores its **gain**: the log loss of the old model minus the log loss of the new one, on the same rows, so that above zero is better. This is a paired comparison ([lesson 7.5](../../07-llm-applications/beginner/05-build-the-test-first.md)). The range comes from drawing whole customers, as in [lesson 10.1](01-a-notebook-is-not-a-product.md).

Then we sort by gain and take the top one. What could go wrong?

## 4. The best of many is partly lucky

### Twenty useless settings

Suppose all 20 settings are truly equal to the old one. Not one of them helps. We test each at the 5% level: a useless setting passes the test by luck 5% of the time.

- The chance that *one* useless setting does not pass is 0.95.
- The chance that *none* of 20 passes, if they were independent, is $0.95^{20} = 0.358$.
- So the chance that **at least one looks better** is $1 - 0.358 = 0.642$, or **64%**.

You ran a careful test each time, and still you would announce an improvement in about two searches out of three, with nothing there.

Two remarks on this sum. First, a 95% range has 2.5% on each side. If you count only ranges that lie *above* zero, a useless setting passes 2.5% of the time, and the sum gives $1 - 0.975^{20} = 40\%$. Still far too much. Second, our settings are not independent. They are scored on the same customers, so they tend to be lucky together. The chance is then usually smaller than this sum says, but it does not go away.

### How big does the luck look? (optional)

> Optional, go deeper. You can skip this now and come back in Intermediate.

We can also ask how *large* the winning gain will be, if all true gains are zero. Say each measured gain is the true gain (zero) plus noise from a normal distribution with standard deviation $\sigma$. Let $M$ be the largest of $n$ measured gains.

Take any $t > 0$. The exponential function bends upwards, so by Jensen's inequality $e^{t E[M]} \le E[e^{tM}]$. The largest of $n$ positive numbers is at most their sum. And for normal noise, $E[e^{tX}] = e^{t^2\sigma^2/2}$. Put these together:

$$
e^{t E[M]} \;\le\; E\left[e^{tM}\right] \;\le\; \sum_{i=1}^{n} E\left[e^{t X_i}\right] = n\, e^{t^2\sigma^2/2}
$$

Take the logarithm and divide by $t$:

$$
E[M] \le \frac{\ln n}{t} + \frac{t\,\sigma^2}{2}
$$

This holds for every $t$, so pick the one that makes the right side smallest, $t = \sqrt{2 \ln n}/\sigma$. The result:

$$
\boxed{E[M] \le \sigma\sqrt{2 \ln n}}
$$

**Try it with numbers.** Say the noise of one gain is $\sigma = 0.004$ (an example value). With $n = 20$, $\sqrt{2 \ln 20} = 2.45$. So the best of 20 useless settings can look better by up to about $2.45 \times 0.004 = 0.0098$ on average. If your winner gained 0.008, you have seen nothing yet that luck could not do alone.

Three things to take from the formula:

- **It grows with $\sigma$.** Noisy validation data makes bigger phantoms. More customers in validation help more than anything else.
- **It grows slowly with $n$.** From 20 to 400 tries, $\sqrt{2\ln n}$ goes from 2.45 to 3.46. Trying more is not a crime. Forgetting how many you tried is.
- **The derivation never used independence.** So this limit also holds for our settings, which share their customers. It is a limit from above. The true average is lower, and you can simulate it: `python code/tracker_lab.py luck` prints both for independent noise.

Where do you get $\sigma$? From the range you already have. A 95% range is about $2 \times 1.96 = 3.92$ standard deviations wide. A gain with the range [-0.006, +0.010] has $\sigma \approx 0.016/3.92 = 0.004$.

### And if some settings are really better? (optional)

> Optional, go deeper. You can skip this now and come back in Intermediate.

Then the winner is a mixture: partly good, partly lucky. How much of its gain should you believe?

Suppose the *true* gains of the settings you try are spread around zero with standard deviation $\tau$, and the noise has $\sigma$, both normal. The spread that you see comes from both, so its variance is $\tau^2 + \sigma^2$. Only the share $\tau^2/(\tau^2 + \sigma^2)$ comes from real differences. The best guess of the true gain is therefore the measured gain times that share.

With $\tau = 0.002$ and $\sigma = 0.004$ (example values):

$$
\frac{0.002^2}{0.002^2 + 0.004^2} = \frac{4}{4 + 16} = 0.2
$$

A measured gain of 0.010 is then best read as a true gain of about 0.002. This is called **shrinkage**. It is no punishment for the winner. The top of a list is where good luck gathers.

So expect the gain on test to be smaller than on validation. If it is, the search did not fail. That is what a normal search looks like.

## 5. What to do about it

**1. Keep a test set, and use it once.** The winner was chosen because of its luck on the validation weeks. The test weeks did not take part in the choice, so on them the luck starts again at zero. Score the *one* winner there, with a range.

**2. Do not repair the winner after the test.** If the test disappoints and you go back, change something and test again, the test has become a second validation set. All of section 4 applies to it. Our script counts the earlier looks at the test data from the tracker and prints the number of this look. That is a second good use of a tracker: nobody has to remember.

**3. If you must decide on validation alone, be stricter.** To keep the chance of any false winner near 5%, test each of the $n$ settings at $5\%/n$. This is the **Bonferroni correction**. For 20 settings, that is 0.25% each, and $1 - 0.9975^{20} = 4.9\%$. It is safe also when the settings depend on each other. The price: you will miss real but small gains.

**4. Prefer the boring winner.** Often many settings lie within noise of the top. Among those, take the one that is cheapest, simplest or closest to the old model. You lose nothing that you can measure.

**5. Try fewer, better ideas.** Ten runs with a reason beat 200 draws from a wide net, because each useless try gives luck one more ticket.

## 6. The tool: MLflow

Our tracker does its work for one person, and for a small team that shares a folder. After that you will want a page where everybody can search, plots, and a place for the model files. **MLflow** is a free and widely used choice (Apache 2.0 licence). It has the same parts as our file: params, metrics, tags.

```python
import mlflow

mlflow.set_tracking_uri("sqlite:///mlflow.db")
mlflow.set_experiment("buy-again")
with mlflow.start_run(run_name=run["id"]):
    mlflow.log_params(run["params"])
    mlflow.log_metrics(run["metrics"])
    mlflow.set_tags(run["tags"])
```

`sqlite:///mlflow.db` stores everything in one SQLite file in the current folder. Write this line even if you like the default. MLflow's documentation says that SQLite is now the default store, and that the older store, a folder of files, gets no more updates ([backend stores](https://mlflow.org/docs/latest/self-hosting/architecture/backend-store/), read 23 December 2026). Another of its pages still names the folder as the default. A line in your code ends the discussion.

To copy one of our runs and look at it:

```bash
uv add mlflow
uv run python code/tracker_lab.py mlflow <id>
uv run mlflow server --backend-store-uri sqlite:///mlflow.db --port 8080
```

`uv add` needs the `pyproject.toml` that you made in lesson 10.3. Without it, type `uv pip install mlflow`, and leave out `uv run` in the other two lines.

Then open `http://127.0.0.1:8080`. The server listens on 127.0.0.1 by default, which means that only your own machine can reach it. Many guides start it with `--host 0.0.0.0`. That opens it to everybody on the network, and nothing in that command asks them for a password. A tracker holds your settings, your data paths and perhaps your models. Before you share it, put it in a private network (lesson 9.13, Private networks) and a login in front of it.

**When to choose what:**

| Situation | Enough |
|---|---|
| One person, one model | Our 25 lines, with the `runs` folder in Git |
| A team, or models that must be stored with their runs | MLflow on a server with a login |
| The company already runs a tracker | That one. A second tracker is worse than an average one |

MLflow will also sort your runs by score. It will not tell you how many of them were tickets in a lottery. That part stays with you, in every tool.

## 7. The experiment

The script draws 20 settings, logs each one, picks the winner on validation, and scores it once on the test weeks.

```bash
python code/tracker_lab.py luck             # optional: pure simulation, no data needed
python code/tracker_lab.py search --toy --folder runs_toy
python code/tracker_lab.py search
python code/tracker_lab.py show             # all runs, best validation score first
python code/tracker_lab.py diff <id> <id>
```

- **What is compared:** the winner of 20 against boosting with default settings, on the same rows.
- **Which data:** trained on the 57 training Mondays, chosen on 5 validation Mondays, judged on 5 test Mondays.
- **What keeps it honest:** the settings are drawn before any score is seen, the test rows play no part in the choice, and the script says how often this test data was used before.
- **Which score:** the gain in log loss, with a 95% range over customers. The buy-again rate in the lowest 100 is logged next to it.

> Run it yourself: `python code/tracker_lab.py search`

Before you look at the test line, write down what you expect: will the gain on the test weeks be as large as on validation? (If you read the optional parts of section 4, also take the range of the winner, compute $\sigma$, multiply it by 2.45, and note whether the gain is above that.) Then read on.

| What you see | What it means |
|---|---|
| Gain on test about as large as on validation, range above zero | A real improvement. It passed a test in which it had no head start |
| Gain on test clearly smaller, but the range is above zero | The usual case: partly real, partly luck. Report the test number |
| Range on test includes zero | Not shown to be better. Keep the old settings. Twenty runs were the price of learning this |
| Gain on test below zero, with the whole range | The winner fits spring and not summer, or it overfits. Do not pick number two and test again |
| Most of the 20 have a range above zero on validation | The defaults are poor for this data. Then the choice among the 20 matters less than leaving the defaults |

One caution. The two gains come from different months. A smaller gain on test can also mean that summer is different from spring. The experiment cannot separate this from luck. What it can say is how the winner did on weeks that had no say in choosing it, and that is the question you need answered before shipping.

## 8. Where this breaks

**The search that nobody logged.** You tried four features in a notebook, dropped three, and then started the tracker. Those tries count as well. The luck does not care whether you wrote them down.

**The team as one large search.** Five people each pick the best of 20 on the same validation weeks. Together that is the best of 100. This is an argument for one shared tracker, and for renewing the validation weeks from time to time.

**Too many numbers per run.** With 30 metrics, some metric will always have improved. Choose the deciding one before the search, and write it down. The others are for understanding.

**A score without its rows.** The validation rows change when someone repairs the data. From then on, old and new scores cannot be compared, although the metric has the same name. The data hash in the tags shows it. To compare again, score the old model on the new rows.

**Runs without their model.** The tracker says which run was best, and the model file is gone. With a full fingerprint you can train it again, if the data still exists (lesson 10.5). Models that are really used go into a registry (lesson 10.17).

## Exercises

**1. By hand.** You test 10 useless settings, each at the 5% level and independent. How likely is at least one false winner? At which level must you test each one to keep the total near 5%? (Answer: $1 - 0.95^{10} = 0.401$, so 40%. With Bonferroni, $5\%/10 = 0.5\%$ each, and $1 - 0.995^{10} = 4.9\%$.)

**2. Is it more than luck? (optional)** A colleague tried 50 settings. The winner gained 0.009, with a 95% range from 0.001 to 0.017. Is that convincing? (Answer: $\sigma \approx 0.016/3.92 = 0.0041$, and $\sqrt{2 \ln 50} = 2.80$. Luck alone can reach about 0.0114 on average at most. So the gain is within reach of luck, although its own range lies above zero. Score it once on the test weeks.)

**3. Shrink it (optional).** The true gains are spread with $\tau = 0.003$ and the noise is $\sigma = 0.003$. The winner shows 0.008. What is your best guess? What happens to it when you collect four times as many customers? (Answer: the share is $9/(9 + 9) = 0.5$, so 0.004. Four times the customers cut $\sigma$ in half, to 0.0015. The share becomes $9/(9 + 2.25) = 0.8$, so you may believe most of what you see.)

**4. Watch it happen.** Change `search` so that all 20 "settings" are the default ones, and each gets random early stopping with its own seed. Let the old model use early stopping too, with yet another seed, or you also measure what early stopping does. Now you know that no setting is better by design. How large is the winning gain on validation, and what is left of it on test?

**5. Harder.** Add a field `parent` to runs that were made by changing an earlier one, and write a function that prints the family tree of a run with the reasons. Use it to answer: which idea led to the model we have now?

## Check yourself

<details>
<summary>Why log runs that failed?</summary>

They are part of the number of tries, and that number decides how much luck to expect in the best one. They also stop others from repeating the idea.
</details>

<details>
<summary>The winner of 20 has a 95% range that is entirely above zero. Why is that not enough?</summary>

The range is right for one setting that was chosen in advance. This one was chosen because it scored high. Among 20 useless settings, there is often one with such a range.
</details>

<details>
<summary>The gain fell from 0.010 on validation to 0.004 on test. Did something go wrong?</summary>

Probably not. The top of a list contains good luck, and the luck does not come along to new weeks. Report 0.004 with its range.
</details>

<details>
<summary>Two runs differ in one setting and in the data hash. What does the change in score tell you?</summary>

Nothing about the setting. Score both models on the same rows first.
</details>

## Summary

- A run holds what is needed to repeat it, the settings, the scores with the split in their name, and the reason, written before the result.
- One file per run, written once and never edited. That is a complete tracker for a small team.
- The best of 20 useless settings looks better 64% of the time at the 5% level.
- Choose on validation, report on test, once. Expect the gain to shrink.
- MLflow gives you a server and plots. Counting your tries stays your job.

**Next: [10.5 Data Versions](05-data-versions.md).** Your run says which data it used, by its hash. In March somebody overwrote that file. Now what?

## Further reading

- MLflow, [Tracking](https://mlflow.org/docs/latest/ml/tracking/) and [Tracking with a local database](https://mlflow.org/docs/latest/ml/tracking/tutorials/local-database/).
- Cawley and Talbot, [On Over-fitting in Model Selection and Subsequent Selection Bias in Performance Evaluation](https://www.jmlr.org/papers/v11/cawley10a.html) (2010). They show that the bias from choosing can be as large as the differences between learning algorithms.
- Bouthillier et al., [Accounting for Variance in Machine Learning Benchmarks](https://arxiv.org/abs/2103.03098) (2021). Where the noise in a comparison comes from, and how to measure it cheaply.
