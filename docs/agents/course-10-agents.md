# Course 10 build plan: MLOps

Read `docs/agents/writer-rules.md` first. It wins if this plan disagrees. Lessons go in `10-mlops/`, scripts in `10-mlops/code/`, figures in `10-mlops/images/`.

## 1. Goal and size

The reader takes one model from a notebook to production and through its first bad month. Every lesson starts from a problem that the previous ones left open.

28 lessons in 5 parts (headings in section 5), 4 of them projects: 10.6, 10.15, 10.25, 10.28.

### The running example

**Data:** [Online Retail II](https://archive.ics.uci.edu/dataset/502/online+retail+ii), UCI, licence CC BY 4.0, DOI 10.24432/C5CG6D (page read 23 December 2026). 1,067,371 invoice lines from a UK online shop, 1 December 2009 to 9 December 2011, a 43.5 MB Excel file. An invoice number that starts with "c" is a cancellation. Credit the source in 10.1.

**Task:** every Monday at 00:00, for each customer who bought in the last 90 days, predict the chance that they buy again in the next 30 days. The shop's account team calls the 100 customers with the lowest chance. The shop is real. The calls and the team are our invention: say so once in 10.1. No calls happened in the data, so we can score predictions but never the effect of calling.

**Frozen time line.** All dates are Mondays. A row may be used only when its 30 days are over ("the label is closed").

| Use | Snapshots | Count | Last label closes |
|---|---|---|---|
| Train | 2010-03-01 to 2011-03-28 | 57 | 2011-04-27 |
| Validation | 2011-05-02 to 2011-05-30 | 5 | 2011-06-29 |
| Test, frozen | 2011-07-04 to 2011-08-01 | 5 | 2011-08-31 |
| Live replay | 2011-09-05 to 2011-11-07 | 10 | 2011-12-07 |

The first snapshot is exactly 90 days after the data starts, so every window is full. The model goes live on 2011-09-05, and all test labels are closed by then. The live weeks are only for Part 4 and the projects. Nobody tunes on them.

**Model:** scikit-learn. `LogisticRegression` on scaled features and `HistGradientBoostingClassifier`. **Score:** log loss, lower is better, plus the buy-again rate among the 100 lowest. **Honest baseline:** the training buy-again rate in the customer's recency bucket (0-6, 7-29, 30-59, 60-89 days). The same customer appears in many weeks, so ranges come from resampling customers, not rows.

**Faults:** the bad month mixes the real autumn with faults that we inject. Always call them injected.

### Cut from the old folder

- `07*`, `08*` (architect tracks), `11*` (interview banks), interview parts of `04b` and all of `05`'s career advice: course 11.
- `06d` phases 13, 15, 16, `06e`, `00` study habits: dropped.
- `12` to `12h` (cloud), Docker, Compose, Kubernetes, GitOps, `03` week 3, `06c` phase 9: course 9.
- `03` weeks 1 and 2, `06` phases 2 to 4, `10` (GPU memory, distributed training, compression, deep learning track): courses 5, 6 and 11.
- `04` LLM stack, `04b` vector databases, `06b`, judges in `06f`: courses 7 and 8. Prompt **releases** stay, in 10.27.
- `09*` (eight invented company scenarios): course 11. Keep only the "what is reversible?" question, in 10.18.
- Kafka, Flink and streaming features: course 3.

## 2. Writers

All start together.

| Writer | Lessons |
|---|---|
| A. Start | 10.1, 10.2, 10.3 |
| B. Data | 10.4, 10.5 |
| C. Pipelines | 10.7, 10.8 |
| D. Features | 10.9, 10.10, 10.11 |
| E. Gates | 10.12, 10.13, 10.14 |
| F. Release | 10.16, 10.17, 10.18 |
| G. Watching | 10.19, 10.20, 10.21 |
| H. Reacting | 10.22, 10.23, 10.24 |
| I. Rules and prompts | 10.26, 10.27 |
| J. Projects 1 and 2 | 10.6, 10.15 |
| K. Projects 3 and final | 10.25, 10.28 |

## 3. Which lesson owns which idea

| Idea | Owner |
|---|---|
| The dataset, time line, closed labels, baseline | 10.1 |
| Seeds, locked environment, config, reruns | 10.2 |
| Runs, comparing runs, luck of the best run | 10.3 |
| Content hashes, data versions | 10.4 |
| Data rules at the door | 10.5 |
| Steps, graph, cache keys | 10.7 |
| Schedules, retries, idempotence, backfills | 10.8 |
| Event time against known time, as-of join | 10.9 |
| Training-serving skew | 10.10 |
| Offline and online store, freshness | 10.11 |
| Behaviour tests, slices, the model gate | 10.12 |
| Model package, registry, alias, rollback command | 10.13 |
| What runs on each change, CI secrets | 10.14 |
| Batch or online, the prediction service | 10.16 |
| Shadow | 10.17 |
| Canary, stop rule | 10.18 |
| Prediction log, service signals, percentiles | 10.19 |
| Drift tests (PSI, KS) | 10.20 |
| Late labels, quality estimates without labels | 10.21 |
| Which alarms ring, and how often | 10.22 |
| When to retrain, feedback loops | 10.23 |
| Incidents, restore drills, reviews | 10.24 |
| Model record, approvals, audit, law | 10.26 |
| Prompt and LLM setup as a release | 10.27 |
| Log loss, calibration theory, A/B tests, power | course 4 (old 08, 12, 17) |
| Test sets, Wilson ranges, paired tests, judges | 7.3 |
| Three-sigma limits, running total (CUSUM), mix changes, answer cache, what never to log | 7.27 |
| SLO design, cost at scale, ML platforms for many teams | course 11 |

## 4. Shared code

Importing a file must not start anything. Times are pandas `Timestamp`, without a time zone. Files are read from `10-mlops/code/data/`.

**`shop_lab.py` (A, 10.1).** Used by nearly everyone.

```python
FEATURES = ["days_since_order", "orders_30d", "orders_90d", "spend_90d",
            "returns_90d", "items_per_order", "is_uk"]
SPLITS = {"train": ("2010-03-01", "2011-03-28"), "valid": ("2011-05-02", "2011-05-30"),
          "test": ("2011-07-04", "2011-08-01"), "live": ("2011-09-05", "2011-11-07")}

load_orders(path="data/online_retail_II.xlsx") -> pd.DataFrame
snapshot(orders, as_of) -> pd.DataFrame
make_rows(orders, split) -> pd.DataFrame
train_model(rows, kind="boosting", seed=0, **params) -> fitted sklearn pipeline
predict(model, rows) -> np.ndarray
log_loss(y, p) -> float
baseline(train_rows, rows) -> np.ndarray
break_orders(orders, fault, start) -> pd.DataFrame
```

- `load_orders`: one row per invoice line. Columns `invoice` (str), `stock_code` (str), `quantity` (int), `time`, `price` (float, pounds), `customer` (nullable `Int64`), `country` (str), `cancelled` (bool). It removes the overlap of the two sheets, keeps lines without a customer, and saves a Parquet copy.
- `snapshot`: one row per customer with a purchase in the 90 days before `as_of`. Columns `customer`, `as_of`, then `FEATURES`. Uses only lines with `time < as_of` and a known customer. `spend_90d` is purchases minus cancellations. Orders count distinct uncancelled invoices. `returns_90d` counts distinct cancelled invoices.
- `make_rows`: all Mondays of a split, plus `label`: 1 if an uncancelled purchase falls in `[as_of, as_of + 30 days)`.
- `predict`: chance of buying again, one per row. `log_loss` clips p at 1e-6.
- `break_orders`: a changed copy. `"pence"` multiplies `price` by 100, `"no_customer"` empties `customer` for all non-UK lines, `"late_day"` drops all lines of each Sunday. Only lines from `start` on change.

**`tracker_lab.py` (A, 10.3).** `log_run(params: dict, metrics: dict, tags: dict, folder="runs") -> str` writes `runs/<id>.json` and returns the id. `load_runs(folder="runs") -> list[dict]`, each with `id`, `time`, `params`, `metrics`, `tags`. Example: `log_run({"kind": "boosting"}, {"valid_log_loss": 0.5}, {"data": key})`.

**`data_store_lab.py` (B, 10.4).** `put(path, store="store") -> str` copies a file into the store and returns its SHA-256 hex key. `get(key, target, store="store") -> None` checks the hash while restoring.

**`data_checks_lab.py` (B, 10.5).** `check_orders(new, reference) -> list[str]`: one plain sentence per broken rule, an empty list if clean. Both arguments come from `load_orders`.

**`pipeline_lab.py` (C, 10.7).** `Step(name, func, inputs, params)`: `func(*input_paths, out_path, **params)` writes one file, and `inputs` holds file paths or names of earlier steps. `run(steps, folder="cache") -> dict` maps each step name to `{"path": str, "cached": bool}`.

**`gate_lab.py` (E, 10.12).** `gate(old_model, new_model, rows, slices=("is_uk",), seed=0) -> dict` with `passed` (bool), `reasons` (list of str) and `scores` (dict). `old_model` may be `None`; then the new model must beat the reference predictions passed as `rows["baseline"]`.

**`registry_lab.py` (E, 10.13).** `Registry(folder="registry")` with `add(model_path, record: dict) -> int` (new version number), `point(alias, version, who, why)`, `resolve(alias) -> int`, `path(version) -> str`, `record(version) -> dict`, `undo(alias, who, why) -> int`, `history() -> list[dict]`. Example: `reg.point("champion", 3, "sam", "passed gate")`.

**`canary_lab.py` (F, 10.18).** `Sprt(p_ok, p_bad, alpha=0.05, beta=0.20)` with `update(failed: bool) -> str`, one of `"go on"`, `"stop"`, `"promote"`. `in_canary(customer, share, salt) -> bool`, always the same answer for one customer and salt.

**`prediction_log_lab.py` (G, 10.19).** `log_predictions(rows, p, version, path="predictions.jsonl") -> None` writes one line per row: `prediction_id`, `customer`, `as_of`, `version`, `features` (dict), `p`. `read_log(path="predictions.jsonl") -> pd.DataFrame`, features as columns.

**`drift_lab.py` (G, 10.20).** `psi(reference, current, edges) -> float`; `edges` are the inner bin limits, computed on the reference. `ks(a, b) -> float`. `permutation_p(a, b, stat, rounds=1000, seed=0) -> float`.

**`late_labels_lab.py` (G, 10.21).** `closed(log, now, days=30) -> pd.DataFrame` keeps rows with `as_of + days <= now`. `add_labels(log, orders) -> pd.DataFrame` adds `label`.

## 5. The lessons

Every script uses the running example unless stated. Lessons show no output. Experiments end with `> Run it yourself: python <file>` and how to read each outcome.

### Part 1. From notebook to something repeatable

**10.1 A notebook is not a product** · `01-a-notebook-is-not-a-product.md`, `code/shop_lab.py` · 01, 02b (week 4 evaluation)
- Open: a random split puts one customer's June row in training and July row in test.
- Cover: the decision the model serves, a snapshot, features before a moment, label after it, closed labels, why a gap must separate train and validation.
- By hand: a customer orders on days 3, 40 and 95. Snapshot on day 91: 51 days since the last order, two orders in 90 days, label 1. A row from day 91 closes on day 121.
- Experiment: random split against time split, both against the recency baseline. If the model does not beat it, ship the baseline.

**10.2 The same result twice** · `02-the-same-result-twice.md`, `code/repeat_lab.py` · 01 week 1
- Open: a colleague runs the notebook and gets another score.
- Cover: one command, a frozen config, a lock file (uv), seeds and what they do not fix (threads, library versions, hardware), a run fingerprint = hash of code commit, config, data and lock file.
- By hand: (0.1 + 0.2) + 0.3 and 0.1 + (0.2 + 0.3) differ in the last digit. Set a tolerance, do not demand equal bits.
- Experiment: change one suspect at a time and compare predictions, not only the score.

**10.3 Tracking experiments** · `03-tracking-experiments.md`, `code/tracker_lab.py` · 01 week 2
- Open: "final_v2_best" with no way to tell which data or settings made it.
- Build the tracker: one JSON file per run. What belongs in a run: fingerprint, settings, scores, the reason for trying it.
- Main idea: the best of many runs is partly lucky. By hand: 20 settings that are truly equal to the old one, each tested at 5%: 1 − 0.95^20 = 64% chance that at least one looks better.
- Tool: MLflow tracking with SQLite, then the same run logged there.
- Experiment: 20 settings chosen on validation, the winner scored once on test.

**10.4 Data versions** · `04-data-versions.md`, `code/data_store_lab.py` · 01 week 3
- Open: the March model cannot be rebuilt, because a file was overwritten after late cancellations arrived.
- Cover: a name from the content, not from a person; a store plus small pointer files in Git; when a hash changes but the meaning does not (row order, Parquet writer version).
- By hand: 24 monthly files of 2 MB. A full copy per day for 30 days is 1,440 MB. If only the newest file changes, the store holds 48 + 29 × 2 = 106 MB.
- Tool: DVC with a local remote. Explain that it also stores whole files, so splitting by month is your job.
- Breaks: deleting a customer's data on request against "never change history".

**10.5 Data checks at the door** · `05-data-checks.md`, `code/data_checks_lab.py` · 02 (tests), 02b
- Open: the workbook has two sheets whose dates may overlap in December 2010. Check the overlap (section 7) before you state it.
- Cover: checks on shape, on values, on whole batches (row count, missing share), on time (newest line).
- By hand: 10,000 lines, normally 22% without a customer (example). One standard deviation is √(.22 × .78 / 10,000) = 0.41 points, so three-sigma is 23.2%.
- Build `check_orders`. Tool: Pandera for a table schema.
- Experiment: the three faults of `break_orders`. A clean month must pass.
- Breaks: `drop_duplicates` also deletes honest repeated lines.

**10.6 Project 1: a model anyone can rebuild** · `06-project-rebuild.md`, `code/project_rebuild/` · 01 beginner project
- Uses `shop_lab`, `tracker_lab`, `data_store_lab`, `data_checks_lab`.
- One command: checked data to stored data key to model to tracked run. Then a second person rebuilds it from the run id alone.
- Pass mark: predictions on the test rows equal within 1e-9 on the same machine, and a change in data, code or settings changes the fingerprint. Blank report form.

### Part 2. Pipelines, features and gates

**10.7 A pipeline that skips work** · `07-a-pipeline-that-skips-work.md`, `code/pipeline_lab.py` · 02 week 2, 01 (`dvc.yaml`)
- Open: one script does everything.
- Cover: steps with declared inputs and outputs, sorting the graph, a cache key = hash of step code, settings and input contents.
- By hand: steps load 1, features 6, train 10, report 2 minutes, 19 in total. New training setting: 12 minutes. A comment in the features code: features reruns (6), its output is the same, so train and report are skipped.
- Build the runner. Tool: `dvc repro` on the same four steps.
- Breaks: an undeclared input, `now()` inside a step, a helper module that the key does not see.

**10.8 When a run fails halfway** · `08-when-a-run-fails-halfway.md`, `code/reruns_lab.py` · 02 week 2
- Open: Monday's job dies after writing half the scores. Someone starts it again, and some customers are called twice.
- Cover: retries for passing faults only, writing to a temporary name and renaming, replace by date instead of append, the run's date as an argument, backfills, late runs.
- By hand: six steps that each fail 5% of the time: 1 − 0.95^6 = 26% of runs fail. One retry with independent faults: 1 − 0.9975^6 = 1.5%.
- Build a tiny scheduler that fills missing Mondays. Kill it at random points: the final files must match an undisturbed run.
- Tool: the same flow in Prefect.

**10.9 The join that must not see the future** · `09-point-in-time-join.md`, `code/as_of_join_lab.py` · 02 week 1
- Open: joining the customer table's current values onto old snapshots.
- Main idea: two clocks. **Event time**, when it happened. **Known time**, when our system had it. Filter by known time.
- By hand: customer 7, spend values: 100 (event 1 May, known 1 May), 60 (event 6 May, known 9 May). Snapshots on 4, 8 and 10 May get 100, 100, 60. Event time alone gives 60 on 8 May, which is a leak.
- Build the join in plain Python with binary search, then `pandas.merge_asof`, then SQL (DuckDB `ASOF JOIN`).
- Experiment: latest value, event time, known time. The set has no known time, so simulate a delay of 3 days and say so.

**10.10 Same name, different number** · `10-training-serving-skew.md`, `code/skew_lab.py` · 02 week 1, 03b
- Open: `spend_90d` in the notebook subtracts cancellations. The service, written by another team in SQL, does not.
- By hand: purchases of £120 and £80, the second one cancelled. Training sees 120, the service 200. With a weight of 0.004 per pound and no other terms, the chance is 61.8% against 69.0%.
- Cover: four sources: two codes, different freshness, defaults for missing values, different library versions.
- Build a skew check: recompute logged features later with `snapshot` and compare row by row, with a tolerance and a share of mismatches per feature.

**10.11 Do you need a feature store?** · `11-feature-stores.md`, `code/feature_store_lab.py` · 02 (Feast), 03b week 5, 05 project 3
- Open: a service must answer in milliseconds and cannot scan 90 days of orders per request.
- Cover: offline history and online latest value, filling one from the other, maximum age, what to do when a value is too old.
- By hand: a nightly job that takes 2 hours serves values between 2 and 26 hours old, 14 on average. 5,000 customers × 7 features × 8 bytes = 280 kB, so a table in memory is enough here.
- Build it with SQLite in under 100 lines. Tool: Feast.
- Decision: 3 cases, including "a table and one function".

**10.12 Is the new model good enough?** · `12-the-model-gate.md`, `code/gate_lab.py` · 02 (tests), 02b
- Open: the overall score went up and small customers got worse. By hand: 90% of rows go from .80 to .82 accuracy, 10% from .50 to .36. Overall: .770 to .774.
- Cover: known cases, directions that must hold, changes that must not matter, slices, speed. The gate's rule: not worse than the old model by more than a margin, with a range from resampling customers.
- Careful: "more orders should raise the chance" is an assumption about the shop.
- Experiment: four bad models (shuffled labels, leaked label, one feature in pence, trained on two weeks) and one good one. Which test catches which? The leaked one passes score checks: this is the lesson.

**10.13 The registry** · `13-the-registry.md`, `code/registry_lab.py` · 02 weeks 2-3
- Open: "Which model made last Monday's list?"
- Cover: package = model + feature code version + input schema + environment + data key. Versions never change; aliases move. An append-only history answers "who, when, why".
- By hand: replay a history of five alias moves with one undo, and find the champion on a given date. Show why "previous" kept as a second alias breaks after two undos.
- Safety: a pickle file runs code when loaded. Load only from your own store, check the hash, prefer skops.
- Tool: MLflow registry with aliases (stages are deprecated).

**10.14 What runs on every change** · `14-ci-cd-for-models.md`, `code/changes_lab.py` · 02 week 3
- Open: normal tests are green, and the release is broken because the **data** changed, not the code.
- Cover: three triggers (code, data, time) and what each must test. Small fixture data for pull requests, full training on merge or at night, a release that is only an alias move.
- By hand: 20 pull requests a week, full training 40 minutes, small check 3. Always full: 800 minutes. Small per request plus full every night: 60 + 280 = 340.
- Build a function from changed paths to jobs, and test it. Tool: one complete GitHub Actions file, with pinned actions, least permissions, and no secrets for outside pull requests.

**10.15 Project 2: from new data to a registered model** · `15-project-pipeline.md`, `code/project_pipeline/` · 02b medium project
- Uses `shop_lab`, `data_checks_lab`, `pipeline_lab`, `gate_lab`, `registry_lab`.
- A dated run: check, features, train, gate, register.
- Pass mark: a rerun does nothing, a broken week stops before training, a worse model is registered but not promoted, one command undoes a promotion. Blank report form.

### Part 3. Release

**10.16 A list or a service?** · `16-batch-or-online.md`, `code/service_lab.py` · 01 week 4, 03b week 4
- Open: the team built an API for a list that is needed once a week.
- Cover: batch, on request, on event. Choose by how fast the input changes and who waits. Startup loading, health against readiness, input checks, a time limit and a fallback answer.
- By hand: 8 requests a second at 50 ms each keep one worker 40% busy.
- Build a FastAPI service that resolves `champion`, reads features by customer, returns version and prediction id.

**10.17 Shadow: run it, do not use it** · `17-shadow.md`, `code/shadow_lab.py` · 06g
- Open: the new model passed the gate and then crashed on a customer without a country.
- Cover: copying requests, never blocking the user, no side effects, joining by prediction id, comparing decisions as well as scores.
- By hand: 1,000 customers, each model picks 100, they share 70. So 30 leave and 30 enter.
- Main limit: shadow shows that it runs and where it differs. It cannot show that it is better until labels close. Here nothing depends on the prediction, so late labels can judge both.

**10.18 A canary with a stop rule** · `18-canary.md`, `code/canary_lab.py` · 06g, 03b
- Open: "we looked at the dashboard for an hour and it seemed fine".
- Cover: who is in the canary (by customer, fixed), the size, what is measured, and when to stop. Rollback is easy for a list not yet sent and impossible for a call already made.
- By hand, size: failures 1% normally, 3% is bad. For 5% false alarms (one-sided) and 80% power: 6.185 × (.0099 + .0291) / .02² = 603 requests in each group. At 100 canary requests an hour: about 6 hours. To see a 1-in-100 fault at least once with 95% chance: 299 requests.
- Peeking five times at 5% gives up to 23% false stops if the looks were independent.
- Build the sequential test (SPRT). A failure adds ln 3 = 1.099, a success adds ln(.97/.99) = −0.0204. Stop above ln 16 = 2.773, promote below ln(.2/.95) = −1.558. So 3 failures stop it if there were at most 25 successes, and 77 clean requests promote it.
- Limits: the normal rate is assumed known, failures independent. Tool: Argo Rollouts, described, with a link to course 9. Is the new model *better*? That is an A/B test, course 4.

### Part 4. The first bad month

**10.19 What to write down** · `19-the-prediction-log.md`, `code/prediction_log_lab.py` · 01 (observability), 06c phase 10
- Open: a customer complains about a call three weeks ago, and nobody can say why the model chose them.
- Cover: the prediction log (id, time, version, features as served, answer, fallback used). What never to log: 7.27. Service signals: traffic, errors, time, and for batch jobs "did it run, how many rows, how old is the data".
- By hand: server A has 900 requests of 100 ms, server B 100 requests of 1,000 ms. The average of their 95th percentiles is 550 ms. The true one is 1,000 ms. Add up histogram buckets, never average percentiles.
- Build the log and a histogram. Tool: Prometheus client.

**10.20 Did the data move?** · `20-drift.md`, `code/drift_lab.py` · 02b, 06g
- Open: a dashboard has seven red features and the model is fine.
- By hand, PSI: shares .5/.3/.2 become .4/.3/.3: −.1 × ln .8 + .1 × ln 1.5 = 0.0223 + 0.0405 = 0.063.
- By hand, KS: {1,2,3} against {4,5,6} gives 1.0, the maximum. Yet 2 of 20 regroupings are as extreme, so p = 0.10: too little data.
- Main idea: PSI has noise. With 10 bins and 200 rows on each side, no change at all gives about 9 × (1/200 + 1/200) = 0.09 on average. The rule "0.1 is a warning" ignores size.
- Experiment: quiet weeks, real autumn, then `"pence"` and `"no_customer"`. Compare with last week **and** with the same weeks of 2010.
- Breaks: an empty bin. With an expected share of 5%, clipping at 1e-6 adds 0.54 to PSI and 1e-4 adds 0.31.
- Tool: Evidently report. A moved input is a reason to look, not proof of harm.

**10.21 Is it still right?** · `21-late-labels.md`, `code/late_labels_lab.py` · 02b, 04b
- Open: on Monday the chart shows that quality collapsed. It counted customers whose 30 days are not over as "did not buy".
- By hand: 40% buy within 30 days. If purchases were spread evenly, after 10 days only 13.3% have.
- Cover: closed rows only, the price (a 30-day delay), early signals such as a 7-day label checked against the old model's own history.
- Estimating without labels: predictions .9, .8, .3, .6 with a cut at .5 have an expected accuracy of (.9 + .8 + .7 + .6)/4 = 0.75. This trusts the model's own chances, so it cannot see a changed relation between features and label.
- Experiment: live weeks replayed day by day: estimate, early label, true score.

**10.22 Alarms people still read** · `22-alarms.md`, `code/alarms_lab.py` · 02b, 06c
- Open: 7 features tested weekly at 5%. By hand: 1 − .95^7 = 30% of quiet weeks ring if features were independent.
- By hand: 52 weeks, 2 with a real fault, 90% found, 5% false: 1.8 true and 2.5 false alarms, so 42% of alarms are real.
- Cover: ring for damage (late list, missing rows, wrong counts), put causes on a dashboard, one owner and one first step per alarm, slow against fast alarms. CUSUM: link 7.27, do not teach again.
- Build an alarm table as code, replay it on validation and test weeks to set limits, then on the live weeks with faults. Score: faults found, days needed, false alarms.

**10.23 When to retrain** · `23-when-to-retrain.md`, `code/retrain_lab.py` · 02 (CT), 02b
- Open: drift started an automatic retrain on data in pence.
- By hand: ageing costs £30 more each week, a retrain costs £240. Average weekly cost for a cycle of T weeks: 240/T + 15(T − 1). T = 3: 110, T = 4: 105, T = 5: 108. Best: √(2 × 240/30) = 4.
- Cover: by calendar, by score, by drift; all history or a recent window; closed labels make even a fresh model 30 days old.
- Feedback: if the team calls the customers and they return, the label is changed by the model. Keep a small random group uncalled, and say what it costs.
- Experiment: replay retraining every 1, 4 and 13 weeks and never, on expanding and 26-week windows, from training and validation time only. Report the difference to "never" with a customer range.
- Every retrain passes the 10.12 gate on newer closed rows, and beats the old model on the **same** rows.

**10.24 The bad Monday** · `24-incidents.md`, `code/incident_lab.py` · 06d phase 14, 04b
- Open: prices arrive in pence. The team rolls the model back, and nothing improves, because the model was never the fault.
- Cover: stop the damage, then find the cause. Order: what changed (data, code, model, world)? A decision table: roll back the model, hold the list, use last week's list, use the baseline.
- By hand: fault starts Monday 26 September 00:00, is noticed Wednesday 5 October 09:00, contained at 09:40. Two Monday lists are wrong, so up to 200 calls. Time to notice: 9 days 9 hours. Time to contain: 40 minutes.
- Repair: fix, backfill (10.8), rescore, decide whether to tell customers, and keep bad rows out of training.
- Restore drill: can you rebuild the champion from backups, and how long does it take?

**10.25 Project 3: replay the bad month** · `25-project-bad-month.md`, `code/project_bad_month/` · 05 project 1 (idea only)
- Uses `shop_lab`, `data_checks_lab`, `registry_lab`, `prediction_log_lab`, `drift_lab`, `late_labels_lab`.
- Ten live Mondays, one at a time. A sealed file picks faults and dates by seed.
- Pass mark: faults found within one list, at most two false alarms, no broken week in training, an incident note per fault. Blank report form.

### Part 5. More than one model

**10.26 The model's file** · `26-the-model-record.md`, `code/model_record_lab.py` · 04b phase 5, 06d phase 12
- Open: a new manager asks who owns the model, what it may be used for, and who said yes.
- Cover: a record made from the registry and runs, not typed by hand; use and forbidden use; limits; approval by risk.
- By hand: wrong among those flagged: 12 of 80 in one group, 9 of 30 in another. 15% against 30%, with Wilson ranges 9 to 24% and 17 to 48%.
- Law, short and dated, with "ask a lawyer": EU AI Act dates after the 2026 change, and what a high-risk system must document.
- Build a function that refuses promotion when a field is missing, old or unsigned.

**10.27 Releasing a prompt** · `27-releasing-a-prompt.md`, `code/prompt_release_lab.py` · 06f
- Closes the critical gap in `docs/course-gap-audit.md`. Open: someone fixes a comma in a prompt on Friday, and the parser fails.
- Main idea: the released thing is a **bundle**: prompt, model name, settings, output schema, tool and index version.
- Cover: immutable versions, labels, a local copy when the registry is down, the full test set on every change (tests and judges: 7.3, 7.11), a model swap by the provider, a canary per conversation, not per message.
- By hand: a label is cached for 60 seconds and traffic is 2 requests a second. After a rollback, up to 120 requests still use the bad prompt.
- Build the bundle registry in plain Python with a fake model. Tool: MLflow prompt registry.

**10.28 Final project: ready for Monday** · `28-final-project.md`, `code/final_project/` · 04, 05
- The reader brings a second model: either "how much will the customer spend in 30 days" on the same data, or their own small dated set with a clear licence.
- Everything whole: rebuild, checks, pipeline, gate, registry, shadow, canary, log, alarms, drill, record.
- Must include one thing left out on purpose, with the reason.
- Pass mark: a stranger rebuilds it from the README, survives one surprise fault, and finds who approved it.

## 6. Mistakes in the old material

| Where in `31-mlops/` | Problem |
|---|---|
| `01` "Loading Models from MLflow" | Loads by stage (`MODEL_STAGE=Production`). `02` itself says stages are deprecated. Use aliases. |
| `01` MLflow server | Listens on `0.0.0.0` with no login. Use 127.0.0.1. |
| `02` promotion script | Called atomic, but makes two writes. A crash between them loses the way back, and a second undo returns to the bad version. |
| `02` skew story | "A real example": no source. |
| `02b` PSI | "Above 0.25 = significant drift" ignores sample size, and the 1e-6 clip makes one empty bin ring alone. |
| `02b` loop | Drift starts retraining directly. See 10.23. |
| `02b` Evidently code | `target` and `prediction` are not declared that way in the current docs. Classification uses `BinaryClassification`. |
| `02b` | "Tree ensembles are typically uncalibrated": too broad for boosting trained on log loss. Measure it. |
| `02b` tools | whylogs, lakeFS, Seldon, MinIO: do not build on them. lakeFS and Seldon use the Business Source License, MinIO's repository is archived, whylogs had its last push in January 2025, NannyML its last release in July 2025. Teach the idea only. |
| `03b` stream job | The sorted-set member is `time:amount`, so two equal purchases in one second count once. Values are never refreshed for a customer who stops buying. |
| `06g` Argo comment | "2 breaches → abort" with `failureLimit: 2`. The limit is the number of failures *allowed*. Check the docs. |
| `09` | Treats SR 11-7 as current. Superseded in April 2026. |
| `04b` | Colorado's AI Act is listed as law. It was repealed and replaced by SB 26-189 (planned for 1 January 2027). Leave it out. |

## 7. Facts to check

Read on 23 December 2026 from PyPI, GitHub or the page named. Open the docs again before you use an API.

- **Free licence, active:** MLflow 3.19.0 (Apache-2.0), DVC 3.67.1 (Apache-2.0, last release March 2026, repository now `treeverse/dvc`), Prefect 3.9.9, Dagster 1.13.35, Airflow, Feast 0.69.0 (all Apache-2.0), Pandera 0.37.1 (MIT), Evidently 0.7.23 (Apache-2.0, last push September 2026), scikit-learn 1.10.0 (BSD, needs Python 3.12), skops 0.16.0 (MIT), FastAPI 0.168.4 (MIT), prometheus-client 0.27.0, Argo Rollouts (Apache-2.0).
- **MLflow and scikit-learn (E):** the main branch saves models as skops by default outside Databricks. Check your version, and whether our pipeline needs `skops_trusted_types`.
- **Dataset (A, B):** the UCI page lists column names that may differ from the workbook (`Invoice`, `Price`, `Customer ID`). The overlap between the two sheets (early December 2010) is from memory: find a source, or word both as something the reader checks. `load_orders` accepts both spellings. Do not download the file. For overlap, cut the first sheet where the second begins.
- **EU AI Act (I):** Regulation (EU) 2026/1744, in force since 27 July 2026, moves stand-alone high-risk duties to 2 December 2027 and those inside products to 2 August 2028. Confirm on EUR-Lex; start from the [Parliament page](https://www.europarl.europa.eu/legislative-train/package-digital-package/file-digital-omnibus-on-ai).
- **US banks (I):** [SR 26-2](https://www.federalreserve.gov/supervisionreg/srletters/sr2602.htm) (17 April 2026) supersedes SR 11-7. Check its scope before you quote it.
- **Evidently (G):** [data definition](https://docs.evidentlyai.com/docs/library/data_definition). Use `Report` and `DataDriftPreset`.
- **Argo Rollouts (F):** [analysis](https://argo-rollouts.readthedocs.io/en/stable/features/analysis/), for `failureLimit`.
