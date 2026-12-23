# Border decisions between courses

These settle ideas that appear in more than one plan. They win over the plans. "Recap" means at most one short paragraph and a pointer.

| Idea | Taught in full | Others |
|---|---|---|
| Momentum, Adam with bias correction, by hand on small surfaces | 2.16 | 5.4 recaps the update, then spends its depth on AdamW, schedules, warm-up and comparing optimisers on a network |
| Softmax gradient p - y, stable log-sum-exp | 2.23 | 5.3 recaps, then does batches as matrices and a full network |
| What an interval and a p-value mean, bootstrap, permutation tests | 2.25, 2.26 | 4.7, 4.23, 7.3, 10.12 use them |
| PCA, SVD | 2.8, 2.9 | course 4 only uses them |
| Idempotence in data loads, task graphs, retries of tasks, backfills | 3.5, 3.22 | 10.8 recaps, then covers what is special for models: half-trained models, stale features, a rerun that changes the model |
| Retries with growing waits, client side | 1.24 | 11.5 covers what retries do to a whole system; 8.8 only for agent actions; 9.13 only for queues |
| History tables and as-of lookups in SQL and pandas | 3.19 | 10.9 recaps, then covers event time against known time and building training rows |
| Rule checks, quarantine, data contracts, schema change | 3.23 | 10.5 recaps, then covers checking a batch against the data the model was trained on |
| Streaming features for a model (for example a count over the last ten minutes) | 3.27 | 10.11 covers when a model needs them |
| Reliability diagrams, Brier score, recalibration | 4.11 | 10.21 and 11.9 recap and apply |
| Forecast ranges, conformal ranges | 4.19 | |
| Sample size and power | 4.22 | 10.18 only what a canary needs |
| Saving and loading a checkpoint in PyTorch | 5.9 | 9.20 resuming a job on a cluster; course 6 checkpoints of a model split over GPUs; 11.15 how often to save |
| Training on many GPUs (DDP, FSDP and the rest) | course 6 | 9.20 only the cluster side. The course 9 plan names course 5 for this: it is course 6 |
| Recurrent networks, LSTM, where attention came from | course 6 | course 5 names them in one line |
| Model behind HTTP | 9.6 the container and process side; 10.16 list or service, and the prediction service | 1.25 teaches web APIs without a model |
| tmux, rsync, systemd | 9.2 | course 1 names them in one line |
| Percentiles and what to log for each prediction | 10.19 | 11.3 why waiting grows; 9.22 collecting metrics on servers |
| Shadow and canary | 10.17, 10.18 | 9.17, 9.21, 9.25 only how traffic is split; 11.20 parity for a whole migration |
| Break-even of a machine against a price per request | 9.15 | 11.17 full unit cost and payback |
| Writing prompts 7.2b; live quality alarms 7.27 | course 7 | 10.27 a prompt as a versioned release |

## Pointing at other lessons
- Lessons in your own course and in course 7: real relative links.
- Lessons in any other course: plain words, always in this form: "lesson 4.11 (Calibration)". No link. They will be turned into links later. `docs/agents/all-lessons.md` lists every number and title.

## Code
- A project that lives in a subfolder of `code/` and imports shared files starts with: `sys.path.insert(0, str(Path(__file__).resolve().parents[1]))`.
- scikit-learn: write for version 1.8, which is `C` in `LogisticRegression`. If the current docs show a different name, say so in one sentence.
- The plans sometimes still say "run" or "compare". Write the lab for the reader to run. You do not run it.
