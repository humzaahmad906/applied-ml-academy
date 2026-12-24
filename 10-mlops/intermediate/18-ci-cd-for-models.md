# 10.18 What Runs on Every Change

It is Monday morning. All tests are green, as they have been for two weeks. Nobody has touched the code. And the new list is nonsense.

What changed? On Saturday, the export that writes the order file switched prices from pounds to pence. The weekly job trained on them and put the new model live. The tests could not see it, because the tests run when **code** changes, and no code changed.

A normal program is made from code. A model is made from code *and* data, and it gets old while both stand still. So there are three reasons to run something, and each needs its own tests.

By the end you will be able to:

- say which checks belong to a code change, a data change and the passing of time
- test training code in minutes, without real data
- build a function that turns changed files into jobs, and find links that it forgot
- read a complete GitHub Actions file for a model, and defend each permission in it
- release a model without training anything on release day

**You need:** the gate ([10.16](16-the-model-gate.md)), the registry ([10.17](17-the-registry.md)), and the idea of CI: a clean machine that runs your checks on each pull request, from lesson 1.22 (Checks that run by themselves). **Time:** about 2 hours with the lab.

The code is [`code/changes_lab.py`](../code/changes_lab.py), and the workflow is [`code/model_ci.yml`](../code/model_ci.yml). The workflow was written from the documentation, never run.

## 1. First try: train everything, every time

The safest rule seems to be: for each pull request, train the full model and run the gate. Let us count. All numbers here are examples.

- 20 pull requests a week
- 40 minutes for a full run: check the data, train, gate
- 3 minutes for a small check on a little invented data

Always full: $20 \times 40 = 800$ minutes a week.

Small on each request, and one full run every night: $20 \times 3 + 7 \times 40 = 60 + 280 = 340$ minutes.

Better still, each author now waits 3 minutes for an answer, not 40. People who wait 40 minutes start something else, or merge without looking.

**What do we pay?** A fault that only shows in full training is found at night, after the merge. With 20 requests in 5 working days, about 4 changes share one night, and any of them can be the cause. Try the version after the second one. If it is good, the fault is in the last two, otherwise in the first two. One more run decides. Two full runs, 80 minutes, find one change out of four.

So this is a trade: quick answers for everybody, against a slower search on the rare bad night. It works only because **merging does not release anything**. A bad change on `main` costs time. It does not reach a customer.

## 2. Three triggers

| What happened | What may be broken | What to run |
|---|---|---|
| **Code changed** | the logic of a feature, the training script, the service | unit tests, small training on invented data |
| **Data changed** | units, missing days, a new meaning of a column | data checks, full training, the gate |
| **Time passed** | the world: the model describes last spring | full training, the gate, and monitoring |

People call the first row **continuous integration** (CI). Making each tested result ready to release is **continuous delivery** (CD). Training again by data or by clock is often called **continuous training** (CT).

Now look at Monday's fault again. A unit test cannot find it, however good it is. The code is correct: it adds up the prices it gets. Only a check of the *new data* against the old can see it ([lesson 10.6](../beginner/06-data-checks.md)), and it must stand *before* training. The gate comes later, and it may not notice: if training and scoring rows are both in pence, the model fits its rows well.

### Make a data change visible

A code change has a name, its commit. A data change needs one too, or you cannot ask "since when?". We have the tool already: the content key from [lesson 10.5](../beginner/05-data-versions.md). There are two ways to use it.

- **The key is in Git.** A small file, `data/orders.key`, holds the key of the training data. New data means a pull request that changes this file. Somebody sees it, and `git log` shows when it happened. This fits data that changes a few times a year.
- **The key is in the run.** The nightly job takes the newest data, computes the key and writes it into the model's record. No pull request, no waiting. This fits our shop, where new orders arrive every day. The checks must then do the work of the reviewer.

Either way, the thing that you release is a pair: **this commit with this data key.** The same commit with other data is another model.

## 3. Testing training code without real data

Pull requests use a small invented data set, called a **fixture**. It is part of the repository, so everybody can run the tests, and no real customer is in it.

A fixture is good when you know the right answer *without* running the code. Take one customer and two orders: £120 on 3 January, and £80 on 4 January. The second is returned the day after. On 10 January, `spend_90d` must be 120, there is one return, and the last order was 6 days ago (4 January to 10 January).

```python
def test_a_returned_order_does_not_count_as_spend():
    line = {"stock_code": "A", "customer": 7, "country": "United Kingdom"}
    orders = pd.DataFrame([
        {**line, "invoice": "1", "quantity": 12, "price": 10.0, "time": "2011-01-03", "cancelled": False},
        {**line, "invoice": "2", "quantity": 8, "price": 10.0, "time": "2011-01-04", "cancelled": False},
        {**line, "invoice": "C2", "quantity": -8, "price": 10.0, "time": "2011-01-05", "cancelled": True},
    ]).astype({"customer": "Int64", "time": "datetime64[ns]"})
    row = snapshot(orders, "2011-01-10").iloc[0]
    assert row["spend_90d"] == 120
    assert row["returns_90d"] == 1
    assert row["days_since_order"] == 6
```

Write such a test for each rule that somebody could reasonably get wrong: returns, a line without a customer, an order exactly at midnight on the Monday, a customer whose last order was 91 days ago.

The second kind of test runs the whole path once, on invented orders:

```python
def test_train_save_load(tmp_path):
    rows = make_rows(toy_orders(customers=80), "train")
    model = train_model(rows)
    before = predict(model, rows)
    joblib.dump(model, tmp_path / "model.joblib")
    after = predict(joblib.load(tmp_path / "model.joblib"), rows)
    assert np.array_equal(before, after)
    assert before.min() >= 0 and before.max() <= 1
    assert before.std() > 0.01        # not the same answer for everybody
```

There is no `assert score < 0.6` here. Eighty invented customers say nothing about quality. This test proves that the pipe has no holes: columns fit, the model trains, the file loads. Whether the water is good is the gate's question, on real rows.

## 4. From changed files to jobs

A typo in the documentation does not need a training run. So a small function chooses. It reads the list of changed files and returns the jobs.

```python
RULES = [
    ("docs/*", set()),
    ("*.md", set()),
    ("tests/*", {"unit", "small_train", "service"}),
    ("service/*", {"service"}),
    ("features/*", {"small_train", "service", "gate"}),
    ("training/*", {"small_train", "gate"}),
    ("config/*", {"small_train", "gate"}),
    ("data/*.key", {"gate"}),
]

def rule_for(path, rules=RULES):
    for pattern, jobs in rules:
        if fnmatchcase(path, pattern):
            return jobs
    return EVERYTHING                      # we do not know this file, so we take no risk
```

The last line matters most. A table is written on one day, and the project grows afterwards. Somebody adds `tools/export.sh`, and no rule fits. If the default were "run nothing", new files would never be tested, and nobody would notice. **When you do not know, run everything.** The library versions in `uv.lock` fall into this case on purpose: a new scikit-learn can change every model.

Jobs also need other jobs. The gate needs a trained model, which needs checked data. `with_needs` adds them, so a rule only names the last job in a chain.

Then the trigger has its say. A pull request loses the jobs that touch real data, even if a rule asks for them. They run after the merge, or at night. A manual start only releases.

### The table forgets

Here is a mistake that is easy to make. The first version of the table had this line:

```python
("features/*", {"small_train", "gate"}),
```

It looks right: features are used in training. But the service computes features as well. It imports `features/spend.py`. A change there can break the service, and the service tests would not run.

You cannot see this by reading the table. But Python files say what they import. So we state a rule *about* the table:

> If file U imports file F, then a change in F must start every job that a change in U starts.

`forgotten` checks it. It reads all files, finds their imports with the `ast` module, and compares:

```python
for user, source in sorted(files.items()):
    for changed in sorted(imports_of(source, files)):
        lost = with_needs(rule_for(user, rules)) - with_needs(rule_for(changed, rules))
        if lost:
            missing.append((changed, user, sorted(lost)))
```

For our first table, `user` is `service/app.py` with the jobs `service` and `unit`. `changed` is `features/spend.py` with `small_train`, `unit`, `gate`, `full_train` and `data_checks`. The difference is `service`. That is the missing link.

Checking direct imports is enough. If the rule holds from A to B and from B to C, it holds from A to C.

The function has limits. It does not see a file that is *read* and not imported, such as a settings file or an SQL query. That is one more reason why the nightly run ignores the table and always does the full work.

## 5. The workflow file

Now the real thing, in pieces. You know jobs, steps and `needs` from lesson 1.22. Each fact below was read in the [GitHub documentation](https://docs.github.com/en/actions/reference/workflows-and-actions/workflow-syntax) on 23 December 2026.

### When

```yaml
on:
  pull_request:
  push:
    branches: [main]
  schedule:
    - cron: "17 2 * * *"
  workflow_dispatch:
    inputs: ...
```

`schedule` is our nightly run, at 02:17 UTC. We avoid the full hour, because [GitHub may delay or even drop scheduled jobs](https://docs.github.com/en/actions/reference/workflows-and-actions/events-that-trigger-workflows) when many start at once. In a public repository, schedules also stop after 60 days without activity. So "no red mail" does not mean "it ran". Something outside must ask whether last night's model exists ([lesson 10.26](26-alarms.md)). `workflow_dispatch` is a button, which we use for the release.

GitHub has a built-in filter, `paths:`, that starts a workflow only for some files. We do not use it. If a required check belongs to a workflow that the filter skipped, the check [stays "pending" and blocks the merge](https://docs.github.com/en/pull-requests/collaborating-with-pull-requests/collaborating-on-repositories-with-code-quality-features/troubleshooting-required-status-checks). So our workflow always starts, and its first job chooses.

### Choose

```yaml
      - id: jobs
        env:
          EVENT: ${{ github.event_name }}
          BASE: ${{ github.event_name == 'pull_request' && 'HEAD^1' || github.event.before }}
        run: |
          ...
            git diff --name-only --no-renames -z "$BASE" HEAD > "$RUNNER_TEMP/changed"
          ...
          python3 tools/changes_lab.py --trigger "$EVENT" < "$RUNNER_TEMP/changed" >> "$GITHUB_OUTPUT"
```

For a pull request, GitHub checks out a merge of your branch into `main`. Its first parent, `HEAD^1`, is `main` itself, so the difference is exactly what the request changes. After a push, `github.event.before` is the commit that `main` was on.

`--no-renames` lists both names of a moved file. Without it, git shows only the new one, and moving `features/spend.py` to `docs/` would look like a change in the documentation. `-z` separates the names with a zero byte, because a file name may contain spaces and even line breaks. The script prints only job names of its own, never a file name, so a strange file name cannot write an extra line into the output.

### Full training, away from strangers

```yaml
  train-and-gate:
    needs: [choose, unit]
    if: needs.choose.outputs.gate == 'true'
    environment: training
    concurrency:
      group: training
    permissions:
      contents: read
      id-token: write
```

A pull request contains code that nobody has read yet. Whoever writes it decides what runs. So the question for every job is: **what could a hostile version of this code reach?**

- `permissions` at the top of the file says `contents: read`. No job can write to the repository. Only two jobs add `id-token: write`, which lets them ask GitHub for a signed note and swap it for a short-lived cloud login (lesson 9.15, Secrets and keys). No password is stored.
- `environment: training` is a named set of rules in the repository settings. There you allow only the branch `main`. The cloud role accepts only jobs from this environment. Copy the exact form of that rule from [GitHub's page](https://docs.github.com/en/actions/reference/security/oidc): in repositories created after 15 July 2026, the note also carries ID numbers, and a rule from an older guide will not match.
- `concurrency` lets one training run at a time. A second one waits. If a third arrives, it [replaces the waiting one](https://docs.github.com/en/actions/reference/workflows-and-actions/workflow-syntax). We want the newest code, so that is right.

Our script never chooses this job for a pull request. **That is not the protection.** The request can change the script, and the workflow file as well. The lock must be in a place that the request cannot edit: the environment's branch rule and the trust policy of the cloud role. The script only saves time.

For a pull request from a copy of the repository (a *fork*), GitHub [passes no secrets](https://docs.github.com/en/actions/reference/workflows-and-actions/events-that-trigger-workflows), and the token can only read. There is another trigger, `pull_request_target`, that does have access. Do not use it to run the stranger's code. That hands over exactly what the rule protects.

### Pinned actions

```yaml
      - uses: actions/checkout@3d3c42e5aac5ba805825da76410c181273ba90b1 # v7.0.1
```

The long number is a commit, which cannot be moved to other code, as a tag can. This matters more here than in lesson 1.22, because these jobs can read customer data and write models. GitHub now ranks a [lockfile for workflows](https://docs.github.com/en/actions/reference/security/secure-use) above pinning by hand, because it also covers the actions that your actions use.

### One check to require

The last job, `all-checks`, is the only one that you mark as required. A skipped job counts as a success on GitHub, so it must ask *why* the small training was skipped:

```bash
test "$SMALL" = "success" || { test "$SMALL" = "skipped" && test "$WANTED" = "false"; }
```

Skipped is fine only if the first job said that it was not needed.

## 6. A release trains nothing

Some teams train, test and release in one job. The release on Friday trains again, "to have fresh data", and ships a model that nobody has tested. The gate passed *another* file.

We keep two steps apart:

1. **Every night:** check, train, gate, register. The result is version 24, with the gate's answer in its record. Nothing is live yet.
2. **Release:** move `champion` to 24. That is all.

Between the two, the file does not change by one byte. The registry's hash shows it. And a release that only moves an alias can be undone just as fast.

![Three triggers start different steps. Changed code runs unit tests. Changed data or a new night runs data checks, training and the gate, and stores a version. A separate step moves the alias.](../images/three-triggers.svg)

Nothing right of the line trains, so the file that was tested is the file that goes live.

```yaml
  release:
    if: needs.choose.outputs.release == 'true' && github.ref == 'refs/heads/main'
    environment: production
    steps:
      ...
      - env:
          VERSION: ${{ inputs.version }}
          WHY: ${{ inputs.why }}
          WHO: ${{ github.actor }}
        run: uv run python -m shop.release --version "$VERSION" --who "$WHO" --why "$WHY"
```

The environment `production` can have **required reviewers**: the job waits until one of them agrees. You can also forbid people to approve their own release. Check your plan first: on the Free, Pro and Team plans, required reviewers [work only in public repositories](https://docs.github.com/en/actions/reference/workflows-and-actions/deployments-and-environments).

The inputs go through `env` and stand in quotes. If you wrote `${{ inputs.why }}` directly into the command, GitHub would paste the text into the script *before* it runs, and a "reason" could contain a command.

`shop.release` must refuse a version whose record says that the gate failed. Otherwise a tired person with a button can walk around everything above.

**Should a person press the button at all?** Ask what a mistake costs and how fast you can go back. A wrong weekly list means up to 100 useless calls, which cannot be taken back. A look at the gate's report takes minutes. So a person is cheap here. With 50 releases a day, nobody reads the reports, and an automatic release with a canary ([lesson 10.22](22-canary.md)) would be more honest.

## 7. The lab

> Run it yourself: `python code/changes_lab.py`

First, on paper: for each of the six changes in the function `lab`, write down the jobs you expect, once for a pull request and once for a push to `main`. Then compare.

- **A new data key shows no job on a pull request.** That is not a bug. Invented data cannot test real data, and real data is not allowed there. In the workflow, `unit` runs always, so the request still gets a check. The full run comes right after the merge. If you find that too late, a person with access can train on their branch by hand before they approve.
- **A documentation change costs nothing.** If yours starts jobs, look at the *order* of the rules. The first pattern that fits decides.
- **The first table has a missing link, and the repaired one has none.**

Then point it at your own project. Read your `.py` files into a dictionary from path to text, write your rules, and call `forgotten`. For each link that it reports, decide: is the rule wrong, or should that import not exist? A service that imports training code is often the second.

Last, attack the workflow in a private test repository, with invented data only. Open a pull request that breaks a feature, one that only changes a text, and one in which you edit the script so that it chooses `train-and-gate`. The first must be blocked, and the second must be free to merge. The third must be stopped by the environment. If it is not, your lock is in the wrong place.

## 8. Where it breaks

- **Green tests, bad data.** This is where we started. Tests check code. Only a check on the data, before training, checks data.
- **The nightly run fails, and nobody reads the mail.** After two weeks the "newest" model is two weeks old. One named person looks at a failed night on the same day.
- **A flaky training test.** The seed is fixed, but the test still fails now and then, because threads add numbers in another order. Compare with a tolerance ([lesson 10.3](../beginner/03-the-same-result-twice.md)), and never answer with "run again until it is green".
- **The fixture grows old.** The real data got a new column in March, the fixture did not, and the tests still pass. When a data check finds something new, copy its *shape* into the fixture with invented values.

## Exercises

**1. By hand.** Of the 20 weekly requests, 4 change the features or the training code. After each of these merges, a full run of 40 minutes starts at once, and the nightly runs stay. How many minutes a week? What did you buy?

<details>
<summary>Answer</summary>

$20 \times 3 + 4 \times 40 + 7 \times 40 = 60 + 160 + 280 = 500$ minutes. Each risky merge now has a full run of its own, so you know which change was at fault, without a search. (If a merge arrives while another waits, the workflow skips the older one, and two changes share a run.)
</details>

**2. Which trigger?** Name the trigger and the first check that should notice: (a) a colleague changes "90 days" to "60 days" in a feature. (b) All orders of one Sunday are missing. (c) A competitor opens, and customers slowly leave.

<details>
<summary>Answer</summary>

(a) Code. A unit test with an order 75 days ago. (b) Data. A check on the number of lines per day, before training. (c) Time. No test before release can see it. Monitoring on closed labels does ([lesson 10.25](25-late-labels.md)).
</details>

**3. Find the hole.** A project uses this rule: `("sql/*", {"unit"})`. The feature code reads `sql/spend.sql` at run time. Does `forgotten` report it? How do you protect yourself?

<details>
<summary>Answer</summary>

No. The file is read, not imported. Give `sql/*` the same jobs as `features/*`, or delete the rule, so that the default "everything" applies. The nightly run would find a fault as well, but only after the merge.
</details>

**4. Repair it.** What is wrong with this job?

```yaml
  release:
    if: github.event_name == 'pull_request_target'
    permissions: write-all
    steps:
      - uses: actions/checkout@v7
        with:
          ref: ${{ github.event.pull_request.head.sha }}
      - run: python train.py && python release.py --why "${{ github.event.pull_request.title }}"
```

<details>
<summary>Answer</summary>

It runs a stranger's code (`head.sha`) in a job with secrets and full write access. It puts the title, which the stranger wrote, straight into a command. It trains during the release, so it ships a file that no gate has seen. No environment asks for approval, and the action is not pinned. Delete it, and use the two steps from section 6.
</details>

**5. Harder.** Write a test that fails when a new folder is added to the project and no rule names it. Why is this useful, although unknown files already start everything?

<details>
<summary>Answer</summary>

Collect the first part of each path from `git ls-files`. For each, test whether any pattern in `RULES` fits one of its files, and fail with the folder's name if not. Keep a short list of folders that you leave to the default on purpose.

The default is safe but slow. Without this test, the project slides back to "always full", one folder at a time.
</details>

## Check yourself

<details>
<summary>All tests are green and no code changed. How can a new model still be bad?</summary>

The data changed, or the world did. The model is made from both, and code tests look at neither.
</details>

<details>
<summary>Why must the small training test not demand a good score?</summary>

It runs on a few invented customers. Its score says nothing about quality and moves for no reason. The test proves that the steps fit together.
</details>

<details>
<summary>Your script never picks the training job for pull requests. Why is that not enough?</summary>

The pull request can change the script and the workflow. The lock must be outside: a branch rule on the environment, and a cloud role that accepts only that environment.
</details>

## Summary

- Code, data and time are three triggers. Each needs its own checks.
- Pull requests get small, invented data and no access. Full training runs on `main` and at night.
- Turn changed files into jobs with a tested function. Unknown files start everything.
- Protect real data with rules that a pull request cannot edit.
- Release the exact file that passed the gate, by moving an alias.

**Next: [10.19 Project 3: From New Data to a Registered Model](19-project-pipeline.md).** You put the checks, the pipeline, the gate and the registry together into one dated run.

## Further reading

- GitHub, [Secure use reference](https://docs.github.com/en/actions/reference/security/secure-use). Script injection, untrusted code, pinning.
- GitHub, [Events that trigger workflows](https://docs.github.com/en/actions/reference/workflows-and-actions/events-that-trigger-workflows). What each trigger may see. Pages checked on 23 December 2026.
