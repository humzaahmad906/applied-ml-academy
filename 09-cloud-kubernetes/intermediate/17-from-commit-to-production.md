# 9.17 From Commit to Production

An example. On Friday two changes to the shop are merged, three minutes apart. Both pipeline runs are green. An hour later the shop still shows the old fault, although its repair was merged last.

The slower run finished second, and it put the older version back. Nobody can say which version is live, because the image is called `latest`.

A **pipeline** is a program that carries a change from a commit to production. Here every step did what it was told. What is missing are rules for the way.

By the end you will be able to:

- build an image once, and move the same digest from test to production
- have a plan reviewed before it is applied, and say when an approved plan is worth nothing
- keep two runs from overtaking each other
- give each stage only the rights that it needs
- go back in minutes, and say what cannot go back

**You need:** digests from [9.6](../beginner/06-images.md) and [9.8](../beginner/08-project-model-image.md), plans and state from [9.11](../beginner/11-infrastructure-as-code.md), and roles for CI from [9.15](15-secrets-and-keys.md). From course 1: pull requests ([1.17](../../01-python-software-engineering/beginner/17-github-and-pull-requests.md)), and jobs and steps in GitHub Actions ([1.22](../../01-python-software-engineering/intermediate/22-automatic-checks.md)). **Time:** about 3 hours. **Cost:** none.

The code is [`code/pipeline_lab.py`](../code/pipeline_lab.py), and the workflow is [`code/pipeline_lab.yaml`](../code/pipeline_lab.yaml). The script was checked on toy input. The workflow was written from the documentation and **never run on GitHub**. The linked pages were read on 24 December 2026.

## 1. Two things travel

A change can be one of two kinds, and often it is both:

- **The service.** New code becomes an image. What travels is a digest.
- **The infrastructure.** A new queue or a wider role becomes a plan. What travels is that plan.

The same rules hold for both.

## 2. Build once

In the simplest pipeline, the test stage and the production stage each build the image from the commit. In [Project 1](../beginner/08-project-model-image.md) you built one commit twice and compared the digests. Usually they differ. Times go into the files, and a base image may have changed in between. So production gets an image that nobody has started before.

The rule: **build once, write down the digest, and hand that digest from stage to stage.**

![One build gives digest c2. Test and production start the same c2. An older digest leads back without a build.](../images/one-digest.svg)

But test and production are not equal. Something must differ, but not the image:

| | Same in both? | Where it is written |
|---|---|---|
| The image | same digest | the output of the build |
| The version of the model | same, or you tested another service | next to the digest, in the record of the release |
| The address of the database | different | a setting of the stage |
| The number of copies | different | a setting of the stage |

The first two are *what we ship*, and the last two are *where it runs*. For any new value, ask: "If this differed between test and production, would my test still mean something?" If not, it belongs to the first group. And if you find `if stage == "production"` in the code, that branch runs for the first time in front of your customers.

## 3. What each stage proves

A stage that only starts the container proves little. Three questions are cheap, and each finds something else:

1. **Does it start?** Wait until `/ready` says 200.
2. **Does a known request get the known answer?** This finds a wrong model, a missing scaling step, or a package that calculates differently.
3. **Is a forbidden request refused?** For our service: a row with 29 numbers must get 422. For a service with logins: a request without one must be refused.

For question 2 you need an answer that you know without asking the service. The lab uses a toy model with one weight of 1 and all others 0, so the prediction is the sigmoid of the first number. Send $\ln 3$ there:

$$
\frac{1}{1 + e^{-\ln 3}} = \frac{1}{1 + \frac{1}{3}} = \frac{3}{4}
$$

The toy checks the image. In a real stage, mount the real model, and store one row with its answer from the day of the training.

Production gets the same three questions, and then real requests. Lesson [9.25](25-logs-metrics-traces.md) shows which signals to watch. Whether the *model* is good is another gate, in lesson [10.18](../../10-mlops/intermediate/18-ci-cd-for-models.md).

## 4. The plan is the review

For the infrastructure, the plan says beforehand what will happen.

**On a pull request,** the pipeline runs `terraform plan` with a role that can only read, and shows the result to the reviewer. Deleted lines are easy to miss in a code diff. In the plan, look first for the word "destroy".

**After the merge,** the pipeline plans once more, against the state of this moment, and saves the plan to a file. A person approves this plan. Then `terraform apply FILE` carries out exactly the saved steps. It [does not ask](https://developer.hashicorp.com/terraform/cli/commands/apply): for Terraform, handing over the file *is* the approval. So the question must come from your pipeline, before that line.

Why plan twice? The first plan answers "do we want this change?". Until the merge, other changes may go out. Only the second plan describes what will really happen.

### An old plan is worth nothing

Suppose two plans are open, and both are approved:

- Plan 1 adds a queue called `work`, changes a tag, and removes a role.
- Plan 2 adds a queue called `mail`. It was made at the same time, from a branch that knows nothing of plan 1.

Plan 1 is applied. Plan 2 was made for a state that no longer exists. So plan again with the code of that branch. That code does not contain the queue `work`, so the new plan would **destroy** it. The approval was for a harmless "1 to add".

So Terraform numbers its states, and a saved plan belongs to one of them. Its [guide to automation](https://developer.hashicorp.com/terraform/tutorials/automation/automate-terraform) recommends that only one plan is open at a time. In the script, `Gate` does the same with a `serial`:

```python
def apply(self, number):
    chosen = self.plans[number]
    if not chosen["approved"]:
        raise PermissionError(f"plan {number} has no approval")
    if chosen["serial"] != self.serial:
        raise ValueError(f"plan {number} was made for state {chosen['serial']}, "
                         f"and the state is now {self.serial}: plan again")
    self.serial += 1            # before the work: an apply that dies halfway has changed the state too
    apply(chosen["steps"], chosen["config"], self.state_path, self.cloud)
```

The serial has a limit. It changes when *Terraform* writes the state, and not when a colleague clicks in the console. Keep the time between plan and apply short.

**A plan file can hold secrets.** It contains the configuration, the state and the variables, and sensitive values are [saved in cleartext](https://developer.hashicorp.com/terraform/cli/commands/plan). Store it where only the apply job can read it, and delete it afterwards.

## 5. One lane

Back to Friday:

| Change | Starts | Needs | Live at |
|---|---|---|---|
| A, older | 10:00 | 12 min | 10:12 |
| B, newer | 10:03 | 5 min | 10:08 |

From 10:12 on, production runs the older A, and no error appears anywhere.

There are two repairs:

- **One lane.** Only one run at a time. B waits until A is finished, and is live at $10{:}12 + 5 = 10{:}17$.
- **Refuse older.** Both run side by side. Before A goes live, it asks which version is there now. That one is newer, so A stops. B is live at 10:08.

The second is faster, but you must build it: production has to know its version, and the check must still let you go back on purpose. The first is one line on GitHub, a [concurrency group](https://docs.github.com/en/actions/how-tos/write-workflows/choose-when-workflows-run/control-workflow-concurrency):

```yaml
concurrency: {group: ship}
```

One run works, and at most one waits. If a third arrives, it takes the place of the one that waits, and that one is cancelled. For releases this is what we want: the newest commit contains the older ones. If each run must happen, `queue: max` lets up to 100 wait.

### Where the lane must begin

It is tempting to put the group only on the deploy job. Work it out. Let A need 10 minutes for build and test, and B 3. The deploy takes 2 minutes for each.

1. B reaches the lane at 10:06, finds it empty, and is live at 10:08.
2. A reaches it at 10:10, finds it empty again, and is live at 10:12.

The lane was never busy, and the older A wins as before. GitHub's page says why: the order is the time at which each one *started waiting* on the group. So put the group on the **whole workflow**, as in our file.

The price: a run that waits for an approval holds the lane. A forgotten approval stops every later release, the repair included.

## 6. Rights

Whoever controls the pipeline can change production. In lesson 9.15, the subject of a signed token said which job may take a role. Now use this for three roles:

| Role | Trusts the subject | May |
|---|---|---|
| `plan` | `repo:team/shop:pull_request` | read |
| `test` | `repo:team/shop:ref:refs/heads/main` | change the test system |
| `production` | `repo:team/shop:environment:production` | change production |

Nobody has approved the code in a pull request yet, and its author can also edit the workflow file in it. So ask "what could any workflow do with this subject?", and not "what does mine do?"

### By hand

Somebody finds the exact subjects annoying and gives the role `production` the pattern `repo:team/shop:*`. Which roles accept each job now?

| Subject of the job | `plan` | `test` | `production` with `*` |
|---|---|---|---|
| `repo:team/shop:pull_request` | yes | no | **yes** |
| `repo:team/shop:ref:refs/heads/try` | no | no | **yes** |
| `repo:team/shop:ref:refs/heads/main` | no | yes | **yes** |
| `repo:team/shop:environment:production` | no | no | yes |

Every pull request now holds all rights of production, before any review. Nothing looks broken, because the real release works too. Only a test with a subject that must be refused finds it.

Three more points:

- Newer repositories have numbers in the subject (lesson 9.15). Print yours, do not copy ours.
- **The environment is a name until you protect it.** A pull request can write `environment: production` into its own workflow. In the settings of the environment, allow only the branch `main`. No pull request can change that rule.
- **Reading is also a right.** The role `plan` reads the state, and the state can hold secrets. Whoever can open a pull request from inside the repository can print them.

## 7. The approval

On GitHub, an **environment** can have [up to six reviewers](https://docs.github.com/en/actions/reference/workflows-and-actions/deployments-and-environments), people or teams. One of them is enough. You can forbid people to approve a run that they started. On the Free, Pro and Team plans, required reviewers work only in public repositories. By default an administrator may bypass the rule, and you can switch that off.

An approval after one second is not a review. Write down what the reviewer must see:

1. **What changes:** the plan, with the number of destroys. For an image, the list of commits between the live digest and the new one.
2. **The two digests:** the one that is live, and the one that comes.
3. **The way back:** which digest, which command, and what will *not* come back.

If the third line is empty, the answer is no. And if nobody ever says no, better checks and a careful start with a few users ([lesson 10.22](../../10-mlops/intermediate/22-canary.md)) may be worth more than the button.

## 8. Drift

In a bad night somebody opens a firewall rule by hand, in the console. That can be right. The mistake is to forget it. So let a job make a plan every morning:

```bash
terraform plan -detailed-exitcode -input=false
```

| Exit code | Meaning | What happens |
|---|---|---|
| 0 | no difference | nothing |
| 1 | the plan failed | somebody repairs the job today, because now you see nothing |
| 2 | there are differences | an entry on the list for the day |

Code 2 does not ring a phone. The system works, only the description is wrong. A shell script treats 2 like any other failure, so handle it by name.

Then decide, for each difference: **write it into the code, or take it back.** Ask first who did it and why. Never apply only to make the list quiet: the change may be what keeps the shop alive. And as in lesson 9.11, a plan shows only what the state knows. A new role made by hand appears in none.

## 9. Small steps, and back

Suppose 5% of all changes are bad, and independent of each other. How often is a release bad?

| Changes in the release | Chance that at least one is bad | Suspects |
|---|---|---|
| 1 | 5% | 1 |
| 5 | $1 - 0.95^5 = 22.6\%$ | 5 |
| 20 | $1 - 0.95^{20} = 64.2\%$ | 20 |

Twenty small releases bring as many bad changes as one large one. But each failure has one suspect, and going back takes away one change and not twenty.

**How to go back:**

- **The service** goes back to the old *digest*. No build is needed, so it takes minutes, and it is the image that ran yesterday. Then also revert the commit. Otherwise the next merge brings the fault back.
- **The infrastructure** goes back by a new commit and a new plan, with a review like any other. That plan may say "destroy" too.
- **Deleted data does not go back.** For a bucket or a database, the way back is a copy that you have tested, made *before* the release.

Practise it on a quiet day.

## 10. Push or pull

Here the pipeline *pushes*: it holds a role and changes the cloud from outside. In a cluster the arrow can be turned around. A program inside reads the git repository and *pulls* the change in. No outside system needs rights in the cluster, and drift is repaired all the time. This is **GitOps**, in lesson [9.23](23-serving-on-kubernetes.md). The rules stay: one digest, a review, a way back.

## 11. The lab

### Part 1: on your laptop

> Run it yourself: `python code/pipeline_lab.py`

Before you run it, write down three things: what is live at 10:15 with changes A, B and C under each rule (C starts at 10:05 and needs 4 minutes), which roles a pull request may take, and the steps of the second plan after the first was applied.

- **Your times for "one lane" are different:** you probably let B run. C arrives while B waits, and takes its place.
- **A subject has more roles in the loose column than you expected:** read the pattern with the `*` again.
- **The replanned code destroys something:** this is section 4. The branch was behind. The repair is to bring the branch up to date, not to approve.

Then remove the check of the serial in `Gate.apply`, print the state, and see what the old plan did.

### Part 2: on GitHub

"Production" here is only a job. It starts your image on GitHub's machine, asks the three questions, and ends. **No cloud is touched, and nothing stays online.**

**Cost:** none. In a public repository, [GitHub's standard machines](https://docs.github.com/en/billing/concepts/product-billing/github-actions) and [public packages](https://docs.github.com/en/billing/concepts/product-billing/github-packages) are free.

**Warning:** a public repository is public, with its logs and its images. Put no secret, no private data and no real address in it.

**No GitHub account?** Part 1 is enough. Read the workflow, and say for each job where its digest comes from. Nothing later needs this repository.

**Set up.** Make a new, empty public repository, and copy these files into it:

```text
.github/workflows/ship.yaml      (this is code/pipeline_lab.yaml)
code/model_service/              (the whole folder, with .dockerignore)
code/pipeline_lab.py
code/mini_terraform.py
code/iam_lab.py
```

Before the first push, open the settings and create the environment `production`. Add yourself as a reviewer, and allow only the branch `main`. The order matters: if a workflow names an environment that does not exist, GitHub [creates it without any protection](https://docs.github.com/en/actions/how-tos/deploy/configure-and-manage-deployments/manage-environments). Leave self-review allowed, because you are alone here.

**Read the file.** Two places carry the lesson:

```yaml
      - env: {TOKEN: "${{ github.token }}", DIGEST: "${{ inputs.digest || needs.build.outputs.digest }}"}
        run: |
          [[ "$DIGEST" =~ ^sha256:[0-9a-f]{64}$ ]] || { echo "not a digest"; exit 1; }
```

Both stages take the digest of the build, or an old one that you type in. With an old one, the build is skipped. The `[[ ... ]]` line refuses a tag or any other text. The value comes in through `env`, so it cannot become part of the command.

```yaml
    steps: *check
```

Production repeats the steps of the test. `&check` gives the list a name, and `*check` uses it again. So the two stages cannot drift apart.

**Now do four things:**

1. **Push, and wait at the gate.** The run stops before `production`. Compare the digest in the summary of the build with the one in the summary of the test. Then approve. All three digests must be equal.
2. **Watch the lane.** Change a comment in `app.py` and push it. While that run is busy or waits for you, push two more commits, one after the other. The first of the two should wait, and then be cancelled when the second arrives. If all three run side by side, the group is missing, or it stands on a job.
3. **Go back.** Copy the first digest. Under *Actions*, choose the workflow, then *Run workflow*, and paste it. The build should be skipped. Measure the time from your click to the green production job, once for this and once for a normal push. Try the word `latest` as input too: the test stage must refuse it.
4. **Hunt for names that can move.** Search your repository for `latest`, then for every name without a digest or a commit. You should find the tag of the base image in the `Dockerfile`, and `ubuntu-24.04`, which GitHub updates. For each, pin it or say why you accept it.

**Delete everything.** First delete the package: your profile, *Packages*, the package, *Package settings*. Then delete the repository in its settings. Afterwards both pages must say 404 when you open them without a login.

## 12. Where it breaks

- **The test stage builds its own image.** Often it hides in a line such as `docker compose up --build`.
- **The check asks only `/live`.** Our service answers there without a model.
- **A green run that nobody can link to a commit.** Write the commit into the image as a label, as our build does, and the digest into the record of the run.
- **The way back needs something that is gone.** Version 8 removes a setting. Version 7, to which you want to return, cannot start without it. Use the order for a column in a table ([lesson 3.33](../../03-data-engineering/intermediate/33-shipping-a-pipeline.md)): add, move the readers, and remove a release later.
- **The registry cleaned up.** A rule deletes images that are older than 30 days, and with them the digest to which you want to return. Keep each digest that is live, or was live recently.
- **The way back waits in the lane.** In an emergency your manual run stands behind a slow normal one, and a new merge can even take its place. Cancel the run in front, and stop merging until the shop is healthy.

## Exercises

**1. By hand.** A starts at 10:00 and needs 12 minutes, B starts at 10:03 and needs 5, C starts at 10:05 and needs 4. What is live at 10:15 with "all at once", and what with one lane?

<details>
<summary>Answer</summary>

All at once: B at 10:08, C at 10:09, A at 10:12. So A, the oldest.

One lane: A is live at 10:12. C has taken the place of B in the line, starts at 10:12 and is live at 10:16. So at 10:15 it is still A, but one minute later it is C, and it stays C.
</details>

**2. Three locks.** The plan says "1 to destroy", and it is a bucket with data. It was applied. Which three things could have stopped it?

<details>
<summary>Answer</summary>

The person who approved it, by reading the number of destroys. `prevent_destroy` on the bucket, from lesson 9.11, as long as the block itself is still in the code. And a rule that reads the plan by machine and refuses to destroy a bucket, as in lesson [9.37](../advanced/37-rules-for-many-accounts.md).
</details>

**3. Every morning.** The morning plan ends with 2. The difference is always the same tag, which a tool for cost reports writes on each resource. What do you do?

<details>
<summary>Answer</summary>

Decide who owns the tag. Either your code writes it, or you tell Terraform to ignore changes to this one tag. If you leave it, the day with a real difference looks like every other day.
</details>

**4. Harder.** Release 8 no longer needs the setting `PRICE_FILE`, and the same release removes it from the settings of production. An hour later you go back to the digest of release 7, which stops at its start if the setting is missing. What happens, and which order would have been safe?

<details>
<summary>Answer</summary>

The old image finds no value and never becomes ready. The way back is closed, although the digest is still there.

Safe: release 8 stops reading the setting, and the setting stays. When nobody wants to return to release 7 any more, a later release removes it.
</details>

## Check yourself

<details>
<summary>"We tested commit abc, and we deployed commit abc." Why is this not enough?</summary>

Two builds of one commit usually give two images. Only the same digest in both stages says that the tested thing was shipped.
</details>

<details>
<summary>The concurrency group is on the deploy job only. What can still go wrong?</summary>

An older run with a slow build reaches the lane after the newer one has left it, and puts the old version back.
</details>

## Summary

- Build once and hand the digest from stage to stage. The image is the same everywhere, the settings are not.
- A person approves the plan that will be applied. After any other apply, that plan is worth nothing.
- One lane for the whole run, or a check that refuses an older version. Otherwise the slowest run wins.
- One role per stage, tied to an exact subject. The code of a pull request is not approved yet.
- Release small changes, go back by digest, and know beforehand what cannot go back.

**Next: [9.18 Project 3: Private Batch Scoring](18-project-batch-scoring.md).** You join the parts so far into one private system. You write down what it would cost to forget it, and you take it down again.

## Further reading

- HashiCorp, [Running Terraform in automation](https://developer.hashicorp.com/terraform/tutorials/automation/automate-terraform). Plan and apply on two machines, and why only one plan should be open.
- GitHub, [Control the concurrency of workflows and jobs](https://docs.github.com/en/actions/how-tos/write-workflows/choose-when-workflows-run/control-workflow-concurrency). The exact rules for who waits and who is cancelled.
