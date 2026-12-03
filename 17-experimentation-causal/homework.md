# Homework: Course 17, Experimentation & Causal Inference

One block per lesson. Read the lesson first, then do the task.

## 01. Why Experiment?

Lesson: [01-why-experiment.md](01-why-experiment.md)

Reproduce the confounding demo above, then vary the strength of self-selection. Replace `adopts = rng.random(n) < engagement` with `adopts = rng.random(n) < engagement**k` and sweep `k` from 0 (adoption independent of engagement) up to 4 (strong self-selection). For each `k`, print both the naive gap and the randomized estimate. Watch the randomized estimate stay glued near 0.05 while the naive gap swings around. Write one sentence explaining why only one of the two numbers depends on `k`.

## 02. Designing an A/B Test

Lesson: [02-designing-an-ab-test.md](02-designing-an-ab-test.md)

Build an MDE-vs-sample-size curve. For a 10% baseline, loop the target conversion from 10.2% up to 13% in small steps and, for each, compute the required n per arm with `NormalIndPower().solve_power`. Plot n against the MDE. You should see the cost explode as the MDE shrinks toward zero. Then annotate the point matching a sample size you could realistically collect in two weeks, and read off the smallest effect that experiment could actually detect. Write one sentence on what that means for a team that wants to "detect any improvement."

## 03. Running and Analyzing

Lesson: [03-running-and-analyzing.md](03-running-and-analyzing.md)

Take the conversion example that came back non-significant (540 vs 500 out of 5,000). Build its 95% confidence interval for the difference in proportions by hand, using the *unpooled* standard error `sqrt(p1(1-p1)/n1 + p2(1-p2)/n2)`. Confirm the interval straddles zero, consistent with p = 0.19. Then, keeping the rates fixed at 10.8% and 10.0%, re-run `proportions_ztest` with the sample size growing from 5,000 to 50,000 per arm and watch the p-value fall below 0.05. Write one sentence explaining why the *same* 0.8 pp effect flips from non-significant to significant purely by adding users — and what that says about reading significance without an MDE.

## 04. Pitfalls

Lesson: [04-pitfalls.md](04-pitfalls.md)

Extend the peeking simulation to compare fixes. Keep the "no real effect" setup, but add a naive Bonferroni-style guard: only reject if p < 0.05/20 at any peek (since you peek up to 20 times). Measure the new false-positive rate — it should drop back toward 5%. Then bake in a *real* effect (make arm `b` draw from `normal(0.1, 1)`) and compare how quickly the naive fixed-n test versus the Bonferroni-guarded peeker detects it. Write two sentences on the power cost you paid for the freedom to peek.

## 05. Causal Inference Basics

Lesson: [05-causal-inference-basics.md](05-causal-inference-basics.md)

Draw the DAG for this scenario and identify what to control for. A hospital finds that patients who receive a new drug die *more* often than those who don't. You suspect the drug is given preferentially to the sickest patients. Sketch nodes for `severity`, `drug`, and `death`, add the arrows your story implies, and name the backdoor path. Is `severity` a confounder, mediator, or collider? Then argue in two sentences why comparing raw death rates is misleading and what adjustment set the backdoor criterion prescribes. Bonus: modify the lesson's binning code so `severity` (not engagement) is the confounder and confirm adjustment reverses the naive conclusion.

## 06. Observational Methods

Lesson: [06-observational-methods.md](06-observational-methods.md)

Take the propensity-score dataset and stress-test the "no unmeasured confounding" assumption. Add a third confounder that drives both treatment and outcome — say `risk_tolerance` — but then fit the propensity model on *only* `age` and `income`, omitting it. Compare the IPW estimate to the true effect and watch the bias reappear. Then include `risk_tolerance` in the propensity model and confirm the estimate snaps back near the truth. Write two sentences explaining why the omitted confounder broke IPW, and connect it to the backdoor criterion from lesson 05.

## 07. Uplift and ML

Lesson: [07-uplift-and-ml.md](07-uplift-and-ml.md)

Using the meta-learner dataset, build a simple uplift curve. Sort users by predicted τ̂(x) descending. Then, sweeping a treatment fraction from 0% to 100%, compute the cumulative incremental gain if you treated the top-ranked fraction — approximate it by, within the treated-fraction cohort, taking (mean Y of actually-treated) − (mean Y of actually-control) scaled by the cohort size. Plot this against the straight diagonal you'd get from random targeting. Confirm the model's curve bows above the diagonal, and read off how much of the total incremental gain the top 20% of users captures. Then flip to targeting the *bottom* 20% and note the negative gain — the sleeping dogs — and write one sentence on what that implies for a naive "treat the most likely buyers" campaign.
