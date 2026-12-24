# 11.28 Shared Platforms and Shared GPUs

Three engineers spend a year on a machine learning platform. It trains models, stores them, serves them and draws graphs. At the end of the year, three product teams use it. The other teams have looked at it, and went on with what they had.

The software works. Was it worth a year of three people? We do that sum first. Then we turn to the most expensive thing teams share: GPUs.

By the end you will be able to:

- work out from how many teams a platform pays, compared with the next best option
- choose the smallest platform that removes real work, and say what is required and what is free
- share a pool of GPUs fairly, and explain the rule on one page
- say what borrowing and taking back GPUs costs

**You need:** [lesson 11.4](../beginner/04-sums-on-paper.md) and [lesson 11.27](27-training-run.md) for the cost of stopping a job. How a cluster places a job is in lesson 9.20 (Scheduling and GPUs). **Time:** about 2 hours with the lab.

The code is in [`code/fair_share_lab.py`](../code/fair_share_lab.py), in plain Python. All companies, teams and prices here are examples. Outside facts were read on 23 December 2026.

## 1. When does a platform pay?

A **platform** is anything that one group builds so that others do not each build it: a template, a store for models, a shared cluster.

Example: each product team launches 4 models a year. For each launch it spends 3 weeks on setup: storage, deployment, access, graphs. A platform cuts that to 1 week.

$$
\text{saved per team} = 4 \times (3 - 1) = 8 \text{ weeks a year}
$$

Three platform engineers, with 46 working weeks each, cost $3 \times 46 = 138$ weeks a year. So the platform pays from

$$
138 / 8 = 17.25, \text{ so } 18 \text{ teams}
$$

With three teams it saves 24 weeks and costs 138. No code quality can repair that.

### Compare with the right thing

"It pays from 18 teams" compares the platform with *doing nothing*. That is the wrong rival. Take four options for the same problem:

- **Nothing.** Every team goes on alone.
- **Shared templates.** A folder with a working example project that teams copy. One engineer needs 6 weeks to make it and 4 weeks a year to keep it alive. A launch then takes 2 weeks, so each team saves 4 a year.
- **A bought platform.** The fee is \$150,000 a year. At an example \$20,000 a month, an engineer costs \$5,217 per working week, so the fee equals 28.75 weeks. Add a quarter of a person to run it, 11.5 weeks. A launch takes 1.5 weeks, so each team saves 6.
- **A central platform.** Our three engineers. Each team saves 8.

The value in a normal year, in weeks, with $n$ teams:

| Option | Sum | 3 teams | 8 teams | 20 teams | 50 teams |
|---|---|---|---|---|---|
| Templates | $4n - 4$ | **8** | **28** | 76 | 196 |
| Bought | $6n - 40.25$ | -22 | 8 | **80** | 260 |
| Central | $8n - 138$ | -114 | -74 | 22 | **262** |

At 20 teams the central platform does pay, and it is still the worst of the three. It beats templates from 34 teams ($8n - 138 > 4n - 4$ means $n > 33.5$). It beats buying from 49.

The numbers belong to the example, but the shape is general: an option with a high fixed cost and a high saving per team wins late, and before that point something simpler wins. **A platform must beat the next best option, not the empty table.** How to compare a bought tool over several years is in [lesson 11.26](26-build-or-buy.md).

### Three corrections, all in the same direction

**Not everybody comes.** Only teams that use the platform save anything. If 60% of teams use it, you need $18 / 0.6 = 30$ teams in the company to have 18.

**The first year has costs and no value.** If building takes one year, then after two years you have paid 276 weeks and saved for one. That needs $276 / 8 = 34.5$, so 35 teams.

**Moving costs work.** A team with a running system must move it over. Put those weeks into your sum, and offer to do the work for the first teams.

The sum also leaves out some value: fewer mistakes, one place for security fixes, less waste of machines. Name it, but do not let it rescue a plan that fails by a factor of five.

## 2. The smallest useful platform

Start from work that hurts, not from a drawing with five layers. Sit with each team for a day, and write down what they do by hand, how often, and for how long. Then rank.

For an example company with 8 teams:

| Pain | Weeks a year per team | Teams | Saved | To build | Upkeep a year | First year |
|---|---|---|---|---|---|---|
| Setting up a new model service | 4 | 8 | 32 | 6 | 4 | **+22** |
| Nobody knows which model is live | 1 | 8 | 8 | 4 | 2 | **+2** |
| A shared system for features | 5 | 2 | 10 | 40 | 20 | **-50** |

The feature system hurts most *per team*, so the two teams that need it will ask loudest. It has the worst sum. Lesson 10.31 (Do you need a feature store?) helps those two decide for themselves.

So the first version is a template and a list of models with an owner and a version. Lesson 10.17 (The registry) shows how to make that list. It is finished in ten weeks.

![Two teams use the template, one goes around it, and all three register their models in the list](../images/smallest-platform.svg)

Two boxes are the whole first version, and the dashed line shows that a team may go around one of them but not around the list.

**Build the first version inside one team**, on its real next launch. A platform tested only on its own example falls over at the first strange data file.

### Easy by default, with a way out

For some team the standard way will be wrong. If you force it, it will build its own in secret. If you require nothing, you cannot answer simple questions about the company's own models.

For each rule, ask: **what breaks for other people if a team ignores this?**

| Rule | If ignored | So |
|---|---|---|
| Every live model is in the shared list, with an owner | nobody can switch off a bad model at night | required |
| Every job carries its team's name | nobody can say who uses the GPUs | required |
| Every model passes its tests before release | users get a broken model | required |
| Use our training script | nothing, for anybody else | the default |

Keep the first group small and let a machine check it: a job without a team name does not start. For the default, write down the way out: "You may use your own training script. You still register the model, name your team and run the tests. You look after the script yourselves." Keep a list of who left and why. If four teams leave at the same point, the fault is in the platform.

### A promise about change

Ask teams why they stay away, and listen for this fear: *you will change something, and our launch will slip.* So a platform needs a written promise. An example:

> We announce a breaking change 3 months ahead, to every team that uses the part. The old and the new version run side by side for 6 months. We supply the steps to move, and one named person who helps. A model that was registered can still be loaded.

This costs the platform team work. Do the sum for the whole company. A change that takes each of 12 teams 2 weeks costs 24 weeks. If the platform team can hide it behind the old interface with 3 weeks of work, the company saves 21. Those 24 weeks are in nobody's plan, so write the promise down.

**Some breaking changes look harmless.** A new version of a tokenizer library keeps its function names and gives different tokens. For models, a changed output is a breaking change.

### Sharing data: who owns a table?

The same question comes up for data. Eight product teams each ask the central data team for one new table a week. A table takes 2 days, so that is 16 days of work. Three people have 15. The line grows by half a table a week. After 46 weeks, 23 tables wait, and a new request takes $23 \times 2 / 15 = 3$ weeks before anyone starts.

There is a second problem that more people do not solve. The data team does not know what a "cancelled" order means. The orders team does, but it is not responsible for the table, so it changes the meaning and tells nobody. Then a model trained on it goes wrong.

**Data mesh** is a proposal for both problems, [described by Zhamak Dehghani](https://martinfowler.com/articles/data-mesh-principles.html) in 2020. It has four parts:

1. **The team that makes the data owns it**, also for its readers in other teams.
2. **A shared table is a product.** It has an owner, a description, a promise about freshness, and a contract (lesson [3.24](../../03-data-engineering/intermediate/24-data-quality-and-contracts.md)). Its readers are customers.
3. **A platform team supplies the tools**, so that a product team can publish a table without being experts in storage.
4. **A few rules hold for all**, agreed by the owners together and checked by machine: names, keys, access, personal data.

Now do the sum before you like the idea. If each of the eight teams spends one day a week on its tables, that is 8 days. Two people for the tools make 10 more. Together 18 days, against 15 today. It is not cheaper. A fourth person in the central team gives 20 days for 16 days of work, and works off the 23 waiting tables in about 12 weeks.

So look at *why* requests hurt. If people wait but the tables are right, add the person. If tables are quick but wrong, because the meaning lives in another team, move the ownership. That needs teams with somebody who can do the work. Without one, "you own it" only moves the line to a place where nobody sees it.

You can try it small. Take the one table that broke a model last. Give it an owner in the team that makes it, a contract, and a check on the sender's side. If that team keeps the promise for three months, take the next table.

Two things go wrong often. Every team publishes its own "customer", and no two totals agree, so name one owner for each shared idea. Or a company renames its old tables "data products" and changes no owner.

## 3. Sharing GPUs: what is fair?

Now the shared pool. Three teams have 100 GPUs. Today team A could use 20, team B 50 and team C 60. That is 130 in total. Who gets what?

**Fixed quotas.** Everybody gets a third: 33, 33 and 34. Team A uses 20 of its 33. Teams B and C fill theirs. So 87 GPUs work and 13 stand idle, while two teams wait. At an example \$3 an hour, 13 idle GPUs cost $13 \times 730 \times 3 = \$28{,}470$ in a month, if every hour looked like this one.

**In proportion to what you ask for.** Divide 100 by the 130 requested. A gets 15.4, B gets 38.5 and C gets 46.2. Nothing is idle. But the smallest team gets less than it needs, although it asked for less than a third. And if C claims to need 120, the total is 190, and C gets $100 \times 120 / 190 = 63.2$, more than it can use. The rule rewards exaggerating, so soon everybody does it.

**Fair shares.** Raise everybody's share together, like water in connected tanks. When a team has what it asked for, it stops, and the rest continue.

1. An equal share is $100 / 3 = 33.3$. Team A wants only 20. It gets 20 and is done.
2. 80 are left for two teams, so 40 each. B wants 50 and C wants 60, so both stop at 40 because the pool is empty.

![Fair shares for three teams](../images/fair-shares.svg)

The result is **20, 40, 40**. The name in textbooks is *max-min fairness*: the smallest share is made as large as possible, then the next smallest, and so on. It has three useful properties:

- Nothing is idle while somebody wants it.
- A request of no more than an equal share is always filled.
- Exaggerating does not help. If C claims 120, it still gets 40.

Teams are not always equal. Give each a **weight**, for example the number of GPUs it paid for, and raise the shares in proportion to the weights. With weights 2, 1 and 1, demands of 60, 50 and 60 get 50, 25 and 25.

In code, one round satisfies every team whose request lies under the current level, and then the level rises:

```python
while open_teams and left > 1e-9:
    level = left / sum(weights[i] for i in open_teams)
    full = {i for i in open_teams if demands[i] - shares[i] <= level * weights[i] + 1e-9}
    if not full:                                 # nobody is satisfied: split the rest and stop
        for i in open_teams:
            shares[i] += level * weights[i]
        break
    for i in full:
        left -= demands[i] - shares[i]
        shares[i] = float(demands[i])
    open_teams -= full
```

## 4. Jobs are not water

A job wants 32 GPUs, all at the same moment, for some hours. So the neat 40 becomes a job of 32 and 8 idle GPUs. And a running job usually cannot shrink because another team woke up.

So real systems use a rule about quotas that works with whole jobs:

1. **Each team has a quota**, and the quotas add up to the pool. This is what a team can plan with.
2. **Idle quota can be borrowed** by a team that has filled its own.
3. **The owner can take it back.** Then a borrowed job is stopped, and goes back to its queue.

Is step 3 needed? Work through a small case. Two teams have 32 GPUs each. At hour 0, team B submits two jobs, each 32 GPUs for 4 hours. At 1.5 hours, team A submits one job, 32 GPUs for 2 hours. Jobs save their state once an hour, and a restart takes a quarter of an hour.

| Rule | A's job starts | A's job ends | B's second job ends |
|---|---|---|---|
| Fixed quotas | 1.5, at once | 3.5 | 8 (it waited until 4) |
| Borrow, no take-back | 4 | 6 | 4 |
| Borrow with take-back | 1.5, at once | 3.5 | 6.75 |

Follow the last row. B's second job borrows A's 32 GPUs at hour 0. At 1.5, A wants them back. The job had saved at hour 1, so half an hour of work is lost. It waits until A is finished at 3.5, needs a quarter of an hour to restart, and does its remaining 3 hours: $3.5 + 0.25 + 3 = 6.75$.

Without take-back, A waits 2.5 hours for machines it was promised. After two such days, a team will fill its quota with useless jobs, only to keep it. Then nobody can borrow. With take-back, A never notices that its GPUs were lent out. And B, although it was interrupted, still ends earlier than under fixed quotas.

### What a take-back costs

The stopped job loses, on average, half the time between two saves, plus its restart. For 32 GPUs with hourly saves and a restart of 15 minutes:

$$
32 \times (0.5 + 0.25) = 24 \text{ GPU-hours}
$$

So borrowing pays if the job has the GPUs for more than 45 minutes. With saves every 4 hours it is 2 hours and 15 minutes. And a job that never saves can lose everything. That gives one more platform rule with a clear reason: **only a job that saves its state may borrow.** How often to save is in [lesson 11.27](27-training-run.md).

### Fair now, or fair over time?

The rules above look at one moment. Suppose B borrowed heavily all month and C did not, and today both want the same idle GPUs. Should C go first? Then the queue must remember what each team used. That is fairer over a month, and makes the order harder to predict. Choose in the open.

A pool also needs an answer for a very large job. If one needs 64 GPUs and every quota is below 40, it starts only when enough quota is idle, which may be never. Reserve a date for it, and tell everybody a week ahead.

## 5. The tool people use at work

On Kubernetes, [Kueue](https://kueue.sigs.k8s.io/docs/concepts/cluster_queue/) does this. A `ClusterQueue` holds a team's quota, and queues in the same *cohort* can borrow from each other:

```yaml
apiVersion: kueue.x-k8s.io/v1beta2
kind: ClusterQueue
metadata:
  name: team-b
spec:
  cohortName: all-teams
  namespaceSelector:
    matchLabels:
      kubernetes.io/metadata.name: team-b
  resourceGroups:
  - coveredResources: ["nvidia.com/gpu"]
    flavors:
    - name: h100
      resources:
      - name: nvidia.com/gpu
        nominalQuota: 32
        borrowingLimit: 32
  preemption:
    reclaimWithinCohort: Any
```

Three lines decide the policy:

- `nominalQuota` is the promise to the team.
- `borrowingLimit` is how much it may take on top. Without it, a team can borrow all unused quota in the cohort. The opposite setting, `lendingLimit`, says how much of your quota others may use.
- `reclaimWithinCohort: Any` lets this team take its quota back from any borrower. **The default is `Never`.** That is the middle row of our table: the owner waits.

Kueue also has two [fair sharing](https://kueue.sigs.k8s.io/docs/concepts/fair_sharing/) modes: one divides the borrowable part equally or by weight, the other orders jobs by past use. Kueue stops a job. Saving its work is up to you.

A YAML file is not a policy that people can read. Put the policy on one page: each team's quota, who may borrow, what happens to a stopped job, who decides on exceptions. Then show every team, each week, how many GPU-hours it used, lent and borrowed.

## 6. The lab

`fair_share_lab.py` gives three teams 32, 32 and 36 GPUs, and plays twelve weeks of made-up jobs. Each team has busy weeks and quiet weeks. The same jobs are played under the three rules, for ten seeds.

> Run it yourself: `python code/fair_share_lab.py`

For each rule it prints the average, with the lowest and highest seed:

- **useful** and **lost**: the share of all GPU-hours that did work, or that was thrown away by stops and restarts
- **mean wait** and **p95 wait**: hours a job spent in the queue
- **p95 owed** and **worst owed**: hours a job waited *although it fitted into its team's own quota*. This is the promise. Fixed quotas and take-back should keep it at zero.
- **stopped** and **unfinished**

How to read it:

- If "borrow" has shorter waits than "fixed" but a high "worst owed", some team paid for the gain.
- If "take-back" keeps "owed" at zero and "lost" is small against the gain in waiting time, it is the better rule for this load.
- "Useful" can be nearly the same for all three. If every job is finished in the end, the same work was done. The difference is then in the waiting.

Now look for cases where sharing helps less:

```bash
python code/fair_share_lab.py --together            # all teams are busy in the same weeks
python code/fair_share_lab.py --load 0.9            # more work: longer queues under every rule
python code/fair_share_lab.py --save-every 4        # each stop loses more
```

The first one matters most. **Sharing works because teams are busy at different times.** If all of them rush before the same yearly sale, there is nothing to borrow when it counts. So first draw your teams' use over the last months on one time axis.

**What it leaves out.** In a real cluster, 32 free GPUs may be spread over many machines and useless for one job. Real teams also react to rules.

## 7. The decision, written down

Back to a request. "We have 8 product teams and 100 GPUs in three separate clusters. Should we found a platform team?" With the example numbers of this lesson:

**Choice.** No platform team now. One engineer makes the template and the model list in ten weeks, inside the team that launches next. The three clusters become one pool with quotas equal to what each team has today, so nobody loses anything on the first day. Idle quota can be borrowed, and is taken back at once.

**Why.** For 8 teams, templates are worth 28 weeks a year, a bought platform 8, and a central platform -74.

**What would change it.** About 19 teams: then compare with the bought platform again. Or a legal rule that one team's data must sit on separate machines: then that team leaves the pool, and the others lose the chance to use its idle hours.

| What fails | What teams see | Who acts |
|---|---|---|
| The queue service is down | running jobs go on, new ones wait | person on duty |
| A borrowed job is stopped again and again | its owner sees no progress | after three stops it waits for its own quota |
| The template has a security hole | a list of all copies, because every service is registered | the engineer who owns the template |

The last row shows the weak side of templates: a copy does not update itself. You can visit 8 teams. You cannot visit 50, and section 1 left out that reason for a central platform.

## 8. Where it breaks

**Success counted in features.** "We shipped 14 components" says nothing. Count the live models that went through the platform, and the time from a new project to its first release.

**Required too early.** An order from above gives you 100% use on paper, and copies in secret. First win two teams that choose it freely.

**Quotas never change.** They are set once, and two years later a team that no longer trains holds 30 GPUs. Review them every quarter, using the weekly list.

## Exercises

**1. By hand.** 100 GPUs, and four teams ask for 10, 20, 45 and 60. What are the fair shares? (Answer: the equal share is 25, so the first two get 10 and 20. The other 70 give 35 and 35.)

**2. A smaller platform team.** Two engineers, 46 weeks each, and the platform saves each team 5 weeks a year. From how many teams does it beat doing nothing? And if only 70% of teams use it? (Answer: $92 / 5 = 18.4$, so 19. Then $19 / 0.7 = 27.1$, so 28 teams in the company.)

**3. Is it worth borrowing?** A 32-GPU job saves every 4 hours and restarts in 15 minutes. It gets borrowed GPUs for 1.5 hours and is then stopped. What did the borrowing bring? (Answer: it ran for 48 GPU-hours. It stopped before its first save, so all 48 are lost, and the restart costs 8 more. It would have been better not to start.)

**4. Harder.** Give borrowed jobs a warning of 15 minutes to save before they stop. Change `play` to do this. Which two numbers of the lab do you expect to move, and in which directions?

## Check yourself

<details>
<summary>A platform saves more than it costs. Why can it still be the wrong choice?</summary>

Because something simpler may save more after its cost. In the example, at 20 teams the central platform is worth 22 weeks and a folder of templates 76.
</details>

<details>
<summary>You allow borrowing without take-back. What will the teams do?</summary>

A team that had to wait for its own GPUs will keep them busy with useless jobs. The pool looks full and less real work is done.
</details>

## Summary

- A platform has a fixed cost and a saving per team. In our example it needs 18 teams to beat nothing, 34 to beat templates and 49 to beat buying.
- Only teams that use it count, and the first year brings costs without value.
- Start from work that hurts, build the smallest thing that removes it, and require only what protects other people.
- Fair shares fill small requests first and do not reward exaggerating.
- With whole jobs, use quotas, borrowing and take-back. Take-back costs half a save interval plus a restart, so only jobs that save may borrow.
- Sharing pays when teams are busy at different times. Check that before you promise it.

**Next: [11.29 One Design, Many Teams](29-one-design-many-teams.md).** A platform is one thing for many teams. Now many teams build one thing, and each of them is on time until the day the parts meet.

## Further reading

- Kueue: [cluster queues](https://kueue.sigs.k8s.io/docs/concepts/cluster_queue/) and [preemption](https://kueue.sigs.k8s.io/docs/concepts/preemption/). The exact rules for borrowing and taking back.
- Jeon and others, [Analysis of Large-Scale Multi-Tenant GPU Clusters](https://www.usenix.org/conference/atc19/presentation/jeon) (2019). Two months of real jobs in a shared cluster at Microsoft: why they waited, and why they failed.
- [Max-min fairness](https://en.wikipedia.org/wiki/Max-min_fairness). The definition, and the method of filling shares step by step.
