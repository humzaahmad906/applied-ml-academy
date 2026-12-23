# One possible answer

Read this after you have written your own. Fennick Home is an invented company and all numbers are examples. This is an outline, not the seven full papers.

## Diagnosis

Every team with its own service releases by hand, so good changes wait for weeks and bad ones cannot be undone quickly.

The evidence: release takes 110 of the 240 launch weeks. Of those, 99 belong to web and GPU services. In the incident, two of the six days went on going back.

This makes weekly retraining less important, because training is 21 of 240 weeks. It also makes the feature store less important: data takes 58 weeks, and nobody has shown how much of that a store would save.

## The plan

| Job | Weeks | Cash | Left out |
|---|---|---|---|
| `release_path` | 24 | \$15,000 | |
| `move_web`, Search only | 12 | \$8,000 | Fraud and Delivery: 2 launches a year together |
| `gpu_pool` | 21 | \$43,800 | |
| `input_checks`, ten riskiest | 10 | \$0 | the other 15 models |
| `assistant`, a trial | 20 | \$10,000 (our guess) | the full product |
| **Total** | **87 of 115** | **\$76,800 of \$200,000** | |

Refused: `vendor`, `feature_store`, `retrain_weekly`. The 28 free weeks are a choice too. They go first to the work that turns out harder than planned.

## The GPU models

Now: 14 machines. Average traffic is $240/3 = 80$ requests a second, and 14 machines could carry $14 \times 120 = 1{,}680$. They are about 5% busy.

**The pool.** All peaks together are 240 a second. `machines(240, 120)` gives $240/72 = 3.3$, so 4, plus a spare: 5 machines, \$14,600 a month.

**The fourth option: share machines without a pool.** One machine, used to 60%, carries 72 requests a second. So make four groups: 70, then 55 + 15, then 40 + 30, then 20 + 10. Each has one machine and one spare: 8 machines, \$23,360 a month. Three models move. At 3 weeks each (our guess), that is 9 weeks, or \$41,400.

| | One-time | A month | 36 months |
|---|---|---|---|
| Do nothing | \$0 | \$40,880 | \$1,471,680 |
| Pool | \$140,400 | \$24,600 | \$1,026,000 |
| Vendor | \$115,200 | \$27,000 | \$1,087,200 |
| Share machines | \$41,400 | \$23,360 | \$882,360 |

One-time cost is weeks × \$4,600 plus cash. For the vendor the cash here is the \$60,000 to start, because the monthly fee is counted in the next column. The table counts 36 months after each move.

On machines alone, sharing wins, and nobody had offered it. Then why choose the pool? Because the pool can use the release path. Five Recommendations launches a year each save 5 weeks: $5 \times 2.5 \times 4{,}600 + 5 \times 5 \times 2{,}000 = \$107{,}500$ a year. Over three years that is \$322,500, more than the \$143,640 between the two options.

**What would change this:** if the release path is not built, or if Recommendations launches only twice a year (\$43,000 a year, \$129,000 in three), share machines instead. If the path is late, share machines first. It is a small step that can be undone.

**The vendor** needs fewer engineer-weeks, 12 against 21, and that is the best argument for it. With a fee 20% higher in years two and three, it costs \$1,192,800. There are no release tools, no limit on the price, and models in a format we cannot take away.

## Do the jobs help each other?

- **Path and Search alone.** Cost: $36 \times 4{,}600 + 23{,}000 = \$188{,}600$. Saving: $154{,}800 / 12 = \$12{,}900$ a month, less \$5,000 to look after the path: \$7,900. That takes 23.9 months. Weak.
- **With the pool.** Cost: \$329,000. The pool adds $40{,}880 - 24{,}600 = \$16{,}280$ a month in machines and $107{,}500 / 12 = \$8{,}958$ in faster launches. Together \$33,138 a month, so 9.9 months after everything is in place.

The weak spot is the \$2,000 a week from finance. It carries \$72,000 of the \$154,800 for Search. Ask how it was made before anything else.

## The assistant

The outside API would cost $500{,}000 \times 6 \times 0.008 = \$24{,}000$ a month, as much as the whole company spends on it today. Nobody knows what it brings in. So: a trial with one kind of question, a small group of customers, a pass mark set first, and a date to stop. The full product would take 60 weeks. With the 67 weeks of the other jobs, that is 127, over the limit.

The director must hear this from you, before the board does.

## Who loses

- **Fraud** waits again for the feature store. Offer: their inputs are among the ten that are checked. Look again when two teams can show the same input built twice with different results.
- **Marketing** keeps its present retraining. Look again when a model is shown to get worse between two retrainings.
- **The lead of Recommendations** loses a service they built. Offer: they lead the design of the pool, because they know best how it fails.

## The best case against this plan

"You spend half a year on plumbing. The board asked for a product, and a rival may ship it first. Your savings rest on one estimate from finance." This is fair. The answer is the trial, and a review at month three. If the first Search launch on the new path does not release in 2 weeks, the plan is wrong. Stop moving services and find out why.
