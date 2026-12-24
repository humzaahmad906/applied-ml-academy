# 11.34 Final Project: Turn a Struggling Group Around

A company has 25 models, 8 teams and a long list of wishes. You get six engineers for six months. The list needs about twice the people you have, so you must say no, in writing, to people with good reasons.

You will hand in seven short papers and one plan that fits the limits. There is no model to train.

**You need:** lessons [11.1](../beginner/01-from-request-to-design.md), [11.4](../beginner/04-sums-on-paper.md), [11.21](../intermediate/21-unit-cost.md), [11.26](26-build-or-buy.md), [11.22](../intermediate/22-migrations.md), [11.25](25-decisions.md), [11.30](30-strategy.md) and [11.31](31-influence.md). **Time:** about four days.

**Files**, all in [`code/final_project/`](../code/final_project/):

- [`brief.json`](../code/final_project/brief.json): the numbers of section 1
- [`my_plan.json`](../code/final_project/my_plan.json): your plan. It starts with every wish accepted
- [`project.py`](../code/final_project/project.py): checks the limits and does the payback sums
- [`report.md`](../code/final_project/report.md): blank forms for the seven papers
- [`one_answer.md`](../code/final_project/one_answer.md): one possible answer. Read it last

## 1. The brief

**Fennick Home is an invented company, and all its numbers are examples.** It sells furniture and kitchen goods online. The new head of engineering has lent you six engineers and asked: "Find out what is wrong with our machine learning, and fix it."

### Teams and models

There are four ways of serving a model, and no team looks after all four.

| Team | Models | Way of serving | Launches last year |
|---|---|---|---|
| Search | 4 | own web service | 6 |
| Fraud | 3 | own web service | 1 |
| Delivery times | 2 | own web service | 1 |
| Delivery times | 1 | nightly list | 1 |
| Pricing | 2 | nightly list | 4 |
| Marketing | 3 | nightly list | 3 |
| Recommendations | 5 | own GPU service | 5 |
| Product photos | 2 | own GPU service | 0 |
| Support | 3 | calls to an outside API | 3 |
| **Total: 8 teams** | **25** | | **24** |

### How long a launch takes

Average weeks from "we have an idea" to "customers see it":

| Way of serving | Data | Training | Checking | Release | Total |
|---|---|---|---|---|---|
| Nightly list | 2 | 1 | 2 | 1 | 6 |
| Own web service | 3 | 1 | 2 | 8 | 14 |
| Own GPU service | 3 | 1 | 2 | 7 | 13 |
| Outside API | 1 | 0 | 3 | 1 | 5 |

About half of the release weeks are work. The other half is waiting. On a shared release path, a release would take 2 weeks.

Finance puts a value of \$2,000 on each week that a Search or Recommendations launch arrives earlier. It is an estimate. For the other teams nobody has one.

### The monthly bill

| Line | Sum | Dollars a month |
|---|---|---|
| GPU machines | 14 × \$4.00 × 730 hours | 40,880 |
| Web service machines | 40 × \$0.50 × 730 hours | 14,600 |
| Nightly jobs | | 4,520 |
| Outside API | 3 million requests × \$0.008 | 24,000 |
| **Total** | | **84,000** |

The bill leaves out people. One engineer-week costs \$4,600.

Each GPU model has two machines of its own: one to do the work and one spare. Busiest traffic, in requests a second, is 70, 55, 40, 30 and 20 for Recommendations, and 15 and 10 for Photos. One machine passed a load test at 120 a second, for any of them. All seven models fit in the memory of one GPU together. Average traffic is a third of the peak.

### The incident report

> A warehouse began to send parcel weights in grams. Our delivery model expected kilograms. For 6 days it promised "9 days" for parcels that take 2. All dashboards were green, because the service was up and fast. A support agent noticed on day 4. Going back to a safe setting took 2 more days, because releases are made by hand.
>
> Affected: 1,500 orders a day. Finance thinks that 1 buyer in 10 left. Margin: \$40 an order.
>
> Action: add an alarm on parcel weight. **Closed.**

Three other incidents with bad input cost \$44,000 together last year.

### The wishes

| Job | Who asks | Engineer-weeks | Cash in six months |
|---|---|---|---|
| `release_path`: automatic checks, a side-by-side run, and a way back | Search | 24 | \$15,000 |
| `move_web`: move the 9 web services to it | Search | 27 (3 each) | \$18,000 (\$2,000 each) |
| `gpu_pool`: all 7 GPU models on one shared pool | Finance | 21 | \$43,800 |
| `vendor`: a company runs the GPU models | Finance | 12 | \$192,000 |
| `assistant`: a shopping assistant | the board | 60 | \$120,000 |
| `input_checks`: check the input of all 25 models | Delivery | 25 (1 each) | \$0 |
| `feature_store`: one place for model inputs | Fraud | 40 | \$30,000 |
| `retrain_weekly`: retrain every model each week | Marketing | 25 | \$24,000 |

- The release path costs \$5,000 a month to look after once it exists.
- The GPU pool needs three months, during which old and new run side by side. It then costs \$10,000 a month to look after. If the release path exists, models in the pool can use it at no extra cost.
- **The vendor's offer.** \$60,000 to start, then \$22,000 a month for three years, GPUs included. Moving takes a month. You would still spend \$5,000 a month of your own time. There is no limit on price rises after year one, and models are stored in the vendor's own format. Release tools are not included.
- **The assistant.** The board expects 500,000 conversations a month, with 6 calls to the outside API each. Nobody has estimated the benefit.

### Your limits

- Six engineers with 24 useful weeks each: 144 weeks. Plan at most 80% of them, which is 115. The rest is for surprises.
- \$200,000 of cash. The engineers' salaries are already paid, but count their time in every payback sum.
- The products must keep working while you change things.

## 2. Find the cause before you choose

First redo the sums of the brief.

> Run it yourself: `python project.py brief`

Then ask the question of [lesson 11.30](30-strategy.md): which *one* thing makes most of the others worse? Here is how to begin.

**Weeks spent on launches last year.** Multiply launches by weeks: $8 \times 6 + 8 \times 14 + 5 \times 13 + 3 \times 5 = 240$ weeks. For 24 launches, that is 10 on average. Now do the same for one stage. Release took $8 \times 1 + 8 \times 8 + 5 \times 7 + 3 \times 1 = 110$ weeks, or 46% of the total. Training took 21.

So weekly retraining attacks a part that is already small. But look inside the average. Nightly teams release in one week. The pain sits in two of the four ways of serving, and inside those, some teams launch often and others almost never.

**The incident.** Six days × 1,500 orders × 1 in 10 × \$40 = \$36,000. The alarm on parcel weight stops this exact mistake. It does nothing for the other 24 models, or for the two days it took to go back. If the problem had been found and undone in 2 hours, the same sum gives $36{,}000 \times 2/144 = \$500$.

Write your diagnosis in one sentence. Then test it: name one wish that it makes *less* important.

## 3. One wish, worked through

**The wish:** check the input of all 25 models.

**All 25.** The cost is $25 \times 4{,}600 = \$115{,}000$. Bad input cost $36{,}000 + 44{,}000 = \$80{,}000$ last year, which is \$6,667 a month. If the checks stopped *all* of it, they would pay back after $115{,}000 / 6{,}667 = 17.25$ months. So month 18, plus the time to build them.

**The ten riskiest.** The cost is \$46,000. Suppose they stop three quarters of the loss, \$5,000 a month. That pays back after 9.2 months, so in month 10, plus building.

The smaller job is better, and it leaves 15 weeks for something else. But "three quarters" is our guess. It depends on choosing the right ten. Which models read data that another team or company can change without telling us? That list is part of the answer.

Also, a check that only sends an email does not save the two days of going back. Checks are worth more once a quick way back exists.

The script does the same sum in three versions. In the "bad" one, the work takes half as long again and brings half the saving:

> Run it yourself: `python project.py money my_plan.json`

The file starts with three examples. Add your own choices to the `money` list. Here `saves_a_month` is what the job saves after its own running costs, and `build_months` is the time before the saving starts. If a choice pays back even in the bad version, stop polishing its sum. If only in the good one, you are betting: say so, or make the job smaller. Before you drop a slow one, check whether another job would help it.

## 4. The seven papers

Write them in this order, using the forms in `report.md`. Keep to the length limits, because the readers are busy.

### Paper 1. One design case (two pages)

Choose one, and use the eight parts of [lesson 11.1](../beginner/01-from-request-to-design.md).

- **Delivery promises.** 4 million product pages a day ask for a date. The busiest rate is 4 times the average. The answer must come within 100 ms. One machine passed a load test at 50 requests a second. A late parcel costs more than a cautious promise. Say what the page shows when the model is wrong, slow or gone.
- **The shopping assistant.** Use the load in the brief, with a peak of 5 times the average. Start with what a customer can do with it that search cannot do. "Do not build this yet" is a valid answer if you say what must be learned first.

Carry two real options to the end, and give the sums.

### Paper 2. A cost model (one page and a table)

Show today's bill, the bill after your plan, and the one-time cost. Use `cumulative` and `payback_month`. Give a low, a middle and a high version. Name the one input that the answer depends on most, and how you would measure it in a week.

### Paper 3. Build or buy, for the GPU models (one page, for the finance lead)

Compare doing nothing, the shared pool and the vendor over 36 months, people included. Then look for **a fourth option that nobody offered**. The traffic numbers are enough to find it.

Include the cost of leaving. Then find the price rise at which your answer changes.

### Paper 4. A migration plan with stop points (two pages)

Choose the largest move in your plan. Follow [lesson 11.22](../intermediate/22-migrations.md): users of the output, order of moves, side-by-side run, small share, full move, old system off. Each stage has a rule to enter, a rule to leave and a way back.

**A stop point, worked by hand.** You build the release path and begin with Search. One service of the four has moved, and it was much harder than planned. The other three now need 24 weeks, not 9.

- The money already spent does not count. The path's upkeep stays either way.
- What is left costs $24 \times 4{,}600 = \$110{,}400$.
- All of Search would save 6 launches × 3 working weeks × \$4,600, plus 6 launches × 6 earlier weeks × \$2,000. That is $82{,}800 + 72{,}000 = \$154{,}800$ a year. Say that three quarters of it comes from these three services: \$116,100 a year, or \$9,675 a month.
- $110{,}400 / 9{,}675 = 11.4$, so it pays back in month 12.

If your rule, written *before* the start, was "continue only if the rest pays back within 12 months", you continue, just. At 30 weeks the answer is 14.3 months, and you stop.

### Paper 5. One decision record (one page)

Take the decision that will be questioned most in a year. Give the situation, the choice, the options you rejected with the best reason *for* each, the results you accept, and what would make you look at it again. [Lesson 11.25](25-decisions.md) has a full example.

### Paper 6. The strategy (two pages)

A diagnosis, two to four guiding choices, and the actions. It must also contain:

- what you will **not** do, and who loses by it
- the best case *against* your plan, in the words of a person who disagrees
- the first 90 days, with names of roles and dates
- the result that would show you were wrong

### Paper 7. Notes for one hard conversation (one page)

Choose one. Write what the person cares about, their objection in words they would accept, your first two sentences, what you can offer, and what you cannot.

- **The lead of Recommendations** built the GPU service and has kept it alive for four years. Your plan may replace it.
- **The director** told the board that the assistant will be live in six months.
- **The lead of Fraud** has waited two years for the feature store.

Then ask someone to play that person, and change your notes after it.

## 5. Make the plan fit

Edit `my_plan.json`. Every job must be under `do` or under `refuse`. You may make a job smaller, but then `left_out` must say what is missing. Each entry under `refuse` looks like this:

```json
{"id": "...", "why": "...", "who_tells_them": "...", "look_again_when": "..."}
```

> Run it yourself: `python project.py plan my_plan.json`

The file asks for 234 weeks, so it fails. Repair it. The script checks the limits, refuses the pool and the vendor together, and refuses a plan that says yes to everything. A plan can fit the limits and still miss the cause.

Two traps:

- **Everybody gets a little.** Cutting each job in half makes the sum fit and finishes nothing. A release path that no team has moved to saves nothing at all.
- **Moving what never changes.** A service with one launch a year gains little from a faster launch. If there is another reason to move it, name it.

## 6. Test your papers

1. **The stranger test.** Give the strategy to someone for five minutes. Can they then say what is wrong at Fennick and what you refuse to do? If not, rewrite it.
2. **The hostile sum.** Ask someone to redo one number with only your paper. Every input needs a source: the brief, or "our guess".
3. **The bad month.** Two engineers leave in month three. Which job stops first?

Then read `one_answer.md`. Where you disagree, find the assumption that separates you.

## 7. Mark your own work

One point for each line that you can point to on paper.

**Finding the problem**

1. The diagnosis is one sentence and rests on numbers from the brief.
2. It makes at least one wish less important.
3. It looks inside the averages, by way of serving and by team.

**Sums**

4. Every payback sum counts engineers' time and the cost of looking after the new system.
5. Each large choice has a low, a middle and a high version.
6. You name the input that would change the answer, and the value at which it does.
7. The GPU paper has at least four options, and "do nothing" is one of them.

**Design and change**

8. The design case has all eight parts and two real options.
9. The failure plan says what the customer sees.
10. Each stage of the migration has a rule to leave and a way back.
11. A stop point was written before the start, and it ignores money already spent.

**Choosing**

12. `project.py plan` reports that the plan fits.
13. At least two wishes are refused, and each has a reason, a messenger and a moment to look again.
14. The strategy says who loses.

**People**

15. The other side's objection is written so well that they would sign it.
16. A person outside the project read a paper, and you changed something because of it.

**13 to 16:** ready to show. **9 to 12:** good, now repair the gaps. **Below 9:** start again from the diagnosis. Lines 1, 4 and 13 are required.

If you show this work to an employer, say that the company is invented and the choices are yours. [Lesson 11.32](32-interviews.md) explains how to tell a story from your own work.

## 8. Go further

- **Use a real group,** if you are allowed to. Make the two tables of section 1 for it. Keep private numbers private.
- **Change the brief.** Fraud now plans 8 launches a year. Which decisions change?

## Summary

- Look for the cause that makes other problems worse, and check it with a sum.
- An average hides who suffers. Split it by team before you spend.
- Count people's time, upkeep and the cost of leaving. Set stop points before the start.
- A plan that refuses nothing has not chosen anything. Tell the people who lose, yourself, before the meeting.

This is the last lesson of the last course. Choose one real problem near you, write one page about it, and show it to the person who has the problem.

## Further reading

- [Architectural Decision Records](https://adr.github.io/): forms and examples for paper 5.
- [Scientist](https://github.com/github/scientist): a small library that runs old and new code side by side, useful for paper 4. Both pages opened 23 December 2026.
