# 8.26 From a Wish to an Agent Design

The owner of Oddwell Tool Hire writes:

> Damage claims eat our week. Build us an agent that handles them.

That is the whole request. A team could start on Monday, and in two months it would have something clever.

But the first good answer to this mail is a better form. You can find that out in an afternoon, with ten old cases and some multiplication, and also at which point the answer changes. (Oddwell is invented, and so are all numbers here.)

By the end you will be able to:

- turn a vague wish into a count of real cases
- compare four answers, from "leave it" to an agent, in minutes per month
- say which guess your choice hangs on, and at which value you would choose something else
- decide for each act, not for the whole agent, how much freedom it gets
- write the design on one page, defend it, and plan a trial that can fail

**You need:** lessons [8.5](../beginner/05-workflow-or-agent.md), [8.7](../beginner/07-repeated-runs.md) and [8.21](../intermediate/21-permissions-and-approval.md). If you start the course here, the shop is described on [the page of this level](README.md#the-shop). **Time:** about 2.5 hours.

The code is [`code/agent_design_lab.py`](../code/agent_design_lab.py). It uses no model. The blank form is [`code/agent_design.md`](../code/agent_design.md).

## 1. Ten real cases before any solution

"Handles them" can mean ten things. Before you ask which one, ask for the last ten claims, in the order in which they came, and fill in a table.

*Asking* holds the work minutes spent on finding facts, and *the rest* those for deciding and writing. Waiting for a reply is not work.

| | What came in | What was missing | Who decided | Asking | The rest | Kind |
|---|---|---|---|---|---|---|
| 1 | ladder, bent rung | photo | clerk | 14 | 7 | clear |
| 2 | sander, cover gone | serial number | clerk | 15 | 6 | clear |
| 3 | mixer, cracked drum | photo from before the hire | owner | 9 | 17 | disputed |
| 4 | ladder, foot lost | nothing | clerk | 3 | 8 | clear |
| 5 | mixer, dead motor | what was mixed in it, asked twice | owner | 13 | 6 | missing |
| 6 | sander, torn cable | photo | clerk | 17 | 7 | clear |
| 7 | ladder, paint on the steps | photo | clerk | 14 | 6 | clear |
| 8 | mixer, dented frame | the day it came back | clerk | 11 | 5 | missing |
| 9 | sander, burnt motor | photo, hours of use | owner | 12 | 7 | missing |
| 10 | mixer, broken wheel | photo, serial number | clerk | 16 | 7 | clear |

*Clear:* once the facts are there, the price list settles it. *Missing:* only the customer knows a fact, and it takes a second round to get it. *Disputed:* shop and customer disagree.

Now count. Asking took 124 minutes and the rest 76, together 200, or 20 minutes a claim. So **62% of the work is hunting for facts.** Nine of ten claims came in incomplete, and in six of them a photo was missing.

Deciding is not where the week goes.

Ten cases show what the work is made of. They are too few for shares, so take a count of last month (example): 100 claims, 60 clear, 25 missing, 15 disputed. At 20 minutes each, that is 2,000 minutes a month, about 33 hours.

## 2. Four answers, from small to large

Anthropic's guide [Building effective agents](https://www.anthropic.com/engineering/building-effective-agents) recommends "finding the simplest solution possible, and only increasing complexity when needed", and adds that this "might mean not building agentic systems at all" (read on 24 December 2026). So line up the answers by size.

**Leave it.** The zero that the others must beat.

**A: a better form.** The customer cannot send a claim without a photo and the serial number. The clerk ticks a checklist when the tool comes back. No model. It saves 8 of the 12.4 minutes of asking on each claim, and takes 2 days.

$$
100 \times 8 = 800 \text{ minutes a month}
$$

**B: a flow with a model in one step.** A model drafts the answer. A person reads, repairs and sends. A clear claim falls by 16 minutes, each of the other 40 by 6:

$$
60 \times 16 + 40 \times 6 = 960 + 240 = 1{,}200
$$

Two costs come off. Say that B adds 3 wrong answers a month, and each costs 60 minutes to repair: 180. Looking after prompts, model versions and tests takes 3 hours: 180 more. **840 are left**, for 10 days of work.

**C: an agent.** It asks for missing facts by itself and decides the clear claims. Disputed ones go to a person, as today.

$$
60 \times 20 + 25 \times 15 = 1{,}575
$$

Of these 85 claims, 5% end wrong: $4.25 \times 60 = 255$. It needs more care, say 8 hours a month, 480. **840 are left** as well, for 30 days of work.

| At 100 claims | Saved | Wrong answers | Upkeep | Left | Days to build |
|---|---|---|---|---|---|
| Leave it | 0 | 0 | 0 | 0 | 0 |
| A, form | 800 | 0 | 0 | 800 | 2 |
| B, flow | 1,200 | 180 | 180 | 840 | 10 |
| C, agent | 1,575 | 255 | 480 | 840 | 30 |

The agent takes over almost twice as much work as the form, and repairs and upkeep eat nearly all of the difference. B leaves 40 minutes more than A each month and costs 8 more days. A day has 480 minutes:

$$
\frac{8 \times 480}{40} = \frac{3{,}840}{40} = 96 \text{ months}
$$

**Build the form.**

Lesson 8.5 compared designs by their price per request. Here the question is whether to build at all, so upkeep and building days count too. Lesson [11.1](../../11-system-design/beginner/01-from-request-to-design.md) does this for systems of any kind.

## 3. What would change your mind?

### More claims

At 1,000 claims a month, everything that is counted per claim grows tenfold. Upkeep does not:

- A: $1{,}000 \times 8 = 8{,}000$
- B: $12{,}000 - 1{,}800 - 180 = 10{,}020$
- C: $15{,}750 - 2{,}550 - 480 = 12{,}720$

Now B leaves 2,020 minutes more than A, and its 8 extra days are back in $3{,}840 / 2{,}020 = 1.9$ months. C leaves another 2,700. Its 20 further days are back in $9{,}600 / 2{,}700 = 3.6$ months.

### Where do the lines cross?

One more claim is worth 8 minutes with A, $12 - 0.03 \times 60 = 10.2$ with B, and $15.75 - 2.55 = 13.2$ with C. So for $n$ claims:

- B passes A when $10.2n - 180 > 8n$, so $n > 180/2.2 = 81.8$: from **82** claims.
- C passes A when $13.2n - 480 > 8n$, so $n > 480/5.2 = 92.3$: from **93**.
- C passes B when $3n > 300$: above **100**.

These lines ignore the days of building. At 100 claims B is past its line, and still not worth it.

### A worse agent

Go back to 100 claims and let C be wrong on 10% and not 5%. Do the sum first.

$$
1{,}575 - 8.5 \times 60 - 480 = 1{,}575 - 510 - 480 = 585
$$

That is less than the form. Where exactly does C fall behind? It has $1{,}575 - 480 - 800 = 295$ minutes to spare, which pays for $295/60 = 4.9$ wrong claims of 85, or **5.8%**. We guessed 5%, and nobody can guess that finely.

At 1,000 claims, C beats B up to about 10% wrong, and B beats A up to 6.4%. (B has $12{,}000 - 180 - 8{,}000 = 3{,}820$ minutes to spare, or 63.7 wrong answers.)

**A good design names the guess on which it hangs,** and the value at which it falls. The trial then has something to measure.

> Run it yourself: `python code/agent_design_lab.py`, then with `--claims 1000`, then with `--wrong C 0.10`

Look at "left", and at "level at", the share of wrong answers at which two options are equal. If your guess lies close to that share, measure before you build.

## 4. Freedom for each act, not for the agent

"How autonomous should it be?" has no answer, because asking for a photo and keeping somebody's deposit do not belong on the same step. There are five steps:

1. **Show:** it finds and displays facts.
2. **Draft:** it writes something, a person changes and sends it.
3. **Act after a yes:** it proposes one exact act, a person allows it.
4. **Act and report:** it acts, and a person reads the list afterwards.
5. **Act:** nobody looks, except at the totals.

Below them is step zero: no tool. For each act, ask three questions.

- **Can it be undone?** Think of the effect. You cannot unsend a message, but a second one repairs a needless request for a photo.
- **What is the most that one mistake can cost?**
- **Who would notice?** The customer at once, somebody later, or nobody?

The answers give a **ceiling**, the highest step that this act may reach. The shop also sets two limits: a loss of up to 20 needs no question, and more than 200 is never put at risk.

| Act | Undo | Worst | Noticed | Ceiling | First month |
|---|---|---|---|---|---|
| Write a claim into the list | easy | 1 | at once | act | act and report |
| Ask for a missing photo | easy | 2 | later | act and report | act and report |
| Answer a claim, and keep up to 100 of a deposit | costly | 100 | at once | act after a yes | draft |
| Block a customer | costly | 500, years of hires | nobody | not at all | not at all |

`freedom` in the script holds the rule. Too large a loss means no tool. If an act cannot be undone, costs more than the small limit, or would go unnoticed, it needs a yes.

You may argue with 20 and 200, and that is their purpose. Nobody can discuss "fairly autonomous".

**What about the chance of a mistake?** By the sum of lesson 8.21, with a cost of 1 for a question and a loss of 100, you ask when the chance is above 1%. And the third row never goes higher, however good the tests look: the claim was written by somebody who gains if the agent decides in their favour.

### Climbing, and falling back

An act starts at "first month" and climbs only on evidence. Write the rule down before you see results, for example:

- **One step up:** 300 answers in a row that the clerk sent without changing the decision. With none wrong in 300, the true share can still be about $3/300 = 1\%$ (lesson [8.24](../intermediate/24-red-teaming.md)). The owner also reads 20 of them, because "unchanged" can mean "not read". A flow that is wrong on 3% will hardly ever get there, and it should not.
- **One step down:** more than 6 wrong among the last 100 answers that were checked, a new model, or a new kind of claim. This needs no meeting.

From "draft" to "act after a yes" the clerk has less work, and pays less attention. That is where tired people start to click. Climb only as far as it pays.

## 5. One page

Here is the form, filled in for a second Oddwell with **1,000 claims a month**.

---

**Damage claims. Design, version 1.** Decides: the owner, by Friday.

**1. The wish.** "Build us an agent that handles damage claims." *Behind it:* 333 hours of work a month, 62% of it spent looking for facts. *Cases:* the last ten, in order, plus last month's count. *Out of scope:* deciding disputed claims, blocking customers, changes to the price list.

**2. The choice.**

| Option | Left in a month | Days | Wins when |
|---|---|---|---|
| Leave it | 0 | 0 | the return process will be replaced this year anyway |
| A, form | 8,000 min | 2 | fewer than 82 claims, or more than 6.4% wrong answers |
| **B, flow** | 10,020 min | 10 | in between |
| C, agent | 12,720 min | 30 | wrong on clearly less than 10% of its own decisions, *shown* and not guessed |

*Chosen: B, with the form first.* The form is live this week, since the flow needs its photos too. C would leave 45 hours a month more, but its share of wrong answers is a guess. B collects the evidence: each draft lies next to what the clerk really sent. *The guess on which B hangs:* 3% wrong answers. At 6.4% the form alone is as good.

**3. Tools and freedom.** Read the claim, the booking and the price list: show. Ask for a missing photo, by a fixed text in code: act and report. Answer the claim: draft, at most "after a yes". Keep a deposit: a person does it in the till, and the flow has no tool for it. *Up:* 300 unchanged in a row. *Down:* more than 6 wrong in the last 100 checked.

**4. Text and rights.** A model reads the claim and the photo, both from a customer who wants a result. It sees no other customer's data. The flow reads bookings with its own identity and a ticket for one claim ([8.22](../intermediate/22-whose-key-is-it.md)). Private data goes only to the clerk's screen.

**5. Proof.** 60 old claims as tasks, five runs each, written by two clerks. Trial: see below. If it fails, we delete the code and keep the form and the 60 claims.

**6. The bad day.** *Money:* a clerk sends a wrong draft, at most 100 for one claim. *For a person:* a customer is accused of damage that they did not cause. *Owner:* the head of claims. *Stop:* one switch hides the drafts. Any clerk may use it. *Way back:* clerks answer from the form, as in week one.

**7. Later.** *Cost:* 3 hours of upkeep and at most 50 for the model, with an alarm at 40. *We watch:* wrong answers sent, from 25 random claims a week. *Next look:* 1 April, or at once below 300 claims a month.

---

Each refused option has a "wins when". If the volume falls, everybody sees what follows. Lesson [11.25](../../11-system-design/advanced/25-decisions.md) shows how to keep such records alive.

## 6. Five questions you will be asked

| Question | A weak answer | A good answer |
|---|---|---|
| **Why not just a form?** | "That is not a long-term solution." | "We do the form first. The flow adds 2,020 minutes a month at 1,000 claims. Below 82 claims it adds nothing, and we would stop at the form." |
| **Why not buy it?** | "Ours fits us better." | "We looked at two products. Neither reads our booking system. If one does by April, its price competes with 10 days and 3 hours a month." |
| **What does it do when it is unsure?** | "It is very accurate." | "Code decides that. Without a photo, a matching booking and a row in the price list there is no draft, and the clerk answers as today." |
| **What is the worst day?** | "We have guardrails." | "A clerk sends a wrong draft and keeps 100 too much. The flow cannot move money, and alone it can only send the fixed request for a photo." |
| **How will we know in three months that it failed?** | "We will monitor quality." | "If more than 6 in 100 sent answers are wrong, or clerks need more than 10 minutes a claim. The head of claims checks both each month." |

Each good answer holds a number, a limit or a name, and could turn out to be false. Build or buy has its own sum, in lesson [11.26](../../11-system-design/advanced/26-build-or-buy.md).

## 7. A trial that can say no

Fix four things beforehand: the start, the end, the pass mark, and what happens after a fail.

**First, old claims.** The flow drafts answers for 200 claims from last month. No customer sees them. This finds the large faults cheaply. It does not measure the share of wrong answers after a *person* has read the draft.

**Then two weeks in the shadow of a person.** That is about 500 claims. The clerk works with the drafts, and a second person reads each answer before it goes out. At 3 minutes each, the second reading costs 25 hours. That belongs in the plan.

**The pass mark.** B needs fewer than 6.4% wrong answers. A trial is a sample, so the upper end of the Wilson range (lesson [7.5](../../07-llm-applications/beginner/05-build-the-test-first.md)) should lie below the line. For 500 answers this allows at most **21 wrong**, which is 4.2%.

Now ask the opposite question: would a *good* flow pass? Suppose the true share is 3%, as we guessed, and the answers are independent. With 500 answers it passes 95% of the time (the script works this out). With 250, at most 8 may be wrong, and it passes 66% of the time. With 100, only 1 may be wrong, and it passes 19% of the time: such a trial refuses four of five good flows.

**After a fail,** the code is deleted, as the page says. Otherwise somebody will switch it on in spring without a trial.

## 8. Where it breaks

**Saved minutes that nobody gets back.** Ten minutes a day for each of twenty people do not become a free person. Say what the hours will be used for: fewer temporary staff in summer, or an answer in one day and not in four.

**Savings do not add up.** The form saves 8 minutes and the flow 12. Together they do not save 20, since both remove the same search for photos.

**The easy cases.** Somebody picked ten claims that are easy to explain. Take the last ten, without a choice.

**The average hides the loser.** The disputed claims are 15% of the count and hold the anger, the lawyers and the owner's evenings. A design can save 10,000 minutes and make exactly those worse.

**The trial without an end.** It runs in a corner for a year, half used, and nobody decides.

**One more act each month.** Each step up is reasonable. After a year the agent asks, decides, pays and blocks, and nobody has approved *that* agent. So look at the whole table on the page's date.

## Exercises

**1. A small shop.** Work out A, B and C at 50 claims a month. What do you tell the owner? (Answer: A: 400. B: $600 - 90 - 180 = 330$. C: $787.5 - 127.5 - 480 = 180$. "The form gives you nearly 7 hours a month and is done in two days. Everything larger gives you less, because the upkeep does not shrink with you.")

**2. The form is live.** Claims now take 12 minutes, at 100 claims a month. A colleague says: "B still saves 1,200 minutes." Is B worth it now? (Answer: the old savings no longer exist. B was worth 12 minutes a claim against the old process, and the form has already taken 8. If the other 4 are still there, B leaves $400 - 180 - 180 = 40$ minutes a month: no. Whether they are there depends on what the 12 minutes are made of, so look at ten new cases first.)

**3. Which step?** Give the ceiling for: send a reminder that a tool is due tomorrow; delete a photo from a claim; change the price list; offer 10% off the next hire. (Answer: act and report. After a yes, because it cannot be undone and nobody would notice. Not at all: one wrong price hits every booking. After a yes, because a customer can hold you to the offer, or a fixed offer in code with no choice for the model.)

**4. Wins when.** Write this line for "leave it", for the first Oddwell. (Answer, for example: "Fewer than about 10 claims a month, or the shop changes its whole return process this year." At 10 claims the form saves 80 minutes a month and needs 960 to build: a year.)

**5. Harder.** The owner replies: "A competitor has an agent for this." Write four sentences. (One answer: "I would like us to be faster than they are, too. What decides it is the number of claims: at our 100 a month, an agent leaves us 40 minutes more than a form and takes 28 more days. The form can be live on Thursday. In April we count again, and if we are far above 100, I will bring you the next design.")

## Check yourself

<details>
<summary>B passes A at 82 claims a month. The shop has 100. Why not build B?</summary>

It leaves only 40 minutes a month more, and needs 8 more days. Those take 96 months to come back.
</details>

<details>
<summary>Your agent "acts after a yes" for every tool. What is wrong with that?</summary>

Harmless acts now cost attention, and tired people approve everything. Choose the step for each act.
</details>

<details>
<summary>The trial had 100 claims and 3 wrong answers. The line is 6.4%. Did it pass?</summary>

No. With 100 answers, only 1 may be wrong. But the trial was too small to decide: a flow that is truly wrong on 3% passes it only 19% of the time. Plan 500 before you start.
</details>

## Summary

- Look at real cases first. Count what the work is made of, and not only what the wish names.
- Compare four answers: leave it, a better process, a flow, an agent. Take off repairs and upkeep, and count the building days.
- Upkeep does not shrink with the volume. At 100 claims the form wins, at 1,000 it does not.
- Name the guess on which the choice hangs, and the value at which you would choose something else.
- Give freedom to each act: can it be undone, what can it cost, who would notice? Climb on evidence, and fall back without a meeting.
- One page, with a "wins when" for each refused option, and a trial that can say both yes and no.

**Next: [8.27 Agents That Start Themselves](27-agents-that-start-themselves.md).** The agents in our designs so far wait until somebody writes to them. Some of the most useful ones start by themselves, and then they have to know when to stay silent.

## Further reading

- Anthropic, [*Building effective agents*](https://www.anthropic.com/engineering/building-effective-agents) (2024).
- Lesson [3.35](../../03-data-engineering/advanced/35-from-request-to-data-design.md) takes the same step for a data system.
