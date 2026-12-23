# 11.22 Choosing Problems and Recording Decisions

A product team pays for a language model by the request. Eighteen months ago, four people met, compared this with renting their own GPUs, and chose to pay by the request. One of them wrote "agreed, API for now" in the team chat.

Today a new manager asks why the team does not run its own model. Nobody remembers the numbers. Two of the four people have left. So the team does the comparison again, gets a slightly different answer because the prices have changed, and argues for two weeks. This is the third time.

The first decision may have been right. But the reason was lost, and nobody had written down a more useful thing: *what would have to change before we choose differently?*

By the end you will be able to:

- choose between several problems by cost, time limit and who else could solve them
- say which decisions deserve a document, and which do not
- write a one-page decision record with a condition for opening it again
- try a new technology in steps, each with a pass mark and a stop date
- score your own past predictions

**You need:** lesson [11.17](17-unit-cost.md), whose sum we use here. **Time:** about 2 hours, on paper.

All companies, people and money amounts below are examples, unless a link says otherwise. For people we use \$20,000 a month, as in the rest of this part. With 46 working weeks of 40 hours, that is \$240,000 / 1,840 hours, or about \$130 an hour.

## 1. What changes when you become a principal

Job titles differ between companies. The change underneath is mostly about what you are handed.

| | Senior engineer | Principal engineer |
|---|---|---|
| **What you are given** | A problem | A worry, such as "our model costs feel high" |
| **What you hand back** | A working system | A clear problem, a choice, and people who can carry it out |
| **How you get things done** | You build them | Others build them, and most do not report to you |

If you solve every hard problem yourself, the other problems wait for you, and nobody else learns. So the first decision is always the same one. **Which problem gets your time?**

## 2. Three problems, one of you

You have about twelve weeks this quarter. Three problems are on the table.

- **A. Slow tests.** Thirty engineers each lose 1.5 hours a week waiting for them. A fix takes about six weeks.
- **B. A contract.** The agreement with a data labelling vendor renews in ten weeks, for three years. Three teams use it, and nobody has checked whether it still fits. A proper review takes four weeks.
- **C. A new recommendation model.** It is the most interesting work. It takes twelve weeks.

The simple method is to pick the most valuable one, or, more honestly, the most interesting one. Three questions do better.

### Question 1: what does it cost to wait?

What do we lose if nobody touches it for a quarter?

**A.** $30 \times 1.5 \times 46 = 2{,}070$ hours a year. At \$130 an hour that is \$269,100 a year. Waiting one quarter costs a fourth of it, about \$67,000.

**B.** Suppose a review has a 40% chance of finding terms that save \$100,000 a year. Over three years the expected saving is $0.4 \times 3 \times 100{,}000 = \$120{,}000$. If we wait a quarter, the contract has renewed, and all of it is gone.

**C.** Suppose there is a 50% chance that the model adds \$120,000 of profit a year. That is \$60,000 a year on average, so waiting one quarter costs about \$15,000.

### Question 2: is there a time limit?

A and C lose value at a steady rate. The value of B falls to zero on one day. Problems with a cliff go first when the sums are close, because the others will still be there.

### Question 3: who else could do it?

A needs a good engineer who knows the build system. The platform team has two. C needs someone who knows recommendations, and that team has them. B needs somebody whom all three teams trust, who can read a contract *and* test the product. At the moment, that is you.

| | Cost of waiting a quarter | Time limit | Who else? | Your part |
|---|---|---|---|---|
| A. Slow tests | \$67,000 | None | Two people on the platform team | Write half a page with this sum, get it staffed |
| B. Contract | \$120,000 | 10 weeks | Nobody | **Do it** |
| C. New model | \$15,000 | None | The recommendation team | Review their design |

Look at A. Over three years it is worth far more than the contract, and it is still not your job to fix. Your job is to make sure it *gets fixed*. If you took it yourself, you would save the company the same hours, and lose the contract.

### How much do you trust these numbers?

The 40% is a guess. If you change it until your favourite wins, you are using numbers as a costume. Test it instead. Four weeks of your time cost about $4 \times 5{,}217 = \$20{,}870$ (\$240,000 / 46 a week). The review covers its own cost if

$$
p \times 300{,}000 > 20{,}870 \quad\Rightarrow\quad p > 7\%
$$

You do not need to know whether the chance is 30% or 50%, only that it is above 7%. That is how to use rough numbers: **find the value at which your choice would change, then ask which side you are on.**

Then tell people what you are *not* doing, and why: "I am on the contract until March. I have asked the platform team to take the tests. I can review the model design, but I will not build it." A clear no lets others plan.

## 3. Which decisions need a document?

Most do not. If you write down everything, nobody reads any of it.

A 2016 [letter to Amazon's shareholders](https://www.aboutamazon.com/news/company-news/2016-letter-to-shareholders) makes a useful distinction. Many decisions are "reversible, two-way doors", and for those a light process is enough: if you are wrong, you walk back. (See also lesson [11.1](01-from-request-to-design.md).)

Write a record if at least one of these is true:

1. **Going back is expensive.** Data will be stored in a new form, a contract signed, or a public interface promised.
2. **It binds people outside the room.** Another team will have to live with it.
3. **It will be asked again.** The choice was close, or somebody lost.
4. **The reason will not be visible in the code.** Code shows what you chose. It never shows what you turned down.

Is it worth the time? Say a record takes three hours to write, and five people read it for 20 minutes each: 4.7 hours. Having the argument again takes six people for an hour, and somebody two days to redo the analysis: 22 hours. The record pays for itself if the chance of preventing one repeat is above $4.7 / 22 = 21\%$.

## 4. A complete record

These documents are called **architecture decision records**, or ADRs. Michael Nygard's [2011 post](https://www.cognitect.com/blog/2011/11/15/documenting-architecture-decisions) made them popular. He asks for five parts: title, context, decision, status and consequences. We add two parts that matter when money and models change quickly: the options that lost, and when to look again.

Here is the record that the team in our opening story should have written. The sum comes from lesson [11.17](17-unit-cost.md).

> ### Decision 14: Use the API for the support assistant now. Look again at 8 million requests a month
>
> **Status:** accepted, 12 January 2027. **Decided by:** head of product engineering. **Written by:** principal engineer. **Asked for advice:** support, finance, security.
>
> **Context.** The support assistant answers 2.5 million requests a month. Volume has been growing by about 10% a month. An outside API passes our test set at \$0.004 a request, so we pay \$10,000 a month. Some engineers want to run an open model on our own GPUs, to lower the cost and to control changes. Nobody here has run a GPU service with people on call. Security has approved the API for this data.
>
> **Options.**
>
> | Option | Cost a month now | Main point for | Main point against |
> |---|---|---|---|
> | 1. Stay on the API | \$10,000 | No machines to run | Cost grows with every request |
> | 2. Three rented GPUs | \$32,023 | Cost stays flat until they are full | Needs people on call, and three times today's bill |
> | 3. One rented GPU | \$24,008 | Cheapest way to own it | When it fails, support stops |
>
> Options 2 and 3 count each GPU at \$5.49 an hour for 730 hours, plus \$20,000 a month for people. They leave out the cost of building the service.
>
> **Decision.** We will use the API. All calls go through one internal function, so that the model can be changed in one place. We will not build a GPU service this year.
>
> **Why.** At today's volume the API costs less than a third of option 2. The two cost the same at $32{,}023 / 0.004 = 8.0$ million requests a month. Option 3 breaks even sooner, at 6.0 million, but we do not accept one machine as a single point of failure for support.
>
> **Consequences.**
> - Good: no on-call duty for GPUs, and the team stays on product work.
> - Bad: our bill rises with volume. At 8 million requests it is \$32,000 a month.
> - Bad: the provider can change or withdraw the model. We keep our test set, and run it every week and before any change of version.
> - Neutral: we have not shown that three GPUs can carry 8 million requests. That needs a load test, which we will do only if we look again.
>
> **Look again when any of these happens:**
> 1. requests pass 8 million in a calendar month (alert on the cost dashboard, owner: support team lead)
> 2. the price per request changes by more than 25% in either direction (owner: finance partner)
> 3. a rule or a customer contract says that this data may not leave our own systems (owner: security)
> 4. 12 January 2028, if nothing has happened before
>
> **Disagreement on record.** One engineer expects us to need our own tuned model within a year, and thinks we should start learning now. We agree that it may happen. We prefer to pay for that learning when a quality result on our test set asks for it.

A new manager can now ask a better question: not "why did you do this?" but "has any of the four things happened?"

### Why each part is there

**The title is the decision.** "Decision 14: model hosting" would force people to open the file.

**The context holds facts that both sides accept.** Could a person who wanted option 2 sign it?

**The losing options get their best argument.** If option 2 had no point in its favour, an engineer who believes in it will think that you did not understand, and will open the subject again.

**The bad consequences and the disagreement are listed.** A record with only good points is an advertisement.

### Look again is not the same as move

There is a trap in the 8 million. It is tempting to read it as "at 8 million, we switch". But at 8.0 million, the two options cost the same, so moving saves nothing. Moving also costs money. Say it takes three people four months: $3 \times 4 \times 20{,}000 = \$240{,}000$. If we want that back within 24 months, we must save \$10,000 a month:

$$
0.004\,V - 32{,}023 = 10{,}000 \quad\Rightarrow\quad V = 10.5 \text{ million requests a month}
$$

So 8 million is the point where thinking about it starts to be worth the time, and about 10.5 million is where the move starts to pay, if three machines can carry it.

Is it dangerous to start only at 8 million? Suppose growth stays at 10% a month and building takes four months. The volumes in those months are 8.8, 9.7, 10.6 and 11.7 million, 40.8 million together. The API costs \$163,000, and three GPUs would have cost \$128,000. Starting late costs about \$35,000. Starting too early, on growth that never comes, wastes up to \$240,000. The late trigger is the cheaper mistake.

A good trigger has a number, a place where that number is measured, and a person who will see it. "If costs become too high" has none of them. Always add a date too, because the thing that changes may be one you did not think of.

## 5. Keep the records alive

Keep them in a folder of short, numbered text files next to the code. The site [adr.github.io](https://adr.github.io/) collects templates, but a plain Markdown file is enough.

Two rules keep them useful.

**Never rewrite an accepted record.** When you change your mind, write a new one, and mark the old one "replaced by decision 21". The old text shows what you knew at the time.

**Link from the code.** One comment above the function that calls the API, "see decision 14", reaches the next engineer at the right moment.

## 6. Trying new technology

Somebody returns from a conference with a new serving engine. The usual argument is about taste, and the loudest person wins.

Dan McKinley's essay [*Choose Boring Technology*](https://mcfunley.com/choose-boring-technology) gives a good way to think about it. Imagine that a company has about three "innovation tokens" to spend on unusual choices. He says himself that the model is approximate. The point is that the supply is limited, because each new tool brings failures that nobody has seen yet.

That tells you to be careful. It does not tell you how to say yes. For that, use a small ladder:

| Step | What it costs | Pass mark, written first | Stop date |
|---|---|---|---|
| **1. Read** | 2 days, one person | It solves a problem on our list, and somebody outside the seller reports using it for real work | End of the week |
| **2. Trial** | 2 weeks, two people | On *our* data and *our* load, it beats what we have by the amount we named | Two weeks from the start, no extension |
| **3. One real use** | 8 weeks, one team | It ran for a month under real load, and the team would choose it again | End of the quarter |
| **4. Default** | Guides, support, moving others | New projects use it unless they have a reason not to | Review after a year |

A tool can stop at any step, and that is a good result. Write one paragraph, "it was 5% faster and we needed 20%", and the next enthusiast can start from there.

### Write the pass mark first

Say you test a new serving engine. Before the trial you write: "Pass if it carries at least 20% more requests a second than our present engine, on last Tuesday's traffic, with 99 of 100 first tokens inside one second. Stop on 26 March."

Why 20%? Work it out from the cost of changing. If you rent ten machines at \$4,000 a month each, carrying 20% more on each means that you need $10 / 1.2 = 8.3$, so 9 machines, and save one: \$4,000 a month. If the move takes one person two months, \$40,000, it pays back in ten months. At 5% more, $10 / 1.05 = 9.5$, you still need ten machines and save nothing at all. The pass mark is where the change starts to be worth it, not where the tool starts to look good.

Now imagine the trial ends at 14%. The people who ran it like the tool, and say that two more weeks of tuning would get it there. Without a written mark, you would say yes. With one, the answer is: "It did not pass. Here is the note. We will look again when version 2 is out."

Let one person who doubts the tool take part, because the one who proposed it will find the path where it works. And ask on day one how you would *leave*: can the data be exported?

## 7. Were you right? Score yourself

You will make many predictions. Memory is kind to us, so write them down with a chance and a date:

> 3 February. "The vendor's quoted search time will not hold with our filters on." 80% sure. Checked by: load test on 1 March.

After some months, take all those where you said 80%. If your 80% means something, about eight in ten should have come true. This is **calibration**, the idea from lesson 4.11 (Can you trust the probability?), applied to a person.

Say you made ten such predictions, and **six came true**. How bad is that?

The **Brier score** is the average squared distance between the chance you gave and what happened, with 1 for "came true" and 0 for "did not". Lower is better.

$$
\frac{6 \times (0.8 - 1)^2 + 4 \times (0.8 - 0)^2}{10} = \frac{6 \times 0.04 + 4 \times 0.64}{10} = \frac{0.24 + 2.56}{10} = 0.28
$$

Compare it with two others. If you had said 60% each time:

$$
\frac{6 \times 0.16 + 4 \times 0.36}{10} = \frac{0.96 + 1.44}{10} = 0.24
$$

And if you had said 50% each time, a plain shrug, every term is 0.25, so the score is 0.25. **Your 80% scored worse than a shrug.** You did know something, since six of ten is more than half. You lost it by sounding too sure: the four misses give 2.56 of the 2.80.

**Could it be luck?** Ten is a small number. Suppose your 80% is honest. The chance of getting six or fewer out of ten is about 12% (add the binomial chances from 0 to 6). So one honest person in eight would see a result like yours. With 30 out of 50, the same sum gives about 0.1%, and then you should believe it. The sum also assumes that the predictions are separate. Ten guesses about one late project are really one guess.

What do you do with it? Read the four misses, and look for a kind. Perhaps all four were about how long *other* teams would need. Then you have learned something exact: ask them, or add time.

Do not judge a single decision by its result. A good choice can end badly, and a careless one can be lucky. For one decision, ask whether the record used what you could have known. For your judgement as a whole, count.

## 8. Where it breaks

**The trigger that nobody watches.** Volume passes 8 million in June, and somebody notices in November. A trigger without an alert or an owner is a wish.

**Always taking the problem only you can solve.** If the third question gives your name every quarter, the company has a weakness, and it is you. Bring a second person along, so that next time the answer is "two people".

## Exercises

**1. Choose.** You have one quarter. Problem D costs 12 engineers 2 hours a week each and has no time limit. Problem E is a certificate system that stops working in seven weeks and would take the shop offline. Fixing it takes one week, and any of four people could do it. What do you do about each? (Answer: D costs $12 \times 2 \times 46 = 1{,}104$ hours a year, about \$143,500, or \$35,900 a quarter. E has a cliff and must be done, but not by you. Name one of the four people as owner today, with a date well before week seven, and check that it is done. Then D is a fair candidate for your own time.)

**2. Move the trigger.** The API price falls to \$0.003 a request. Where is the new break-even against three GPUs, and at which volume does a \$240,000 move pay back in 24 months? (Answer: $32{,}023 / 0.003 = 10.7$ million. For payback, $42{,}023 / 0.003 = 14.0$ million. The price fell by exactly 25%, and trigger 2 says "more than 25%", so it does not fire.)

**3. Your own work.** Choose a decision your team made in the last year that people still argue about. Write the record now, in one page, and say honestly that it was written later. Give it to someone who disagreed. Do they accept the context section as fair?

## Check yourself

<details>
<summary>Volume reaches 8 million requests. Do we move to our own GPUs?</summary>

Not yet. At that point the monthly costs are equal and the move itself still has to be paid for. We look again: check the prices, run a load test, and do the sum with the cost of building included.
</details>

<details>
<summary>Six of your ten "80% sure" predictions came true. Are you overconfident?</summary>

Probably a little, but an honest forecaster would do this badly about 12% of the time. Keep counting, and read the misses to see what they have in common.
</details>

## Summary

- A principal is often handed a worry, not a problem. The first decision is which problem gets your time.
- Ask three questions: what does waiting cost, is there a time limit, and who else could do it?
- Write a record when going back is expensive, others are bound, the question will return, or the code cannot show the reason.
- A record has facts, options with their best arguments, the decision, its bad sides, and a trigger with a number, an owner and a date.
- Break-even is where you look again. The move must also pay for itself.
- Try new technology in steps. Write the pass mark and the stop date first.
- Write your predictions down with a chance, and score them in groups.

**Next: [11.23 Writing a strategy](23-strategy.md).** One record settles one question. When the same kind of question keeps coming back, you need a document that settles many at once.

## Further reading

All pages were opened on 23 December 2026.

- Michael Nygard, [*Documenting Architecture Decisions*](https://www.cognitect.com/blog/2011/11/15/documenting-architecture-decisions) (2011). Short, and written in the format it describes.
- [Architectural Decision Records](https://adr.github.io/). Templates, tools and background.
- Dan McKinley, [*Choose Boring Technology*](https://mcfunley.com/choose-boring-technology). Why every new tool has a cost that you pay later.
- Will Larson, [*Staff archetypes*](https://staffeng.com/guides/staff-archetypes/). Four ways to do a senior technical job.
