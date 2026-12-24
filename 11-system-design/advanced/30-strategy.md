# 11.30 Writing a Strategy

Everybody at the planning meeting likes the new machine learning strategy. It has a vision ("be the most trusted name in smart retail"), five goals (quality, speed, cost, innovation, people) and fourteen projects. Every team finds its own project on the list. The meeting ends early.

Three weeks later, two teams need the same engineer. They open the strategy to see who should get them. It does not say. Both projects are on the list, and both support "innovation".

A document that cannot settle that question is not a strategy. It is a list of wishes. This lesson shows how to write one that can.

By the end you will be able to:

- find what really slows a group down, using dates and not opinions
- turn that into a few choices that rule things out
- write a two-page strategy with its cost, its losers and the case against it
- name the result that would show you are wrong

**You need:** lessons [11.21](../intermediate/21-unit-cost.md) and [11.25](25-decisions.md). **Time:** about 2 hours, on paper.

The company, its people and all its numbers are an example that we made up. A person costs \$20,000 a month, or \$240,000 / 46 = \$5,217 for each working week.

## 1. What a strategy is made of

Richard Rumelt's book *Good Strategy Bad Strategy* gives the most useful short answer. He says that [the core of a strategy has three parts](https://fs.blog/a-primer-on-strategy/):

1. **Diagnosis.** What is going on here? What is the main obstacle?
2. **Guiding policy.** The general approach to that obstacle. We will call these *guiding choices*.
3. **Coherent action.** Steps, people and money that carry it out and support each other.

Look at the opening document again. "Be the most trusted name" is a hope. "Improve quality" is a goal. Neither one says what is in the way. And a goal is not a strategy: "launch faster" tells nobody what to do on Monday, or what to stop.

| Document | Question it answers |
|---|---|
| Goal | Where do we want to be? |
| **Strategy** | What is in the way, and which approach do we choose to get past it? |
| Roadmap | What do we build, in which order? |
| Decision record ([11.25](25-decisions.md)) | What did we choose in this one case, and why? |

The roadmap comes *after* the strategy. If you write it first, you will write a strategy that explains the projects you already had.

### A test for each choice

Turn the sentence around and ask whether a sensible person could want the opposite.

- "We will build high-quality models." The opposite is "we will build bad models". Nobody wants that, so the sentence decides nothing.
- "Teams must use the shared test system, even if their own is better for them." The opposite is "each team keeps the tool that suits it best". Sensible people want exactly that. So this is a real choice.

If nobody could object to your strategy, it will not help anyone to choose.

## 2. Diagnosis: follow the calendar

Our example company, **Fernhill**, sells furniture online. It has 40 machine learning staff: six product teams of five people, a platform team of six, and a research group of four. The head of engineering says: "ML is too slow. Find out why, and tell us what to do."

The simple method is to ask people. The research group says that training is slow, and wants faster GPUs. The product teams say that they need more people. Data engineers say that the data is bad. Each of them is honest, and each one sees the part they stand next to.

So look at dates. Take the last six launches, one from each team, and find from tickets, commits and messages when each stage began and ended.

| Launch | Data | Training | Testing | Release | Total weeks |
|---|---|---|---|---|---|
| 1 | 1.5 | 1 | 3 | 1.5 | 7 |
| 2 | 1.5 | 0.5 | 4 | 2 | 8 |
| 3 | 2 | 1 | 4 | 2 | 9 |
| 4 | 2 | 1 | 5 | 2 | 10 |
| 5 | 2.5 | 1 | 6 | 2.5 | 12 |
| 6 | 2.5 | 1.5 | 8 | 2 | 14 |
| **Average** | **2** | **1** | **5** | **2** | **10** |

Two things stand out.

**Testing is half of the time.** Five weeks of ten.

**Testing is also why launches differ.** Without it, the six launches took 4, 4, 5, 5, 6 and 6 weeks. That is a narrow range. Testing alone ran from 3 weeks to 8. If you want to know why one launch is late, look there first.

Six launches are few. The table cannot tell you that testing takes 5.0 weeks and not 4.5. It does not have to. It has to tell you that testing is far bigger than training, and it does so in all six rows.

### How much can each fix save?

![Three ways to spend the effort: today, faster training, faster testing](../images/launch-time.svg)

Making training twice as fast saves half a week: $0.5 / 10 = 5\%$. Making testing twice as fast saves 2.5 weeks: $2.5 / 10 = 25\%$.

The general rule: if a stage takes a share $s$ of the total, and you make it $k$ times faster, you save

$$
\text{saving} = s\left(1 - \frac{1}{k}\right)
$$

For training, $s = 0.1$. With $k = 2$ we get $0.1 \times 0.5 = 5\%$. Now let $k$ grow without limit, so that training takes no time at all: the saving is still only 10%. **No GPU at any price can save more than one week in ten.** That ends the argument about faster machines, for this problem.

### Keep asking why

"Testing is slow" is not yet a diagnosis. What happens in those five weeks? Break it down in the same way:

| Part of testing | Weeks today | What we think is possible | How |
|---|---|---|---|
| Collecting and labelling test examples | 2 | 0.5 | Keep them from the last launch |
| Agreeing on what counts as good enough | 1 | 0.5 | Write it down before training |
| Waiting for people who check answers | 1.5 | 1 | Book them in advance |
| Running the tests | 0.5 | 0.5 | No change |
| **Together** | **5** | **2.5** | |

Now we can see it. The tests themselves run for half a week. The rest goes on building a new test set each time, and throwing it away.

The third column is a set of guesses. We will come back to how they could be wrong.

So the diagnosis is: **launches take ten weeks because every team builds its test from nothing, each time.** Somebody can check this sentence against the calendar and tell you that it is false. That is what makes it a diagnosis and not an opinion.

## 3. Is it worth the money?

The work needs three people for six months: $3 \times 6 \times 20{,}000 = \$360{,}000$. After that, half a person keeps it running, \$120,000 a year.

**What do we get back in work?** Say that testing keeps three people half busy. Today that is $5 \times 3 \times 0.5 = 7.5$ person-weeks a launch, and half of it would be saved: 3.75. The six teams launch about twice a year each, so 12 launches:

$$
12 \times 3.75 = 45 \text{ person-weeks} \times \$5{,}217 = \$235{,}000 \text{ a year}
$$

After upkeep, \$115,000 is left. The \$360,000 comes back in $360 / 115 = 3.1$ years.

That is a weak case, and you should be the one to say so. If you hide it, the finance lead will find it.

**What do we get from being earlier?** Twelve launches, each 2.5 weeks earlier, make 30 launch-weeks a year. To pay back within the first year after the system is ready, those weeks must cover what saved work does not:

$$
\frac{360{,}000 + 120{,}000 - 235{,}000}{30} = \$8{,}200 \text{ for each week that a launch comes earlier}
$$

Now there is a clear question for the people who own the products: *is an average launch worth more than \$8,200 a week to us?* They can look at the last six and answer. If they say \$20,000, the plan is strong. If they say \$2,000, it is not, and the honest strategy may be to leave launches alone and work on something else.

Notice that we did not invent a value for a launch and multiply until the total looked good.

## 4. The document

Here it is, complete. It takes about two printed pages. Fernhill's product heads answered the question above with "between \$10,000 and \$25,000 a week, from the last six launches".

> ### Fernhill: machine learning strategy for 2027
>
> **Author:** principal engineer. **Decision by:** head of engineering, 29 January 2027. **Status:** proposed.
>
> **In short.** Our launches take ten weeks, and half of that is testing. Each team builds its test from nothing. We will build one shared way to test, and pay for it by stopping three other things. It takes three people for six months (\$360,000), and we ask for no new staff. We expect launches in 7.5 weeks by the end of the year.
>
> **Diagnosis.**
> 1. The last six launches took 7 to 14 weeks, 10 on average: data 2, training 1, testing 5, release 2.
> 2. Testing explains most of the difference between them. The other stages together took 4 to 6 weeks, and testing took 3 to 8.
> 3. Running tests takes half a week. The rest is collecting examples, agreeing on a pass mark, and waiting for people to check answers. Little of this work is reused.
> 4. Training is not the obstacle. If it took no time at all, a launch would still take nine weeks.
>
> **Guiding choices.**
> 1. **One shared test system before any other platform work.** This rules out a new training cluster and a new feature platform this year.
> 2. **Test sets are kept and owned like code.** Each product has a named owner for its test set. This rules out sets that are made for one launch and thrown away.
> 3. **The pass mark is written before training starts.** This rules out choosing it when the result is known, even when a date is close.
>
> **What we will do.**
>
> | Action | Who | Done when |
> |---|---|---|
> | Build the shared system with the search and pricing teams | 1 platform, 1 search and 1 research engineer, February to July | Both teams have launched through it |
> | Name a test set owner in each product | Six team leads, by 26 February | A list with six names |
> | Book two half-days a week of checking time | Customer service lead, from March | Checks take a week or less |
> | Move the other four teams, at their next launch | Platform team, August to December | Each has launched through it once |
>
> **What we stop.**
> - The larger training cluster. The request is declined for 2027.
> - The research project on 3D room pictures, until July. One of its four people joins this work.
> - New work on test tools inside single teams, from today.
>
> **Who loses.** The research group loses a quarter of its people for six months, and the cluster it asked for. The search team must give up its own test tool. It is a good tool, and for that team the shared one will be worse at first. The first two teams will be slower on their launches in spring. We have spoken to all three leads. The research lead does not agree with the order of the work, and their view is below.
>
> **What it costs and brings.** \$360,000 once, then \$120,000 a year. Saved work is worth about \$235,000 a year, which alone would need 3.1 years to pay back. The case rests on earlier launches: 30 launch-weeks a year. It pays back in the first full year if a week is worth more than \$8,200. Product heads estimate \$10,000 to \$25,000.
>
> **The case against.** *Written with the research lead.* Six launches is a small sample, and four of them were small changes to old models. If 2027 brings larger models, training will take far more than one week, and we will have declined the cluster in the year we needed it. Shared tools also tend to serve the average team, and lose what made each team's own tool good. *Our answer:* no team has a larger model in its 2027 plan. If one is approved, trigger 2 below opens this question again. The second risk is real, which is why search helps to build it.
>
> **First 90 days.**
> - Day 30: three people have started, six owners are named, and the pricing team's old test examples are saved in one place.
> - Day 60: pricing runs its next model through a rough version, side by side with its old method. We compare the two verdicts.
> - Day 90: search does the same. We publish the weeks spent on testing for both, good or bad.
>
> **We are wrong if:**
> 1. the first two launches through the system still need more than 3.5 weeks of testing. Then we stop before moving the other four teams, and look at the diagnosis again.
> 2. an approved project needs more than three weeks of training for each launch. Then we reopen the cluster decision.
> 3. launches get faster but more bad ones reach customers. We count launches that we had to take back, each quarter.
>
> **We ask for:** a yes to the three guiding choices and the three stops, by 29 January. If there is no decision, each team will go on building its own tests, and the cluster request returns in the spring budget.

## 5. Why it is written this way

**It starts with the answer.** Many readers stop after the first paragraph. It holds the problem, the choice, the price and the expected result.

**Each choice says what it rules out.** Go back to the two teams who need the same engineer. One wants them for the shared test system, the other for a feature platform. Choice 1 answers that in one line, with no meeting.

**"What we stop" pays for "what we do".** Three engineers do not appear from nowhere. If the document says only what starts, the people reading it will do the old work *and* the new work, badly.

**The losers are named.** They know already. If the document is silent, they will conclude that you did not notice, or that you hoped they would not. And "for that team the shared one will be worse at first" is more convincing than any promise.

**The case against is written with a person who holds it.** You cannot write it well alone, because you do not believe it. Lesson [11.31](31-influence.md) shows how to do this.

**The failure has a number and a date.** The plan hopes for 2.5 weeks of testing, and it stops at 3.5. Why leave a gap? The first two teams use an unfinished system, so 2.5 would be unfair. But at 3.5 we save only 1.5 weeks of ten, 15%, and if we got no further, the money case would be much weaker. Between the two, we go on and watch.

**It asks for something.** A strategy that ends with "thoughts welcome" gets thoughts. This one asks one person for a yes by one date, and says what happens if nobody answers.

## 6. From the paper to daily work

**Talk before you publish.** No lead should read about their loss in a document. The next lesson is about that.

**Use it in real choices.** A strategy lives when somebody says in a planning meeting: "this breaks choice 1, so do we decline it, or change the strategy?" Both answers are fine. Ignoring it is not. If nobody has mentioned it for two months, it is dead, however good it was.

**Allow exceptions, and count them.** A team may have a good reason to skip a choice. Let them ask in writing, with a decision record. One exception is normal. If four of six teams need one, the choice is wrong.

**Expect the obstacle to move.** Suppose it works. A launch then takes 2 + 1 + 2.5 + 2 = 7.5 weeks. Testing is still the largest part, but halving it *again* saves $1.25 / 7.5 = 17\%$ and probably costs more, because the easy part is gone. Data and release, at 2 weeks each, now look just as interesting. A diagnosis has a life of about a year here. Collect the same table again before you write the next one.

**Shorter is not the same as more.** Lesson [11.5](../beginner/05-queues.md) has Little's law: work in progress = rate × time. Twelve launches a year at ten weeks each means $12 \times 10 / 52 = 2.3$ under way at once. At 7.5 weeks it is 1.7. If the teams keep starting twelve a year, you get the same twelve launches, each one sooner. You get *more* launches only if somebody has ideas and time to start more. Do not promise both.

### If you do not know where to start

Will Larson suggests a humble method: [write five design documents, then look for what they have in common](https://lethain.com/good-engineering-strategy-is-boring/). If the same argument appears in three of them, for example where to keep features, then settling it once is a strategy. It will be short and rather boring. That is a good sign.

## 7. Where it breaks

**The diagnosis is chosen to fit a solution.** Somebody wanted a shared test system all along, and measured until it looked right. Protect yourself: choose the launches *before* you look at them (the last six, not six good examples), and let a person who wants another solution check the table.

**You measure what is easy to see.** Tickets show when testing began. They do not show the three weeks in which nobody dared to start. Ask each team one more question: "what did you want to launch this year, and never began?"

**The average hides a team.** If five teams had testing at 4 weeks and one at 10, the average would again be 5. The right plan would then be to help one team. Look at the rows before the last line.

**Too many choices.** With nine guiding choices, each project fits some and breaks others, and you are back at the list of wishes. Find the one that the others depend on.

**The author falls in love.** Two launches need four weeks of testing, and the author says that the third will be better. This is why the stop rule is written in January, when nobody has anything to defend yet.

## Exercises

**1. Another diagnosis.** A launch takes 12 weeks: data 5, training 2, testing 2, release 3. Compare making data work twice as fast with making training four times as fast. (Answer: data saves $2.5 / 12 = 21\%$. Training saves $1.5 / 12 = 12.5\%$. Even free training would save only $2 / 12 = 17\%$, less than the data work.)

**2. The money again.** Fernhill launches only 6 times a year, not 12. What must a week be worth for the plan to pay back in the first full year? (Answer: saved work is $6 \times 3.75 = 22.5$ person-weeks, \$117,400. There are $6 \times 2.5 = 15$ launch-weeks. $(480{,}000 - 117{,}400)/15 = \$24{,}200$. That is almost at the top of what the product heads estimated, so the plan is now doubtful.)

**3. Real choice or not?** Use the turn-around test: (a) "We put the customer first." (b) "We buy tools, and build only what uses our own data." (c) "We will use AI responsibly." (d) "No new model without somebody on call for it, even if that delays a launch." (Answer: b and d are choices. Sensible people want the opposite of each. a and c rule nothing out until you say what you would give up for them.)

**4. Write the other strategy.** The research lead believes that larger models will decide the next two years. Write their strategy in half a page: diagnosis, two choices, what stops, and what would show that it is wrong. Make it good enough that they would sign it. Which fact would decide between their plan and yours?

**5. Your own group.** Take the last six things your team finished. Make the table from section 2 out of dates, not memory. Which stage did you expect to be the longest?

## Check yourself

<details>
<summary>What is the difference between a goal and a strategy?</summary>

A goal says where you want to be. A strategy says what is in the way, which approach you choose, and what you give up for it.
</details>

<details>
<summary>Training takes 10% of a launch. How much can a much faster GPU save?</summary>

At most 10%, even if training took no time at all.
</details>

<details>
<summary>Everybody likes your strategy at once. Good news?</summary>

Probably not. Look for the sentence that costs somebody something. If there is none, it has not chosen between things that people want.
</details>

## Summary

- A strategy has a diagnosis, a few guiding choices, and actions that fit together.
- Diagnose with dates. At Fernhill, testing took half of the time and explained most of the delays.
- A stage with a share $s$ of the time can never save more than $s$.
- Each guiding choice must rule out something that a sensible person wants.
- Say what stops, who loses, the best case against, the first 90 days, and which result would prove you wrong.
- Show the weak side of your own sum before somebody else does.

**Next: [11.31 Getting Agreement and Difficult Conversations](31-influence.md).** The document is ready, and three people will not like it. Now we talk to them.

## Further reading

Both pages were opened on 23 December 2026.

- Richard Rumelt, *Good Strategy Bad Strategy* (2011). A short account with quotations is at [Farnam Street](https://fs.blog/a-primer-on-strategy/).
- Will Larson, [*Good engineering strategy is boring*](https://lethain.com/good-engineering-strategy-is-boring/). How to grow one from real design documents.
