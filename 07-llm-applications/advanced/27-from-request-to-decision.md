# 7.27 From a Vague Request to a Decision

The owner of Oddwell Tool Hire comes back from a trade fair and says: "Put AI in the inbox." Somebody has already offered to build it in three weeks.

Nobody has asked what the inbox does today, which messages take the time, or what a wrong answer costs.

After this lesson you answer with one page. Sometimes the page says: do not build this.

By the end you will be able to:

- turn a wish into five questions that somebody can answer with a number
- put four options side by side, two of them without a model
- work out what each option leaves over in a day, and when it has paid for itself
- find the one or two guesses that turn the decision, and test the cheapest way
- write the memo, and say no in a way that helps

**You need:** section 4 of lesson [7.9](../beginner/09-answers-you-can-check.md) for the price of a mistake, and section 5 of lesson [7.18](../intermediate/18-serving-and-cost.md) for the price of a call. No code from either. **Time:** about 2 hours.

The sums are in [`code/request_to_decision_lab.py`](../code/request_to_decision_lab.py), in plain Python. The shop, its messages and all its amounts are an example made up for this course.

## 1. The wish behind the request

"Put AI in the inbox" is a solution. First find the problem. Five questions do most of the work:

1. **Who does what today?**
2. **How often, and how long does it take?**
3. **What would people do differently with the answer, or with the time?** If the honest reply is "nothing", stop here.
4. **What happens when it is wrong?** Who notices, and what does it cost?
5. **How would we see in a month that it helped?** Name one number that should move.

Here is what the shop replies, as example values:

- Two people at the counter answer 300 messages a day, in 3 minutes on average. That is $300 \times 3 = 900$ minutes, or 15 hours. At 20 pounds an hour, the inbox costs 300 pounds a day.
- With more time they would check returned tools, which now wait until the next morning.
- A wrong answer costs about 8 pounds. A customer drives to the shop for nothing, or gets a price that the shop then has to honour.
- In a month, the hours spent on the inbox should be lower, and the number of complaints should not be higher.

So **no option can bring in more than 300 pounds a day**, because that is all the inbox costs. Work out this ceiling first. If it is 5 pounds, the discussion is over.

## 2. Read 100 messages before you design

Draw 100 messages from last month at random, so that Saturdays and bad days are included. Read them, and sort them by hand:

| Kind | In 100 | What a reply needs |
|---|---|---|
| Opening hours, prices, address | 30 | One fact that is the same for everybody |
| Booking a tool | 25 | A free date, from the booking system |
| A question about a running hire | 20 | That customer's contract |
| Reporting a fault | 10 | A person, and fast |
| Something else | 15 | Reading |

An hour of this decides more than a week of building:

- **30 messages need no model.** The reply is the same each time.
- **45 need data that is not in any handbook.** An assistant that searches documents cannot help with them. It first needs access to bookings and contracts, which takes days to build and brings its own risks.
- **10 should never wait for a machine.** Somebody has a generator that smokes.

Are 100 messages enough? If 30 of 100 are simple, the true share is between 22% and 40% (the Wilson range of lesson [7.5](../beginner/05-build-the-test-first.md)). That is enough here.

Keep the 100 messages: they are the start of your test set. They hold names and phone numbers, so ask who may read them, and whether they may leave the shop, before you send even one to a model.

## 3. Four options, always

A request arrives with one option in it. Put at least four on the page:

1. **Do nothing.** Its price is what you pay today: 300 pounds a day.
2. **Do it without a model.** Send a fixed reply to the 30 simple messages. A list of words can pick them out.
3. **A model helps a person.** It writes a draft. A person reads it, changes it and sends it.
4. **A model answers alone.** Nobody looks before the customer does.

The second option is easy to forget. The first of Google's [Rules of Machine Learning](https://developers.google.com/machine-learning/guides/rules-of-ml) says "Don't be afraid to launch a product without machine learning" (read on 24 December 2026). In lesson [4.2](../../04-machine-learning/beginner/02-what-a-model-has-to-beat.md) this simple rival is called the baseline.

Google's [guide for product teams](https://pair.withgoogle.com/guidebook-v2/chapter/user-needs/) (read on the same day) says that AI is probably better for understanding natural language, and probably *not* better when the information is static or limited, or when costly errors must be kept to a minimum. One inbox holds both kinds.

A model that takes several steps by itself would be a fifth option. Lesson [8.5](../../08-ai-agents-security/beginner/05-workflow-or-agent.md) says when a job needs that.

## 4. What is each option worth in a day?

$$
\text{left over} = \text{time saved} - \text{extra wrong answers} - \text{calls}
$$

"Extra" means compared with today. People make mistakes too, and those are already in today's cost.

**The fixed replies** touch 90 messages. At 3 minutes each, that saves 4.5 hours, or 90 pounds. Suppose 1% of the 90 get the wrong reply, because the word list caught another kind of message. That is 0.9 wrong answers at 8 pounds, or 7.20. Left over: 82.80.

**The draft.** Suppose 70% of the drafts can go out as they are, and reading and sending takes 1 minute. The other 30% are bad. The person reads the draft, drops it and writes a reply: 3.5 minutes, *longer than without the draft*. On average:

$$
0.7 \times 1 + 0.3 \times 3.5 = 0.7 + 1.05 = 1.75 \text{ minutes}
$$

So a draft saves 1.25 minutes and not 3. For 300 messages that is 6.25 hours, or 125 pounds. Suppose 1% go out wrong because the person missed it: 24 pounds. For the calls we take 0.4 pence a message, so 1.20 a day. Lesson 7.18 shows the sum for your own prompt.

**Answering alone** saves all 15 hours, or 300 pounds. Suppose 8% of the replies are wrong: 24 a day, at 8 pounds each, is 192.

One day of building costs 400 pounds. The 15 and the 40 days include the connection to bookings and contracts.

| Option | Time saved | Wrong answers | Calls | Left over a day | To build |
|---|---|---|---|---|---|
| Do nothing | 0 | 0 | 0 | 0 | 0 |
| Fixed replies | 90 | 7.20 | 0 | **82.80** | 2 days: 800 |
| Draft for a person | 125 | 24 | 1.20 | **99.80** | 15 days: 6,000 |
| Answers alone | 300 | 192 | 1.20 | **106.80** | 40 days: 16,000 |

The calls hardly matter: at ten times the price, the draft would still leave 89 pounds. Answering alone loses almost two thirds of its savings to mistakes.

### Compare each option with the one before it

"The draft pays back in $6000 / 99.80 = 60$ days." That compares it with doing nothing. Compare each option with the one that is a step cheaper:

| Step | More a day | More to build | Paid back after |
|---|---|---|---|
| Nothing to fixed replies | 82.80 | 800 | 10 days |
| Fixed replies to draft | 17.00 | 5,200 | 306 days |
| Draft to answers alone | 7.00 | 10,000 | 1,429 days |

**Do the fixed replies this week.** And do not spend 10,000 for 7 pounds a day.

### The options are not rivals

The shop can have both. Do the fixed replies first. What would drafts bring for the 210 messages that are left?

Not simply 70% of the value above. The simple messages were easy for the model too. In the worst case, all 90 were among the 210 good drafts (70% of 300). Then only 120 good ones are left for 210 messages, or 57%:

- Time with drafts: $120 \times 1 + 90 \times 3.5 = 435$ minutes, against $210 \times 3 = 630$ today. That saves 195 minutes, or 65 pounds.
- Wrong answers: 1% of 210 at 8 pounds is 16.80. Calls: 0.84.
- Left over: 47.36 a day. The build costs 6,000, so it pays back after 127 days.

So the draft is worth much more *after* the fixed replies (47.36 a day) than *in place of* them (17.00). Always ask whether you can have both, and in which order.

The same look at answering alone: if all 24 wrong answers were among the harder 210, it leaves $210 - 192 - 0.84 = 17.16$ a day, and 16,000 come back after 932 days. That stays a no.

> Run it yourself: `python code/request_to_decision_lab.py table --messages 300 --wrong 8`

Read the last column first. A few days in one row and very many in the next means: take the small step first. Then put your own numbers into the two dicts at the top.

## 5. What would change your mind?

Every input was a guess. Move one at a time and see whether the *decision* moves.

**The price of a wrong answer.** With 2 pounds in place of 8, answering alone would leave $300 - 48 - 1.20 = 250.80$. The fixed replies would leave 88.20. The step from one to the other then costs 15,200 and brings 162.60 a day, so it pays back in 93 days. One number, another decision.

**The number of messages.** Every line of the sum grows with it. Twice as many messages halve the days to pay back, and the order of the options stays the same.

### Where exactly does it turn?

Set two options equal and solve for $w$, the price of a wrong answer. The draft and answering alone pay the same for calls, so those cancel:

$$
125 - 3w = 300 - 24w \quad\Rightarrow\quad w = \frac{175}{21} = 8.33
$$

Our guess was 8. So the order of these two options hangs on 33 pence, in a number that somebody said across the counter. **Never decide on a difference like this.** The table says "about the same", and then the cheaper one to build wins.

> Run it yourself: `python code/request_to_decision_lab.py turn wrong_cost`, and then the same with `wage` and `wrong_rate`

How to read it:

- **The value is far from anything you believe.** Stop discussing this guess.
- **The value lies inside your range of belief.** It turns the decision, so measure it.
- **"No such value".** This guess cannot change the order of the two.

### Give each guess a low and a high

The sum is exact to the penny. The inputs are not. So do it twice more, with your worst and your best honest guesses.

*The fixed replies.* Low: 20% are simple, each saves only 1 minute, because simple messages are quick, and 3% go wrong. That is 60 messages, 1 hour, 20 pounds, minus $1.8 \times 8 = 14.40$. Left over: 5.60 a day, paid back after 143 days. High: 40% are simple, with the other values as before. Left over: 110.40 a day. Even the bad case loses no money, so there is no reason to study it further.

*The draft, for the 210 other messages.* Let $g$ be the share of good drafts. A message saves $3 - (g + 3.5(1 - g)) = 2.5g - 0.5$ minutes. For 210 messages at 20 pounds an hour, minus 17.64 for mistakes and calls, a day leaves

$$
175g - 52.64
$$

| Good drafts | Left over a day | Paid back after |
|---|---|---|
| 40% | 17.36 | 346 days |
| 50% | 34.86 | 172 days |
| 60% | 52.36 | 115 days |
| 70% | 69.86 | 86 days |

Here the guess decides everything. Below 30% good drafts, the draft loses money every day. Measure this number first, and the price of a wrong answer second.

## 6. The cheapest test that can say no

You could build the draft product and see. That is a test for 6,000 pounds. Here is one for two days:

1. Take 100 old messages **of the kinds that would get a draft**. Leave out the simple ones, or they will flatter the result. Remove names and numbers.
2. Let a model write a draft for each, in an afternoon. Paste the booking or contract into the prompt by hand.
3. The two people who answer today mark each draft: **send**, **change** or **useless**. They do not see each other's marks.
4. Compare with a rule that you wrote *before* step 1.

**Where does the rule come from?** From the decision. The owner wants the money back within 120 working days, so the draft must leave $6000 / 120 = 50$ pounds a day. Solve for $g$:

$$
175g - 52.64 = 50 \quad\Rightarrow\quad g = \frac{102.64}{175} = 0.587
$$

Rounded up: **fewer than 60 of 100 ready to send, and we stop.** Only "send" counts.

What does a pass prove? 60 of 100 has a 95% range of 50% to 69%. At 50%, the money comes back after 172 days, not 120. So a pass at 60 says "worth a small first version", not "proven". If the owner could not live with 172 days, ask for 69 of 100, where the low end is 59%.

## 7. Who checks, and until when?

"A person checks everything" sounds safe. But after fifty good drafts, it is easy to stop reading and click. So decide at the start which kinds of message need a person, and until when.

Lesson 7.9 gives the rule: answer alone only when the chance $p$ of being right is above $c_w / (c_w + c_r)$. Here a wrong answer costs 8 pounds. A message handed to a person costs 3 minutes, or 1 pound. So

$$
p > \frac{8}{8 + 1} = 89\%
$$

But the price differs from kind to kind. Suppose a wrong reply to "the generator smokes" costs 100 pounds: then the limit is $100/101 = 99\%$. **Give each kind its own limit.** Start where a mistake is cheap, and leave some kinds with people for good.

**When may a kind go out alone?** When the *low end* of its range is above its limit. If every checked reply was right, $n$ in a row, the low end is $n / (n + 3.84)$. For 89% you need $n = 31$ without a single mistake. For 99% you would need 385.

**Is the person still reading?** Watch the share of drafts that they change. If it falls towards zero while the model stayed the same, they stopped.

## 8. The memo

One page, with the decision first, because some readers stop there:

> **To:** the owner. **Date:** 4 May. **Decision needed by:** 8 May.
>
> **Decision.** We set up fixed replies for questions about prices, hours and the address this week. It takes two days and costs 800 pounds. We do not build a system that answers alone. For drafts on the other messages, we ask for two days for a test, and decide on 18 May.
>
> **Today.** 300 messages a day, 15 hours, about 300 pounds. We read 100: 30 need the same simple reply, 45 need the booking system or a contract, 10 are faults.
>
> **The options.**
>
> | | Left over a day | To build | Paid back after |
> |---|---|---|---|
> | Do nothing | 0 | 0 | |
> | **Fixed replies** | **about 80** | **800** | **10 days** |
> | Then drafts for the rest | about 50 | 6,000 | about 130 days |
> | Or a model alone for the rest | about 20 | 16,000 | more than 2 years |
>
> **What could turn this.** *Good drafts:* we guess 57%. Below 30% we lose money every day. *A wrong answer:* we guess 8 pounds. At 2 pounds, answering alone becomes interesting. Please check this with the counter.
>
> **The test.** 100 old messages without the simple ones. The two people at the counter mark each draft. **Fewer than 60 ready to send, and we stop.**
>
> **What it will not do.** Send anything on its own, apart from the fixed replies. Reports of faults go to the top of the pile.
>
> **Who can switch it off.** Anybody at the counter, with one setting. Then all messages come in as they do today.
>
> **When we look again.** On 18 May with the test. In June with the inbox hours and the complaints.

It names no model, and its numbers are rounded, because they are guesses. A blank form is in [`code/decision_memo.md`](../code/decision_memo.md). Before you spend 15 days, look for a product that already does it. The guide [*What We've Learned From A Year of Building with LLMs*](https://applied-llms.org/) has a heading for this: "Don't Build LLM Features You Can Buy" (section 3.2.4, read on 24 December 2026). The comparison over several years is in lesson [11.26](../../11-system-design/advanced/26-build-or-buy.md).

### How to say no

"No" alone makes people go to somebody who says yes. A useful no has three parts:

1. **A smaller thing that you will do**, with a date.
2. **The number that stands in the way.** Not "the technology is not ready", but "at 8% wrong answers we lose 192 pounds a day".
3. **What would change your answer.** "If a wrong answer costs 2 pounds, I will propose it myself."

## 9. Where it breaks

**Nobody asks what happens with the saved time.** Four and a half hours a day are worth 90 pounds only if something changes: fewer extra shifts, or tools that are checked the same day.

**The pilot uses the easy messages.** Whoever picks them wants the project to work. Draw at random, from the kinds that you will really send.

**The value is counted twice.** The website team promises to remove the simple messages with a better page. You promise to answer the same messages. Both memos contain the same 90 pounds.

**The stop rule bends.** After two weeks of work, 58 looks a lot like 60. So the rule carries a date, and somebody other than the builder reads the result.

**The build is not the end of the cost.** Prices change, and so do models. Our table leaves this out. If somebody spends one hour a day on the drafts, at the same 20 pounds, 47.36 becomes 27.36, and 127 days become 219. Lesson [11.21](../../11-system-design/intermediate/21-unit-cost.md) works out the full price of each further customer.

## Exercises

**1. By hand.** Another branch gets 60 messages a day, not 300. Everything else stays the same. What is left over each day for the fixed replies, and for the draft? When does the draft pay back its extra cost? (Answer: 16.56 and 19.96. The step costs 5,200 and brings 3.40 a day, so 1,529 days, or more than four years.)

**2. The missing question.** "We want a chatbot, because our competitor has one." Which question of section 1 was skipped? What do you ask next? (Answer: the third. Ask what customers or staff would do differently if it were there tomorrow.)

**3. Almost.** The test gives 58 of 100. The team says: "It was close, let us go on." What do you reply? (Answer: the rule was fixed before the test, and it says stop. They may improve the drafts and try again, but on *new* messages, because they have now read these.)

**4. Your own memo.** Write the page for a request at your own work. Let somebody else mark where a number is missing, or where a guess looks like a fact.

**5. Harder.** Find the hourly wage at which the draft and answering alone leave the same each day. Check it with `turn wage`. What does this say to a shop in a more expensive city? (Answer: with a wage of $W$, $6.25W - 24 = 15W - 192$, so $W = 168/8.75 = 19.20$. Above that, answering alone leaves more. At 30 pounds an hour it leads by $8.75 \times 30 - 168 = 94.50$ a day, and the extra 10,000 come back after 106 days.)

## Check yourself

<details>
<summary>A proposal says that the new system pays back in 60 days. What do you ask?</summary>

"Compared with what?" Against doing nothing, almost everything looks good. Compare it with the next cheaper option.
</details>

<details>
<summary>Why does a draft save less time than the share of good drafts suggests?</summary>

A good draft still has to be read, and a bad one costs more than no draft: the person reads it, drops it, and writes the reply anyway.
</details>

<details>
<summary>Where should the pass mark of a test come from?</summary>

From the decision. Work out which result would make the option worth its cost, and write it down before the test.
</details>

<details>
<summary>The model is right on 92% of all messages. May it answer alone?</summary>

Not on that number. An average hides the kinds. Each kind has its own price of a mistake and so its own limit, and the low end of the range must be above it.
</details>

## Summary

- A request arrives as a solution. Ask who does what today, how often, what would change, what a mistake costs, and what should move in a month.
- Read 100 real cases before you design. Some need no model, and some need data that you do not have.
- Put four options on the page, and compare each with the next cheaper one, not with nothing. Then ask whether you can combine them.
- Find the guesses that turn the decision. Test those with the cheapest test that can say no, and take the stop rule from the money.
- The memo starts with the decision and ends with a date. A good no offers something smaller and names what would change your answer.

The [final project](42-final-project.md) starts with a brief of this kind.

**Next: [7.28 An Evaluation Other Teams Can Trust](28-an-evaluation-others-trust.md).** The memo promises a number. Next we make sure that three teams who report that number mean the same thing by it.

## Further reading

- Google, [Rules of Machine Learning](https://developers.google.com/machine-learning/guides/rules-of-ml). Rules 1 to 3 are about the time before the first model.
- Google PAIR, [User Needs and Defining Success](https://pair.withgoogle.com/guidebook-v2/chapter/user-needs/). When to do a task for people, and when to help them do it themselves.
- Yan and others, [What We've Learned From A Year of Building with LLMs](https://applied-llms.org/). Read section 3 on strategy.
- AWS, [exam guide, domain 1](https://docs.aws.amazon.com/aws-certification/latest/ai-professional-01/ai-professional-01-domain1.html). Skill 1.1.2 asks for a small trial that checks feasibility and business value before the full build.
