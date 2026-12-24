# 11.17 One Model or Several?

A team sends every question to the largest model it can buy. Most questions are "Where is my parcel?" The small model answers those just as well, for a tenth of the price.

So somebody proposes to send the easy questions to the small model. Everyone agrees, until one person asks: "How do we know which ones are easy?" The whole subject hangs on that question.

By the end you will be able to:

- work out the cost and the quality of a small model with a large one behind it
- compare it with the right rivals, including a coin
- say how good the checker must be before the idea pays
- price an agent that takes many steps, and stop it with code

**You need:** lessons [7.5](../../07-llm-applications/beginner/05-build-the-test-first.md), [7.18](../../07-llm-applications/intermediate/18-serving-and-cost.md) and [11.4](../beginner/04-sums-on-paper.md). **Time:** about 2 hours.

The code is in [`code/routing_lab.py`](../code/routing_lab.py), in plain Python. Its experiments use made-up questions, and we report no results from them. The prices and success rates below are examples, unless we name a source.

## 1. Two ways to choose

**A router** looks at the question and picks one model. It pays for one answer. But it must judge the question before anyone has tried to answer it.

**A cascade** lets the small model answer first. A **checker** then looks at the question *and* the answer. If the answer looks wrong, the question goes to the large model. The checker knows more than a router, but every question that is sent on pays twice and waits twice.

![1,000 questions pass through a small model, a checker and a large model](../images/cascade.svg)

What can a checker be?

- **A rule.** Is the reply valid? Is the order number in the database? Does the code pass its tests? This is the best kind, because it does not guess (lesson 7.3).
- **A question to a model:** "Does this text contain the answer?" In [lesson 7.9](../../07-llm-applications/beginner/09-answers-you-can-check.md), such a yes or no score ranked an answerable question above an unanswerable one 77% of the time (range 0.69 to 0.86).
- **How sure the model sounds.** In the same lesson this scored 0.51, which is no better than a coin as far as that test could tell. Never assume that this signal works. Test it on your task.

## 2. Work it out by hand

Take 1,000 questions, with these example numbers:

- The small model costs \$1 for all 1,000 and is right on 800.
- The large model costs \$10 and is right on 950.
- The checker sends on 150 of the 200 wrong answers. It also sends on 160 of the 800 right ones, for nothing.

**Sent on:** $150 + 160 = 310$.

**Cost:** everyone pays for the small model, and 310 also pay for the large one:

$$
1 + 310 \times \frac{10}{1{,}000} = \$4.10
$$

A common mistake is to charge each question only for the model that gave the final answer. That gives $0.69 + 3.10 = \$3.79$ and hides the first call.

**Right:** the small model keeps $800 - 160 = 640$ right answers. The large model gets 95% of the 310, which is 294.5:

$$
640 + 294.5 = 934.5
$$

| | Cost | Right | Wrong |
|---|---|---|---|
| Small alone | \$1.00 | 800 | 200 |
| Cascade | \$4.10 | 934.5 | 65.5 |
| Large alone | \$10.00 | 950 | 50 |

It looks like a bargain: 59% cheaper, and 15.5 fewer right answers in 1,000.

### The rival nobody tests: a coin

Is the checker any good, or would anything in the middle look like this? Send questions to one of the two models by chance, and spend the same \$4.10. If a share $s$ goes to the large model:

$$
1 \times (1 - s) + 10 \times s = 4.10 \quad\Rightarrow\quad s = 0.344
$$

$$
\text{right} = 656 \times 0.80 + 344 \times 0.95 = 852
$$

(With unrounded numbers, 851.7.) The coin gets 852 and the cascade 934.5. The 83 extra right answers are what the checker earns. **Always compare at the same cost.** A router that does not beat the coin is only a complicated way to buy a mix of two models.

### Is it worth it?

Now put a price on a wrong answer. Large alone costs \$5.90 more than the cascade and has 15.5 fewer wrong answers:

$$
\frac{5.90}{15.5} = \$0.38
$$

If a wrong answer costs you more than 38 cents, pay for the large model and forget the cascade. If it costs less, the cascade wins. Between small alone and the cascade, the same sum gives $3.10 / 134.5 = \$0.023$.

So the decision does not start with models. It starts with the question from lesson 11.1: what happens after a wrong answer? A wrong film suggestion costs almost nothing. A wrong delivery date costs a phone call, and a phone call costs much more than 38 cents.

## 3. The assumption that flatters the cascade

We said that the large model is right on 95% of the 310. But 950 of 1,000 is its score on *all* questions. The 310 are not ordinary questions. Many of them are there because the small model failed, and what is hard for one model is often hard for another.

Suppose the large model is right on 80% of the 150 that the small one got wrong, and on 97% of the 160 that it got right:

$$
640 + 150 \times 0.80 + 160 \times 0.97 = 640 + 120 + 155.2 = 915.2
$$

Now the cascade has 34.8 more wrong answers than the large model, and not 15.5. The price where the large model wins falls from 38 cents to $5.90 / 34.8 = 17$ cents. One hidden assumption halved it.

You can measure this and need no theory. Run both models on every question of your test set, and count four boxes: both right, only small right, only large right, both wrong. The large model can only repair the third box.

- If "only large right" is small, there is little to gain from any router. Use the small model.
- If "both wrong" is big, neither model helps. Fix the prompt, the search or the task.

## 4. How good must the checker be?

Let a share $c$ of the wrong answers be caught, and a share $f$ of the right ones be sent on by mistake. With $p$ as the small model's share of right answers, the share sent on is

$$
e = (1-p)\,c + p\,f
$$

and the cost for each question is $C_{\text{small}} + e\,C_{\text{large}}$. Two lessons follow.

**False alarms are the expensive part.** Our small model is right 80% of the time, so there are four times as many right answers as wrong ones. With $f = 0.2$, more than half of the 310 went on for nothing. A better small model makes this worse: at $p = 0.95$ with the same checker, $0.0375 + 0.19 = 0.2275$ are sent on, and 84% of those were already right.

**A cascade can cost more than the large model alone.** That happens when $1 + 10e > 10$, so when $e$ is above 0.9. With this price gap there is a lot of room. If the small model costs half as much as the large one, there is much less: $5 + 10e > 10$ already at $e = 0.5$.

The checker gives a score, and you choose the limit above which a question is sent on. A lower limit catches more errors and raises more false alarms. Choose it with the price of a wrong answer, $W$:

$$
\text{total price for each question} = C_{\text{small}} + e\,C_{\text{large}} + W \times \text{share wrong}
$$

Compute this for many limits on development questions, and take the lowest. Let "send nothing" and "send everything" take part. If one of them wins, you do not need a cascade. As always, report the result on questions that you did not use to choose (lesson 7.5).

## 5. The time it costs

Say the small model takes 1 second and the large one 4. In the cascade, 690 questions take 1 second and 310 take 5:

$$
0.69 \times 1 + 0.31 \times 5 = 2.24 \text{ seconds on average}
$$

That is better than 4. But look at the slowest questions: 5 seconds, where the large model alone would have taken 4. And those 310 are mostly your hard questions, from people who already have a problem. If your promise is about the slowest 5%, as in [lesson 11.16](16-design-chat-service.md), the cascade makes it worse while the average improves.

There is a second cost. You cannot show the small model's words while they are being written, because the checker may throw them away. So the user waits for the whole first answer before seeing anything.

A router avoids both. So do not ask which is better in general:

| | Router | Cascade |
|---|---|---|
| Sees | the question | the question and an answer |
| Pays twice | never | for everything sent on |
| Slowest answers | as slow as the large model | slower than the large model |
| Text can appear at once | yes | only after the check |
| Good for | kinds of task you can name: a greeting, a summary, a contract | answers that a rule can check |
| Hard to notice | a hard question that looks easy | a wrong answer that looks right |

Often the best router is not a model. The page the user came from, the button they pressed, or the length of the document already tells you the task. Start there. It costs nothing and you can explain it.

## 6. Agents pay for every step again

An agent works in steps. It reads the task, calls a tool, reads the result, and calls the next (lesson 8.2, The agent loop). In each step the model reads *everything so far*. So the price is not one question times the number of steps.

Say the first step reads 2,000 tokens, and every step adds 1,000. For 8 steps:

$$
2{,}000 + 3{,}000 + \dots + 9{,}000 = 8 \times 2{,}000 + 1{,}000 \times \frac{8 \times 7}{2} = 44{,}000
$$

That is not $8 \times 2{,}000 = 16{,}000$. In general, $n$ steps read $n f + m\,n(n-1)/2$ tokens, with $f$ at first and $m$ more each step. The second part grows with the square of the steps. For 16 steps it is 152,000: twice the steps, 3.5 times the tokens.

Lesson 7.18 lists Claude Sonnet 5.6 at \$2.00 per million tokens read and \$10.00 written. If each step writes 150 tokens, the task costs $44{,}000 \times 2 + 1{,}200 \times 10 = 100{,}000$ millionths: **\$0.10**.

Prefix caching helps agents a lot, because each step starts with the text of the last one. Only $2{,}000 + 7 \times 1{,}000 = 9{,}000$ tokens are new. The other 35,000 were read before. With \$2.50 to write to the cache and \$0.10 to read from it:

$$
\frac{9{,}000 \times 2.50 + 35{,}000 \times 0.10 + 1{,}200 \times 10}{1{,}000{,}000} = \$0.038
$$

**Now be careful with routing inside a task.** The cache belongs to one model. Suppose you send step 6 to another model at half the price, \$1.00 and \$5.00 (an example). It must read all 7,000 tokens fresh: \$0.00775 with the 150 written. If you had stayed, 6,000 tokens would come from the cache: $0.0006 + 0.0025 + 0.0015 = \$0.0046$. The model at half the price costs more. Choose the model for the whole task, or give the helper a short question of its own and not the whole history.

### The price of a finished task

A step price is not the price that matters. Say a run costs \$0.10 and works 80% of the time, and a person finishes the rest for \$5:

$$
0.10 + 0.20 \times 5 = \$1.10
$$

At 60% it is $0.10 + 0.40 \times 5 = \$2.10$. The tokens are 10 cents and the failures are a dollar or two. So a run that costs four times as much and works 90% of the time is cheaper: $0.40 + 0.10 \times 5 = \$0.90$. For agents, **the larger model is often the cheap one.** Do this sum before you route anything.

The sum assumes that we notice every failure. A task that failed silently costs more than \$5. How to test agents is the subject of lessons 8.6 (Build a test for an agent) and 8.7 (Once is not enough: pass@k and pass^k).

### Limits belong in code

Some tasks can never be finished. The file does not exist, or a tool returns the same error each time. The agent keeps trying, and every step is dearer than the last.

"Do not take more than 15 steps" in the prompt is a wish. The model may ignore it or lose count. The program that calls the model can count:

```python
for k in range(1, max_steps + 1):
    if spent + step_ceiling > max_dollars:
        return "stopped: money", k - 1, spent
    done, dollars = step(k)
    spent += dollars
    if done:
        return "done", k, spent
return "stopped: steps", max_steps, spent
```

Look at the check on money. It comes *before* the step and adds the most that a step could cost. If you check afterwards, the last step can go over the budget. You know `step_ceiling`, because you know the length of the text so far and you set the limit on written tokens.

A stopped task must go somewhere: to a person, with the history. Also set a limit for the whole service for each day. A thousand tasks that each stay inside their budget can still empty the account.

## 7. The experiments

The lab makes up questions with a hidden difficulty. Both models fail more often on the difficult ones, as in section 3. We set the quality of the checker ourselves, from a random score (0) to a nearly perfect one (6).

**Experiment 1: when does routing pay?**

- **Compared:** small alone, large alone, a cascade and a router. For each, the lab also gives the score of the coin at the same cost.
- **Honest test:** the limit is chosen on 2,000 questions and tested on 5,000 others. Ten repeats with new questions give the lowest and highest result.
- **Scores:** dollars for 1,000 questions, share right, average and slowest times, and the total price with \$0.20 for each wrong answer. The check itself costs a little too, which our hand sum left out.

**Experiment 2: where should an agent stop?** Made-up tasks need 8 good steps, some steps fail, and 1 in 20 tasks can never be finished. The lab tries limits from 8 to 100 steps, and a person finishes the rest for \$5.

> Run it yourself: `python code/routing_lab.py`

How to read experiment 1:

- **Start with checker 0.** Here the cascade cannot beat the coin except by luck. If your real checker looks like this row, stop.
- **Compare "right" with "coin, same \$" in each row.** The gap is what the checker earns. If the ranges overlap, you have shown nothing.
- **Then read the last column.** The lowest total price wins. If that is "large alone", errors are too expensive for this checker. Change `WRONG` to your own price and run it again.
- **Cascade against router.** Both have the same number for quality, but the cascade's checker has seen the answer. If the router is close, prefer it, because its slowest answers are faster.
- **If the cascade beats the large model on "right",** that is possible: the checker keeps small answers that are right where the large model would fail. Only a very good checker can do it. If you see it on real data, look for a mistake first.

In experiment 2, a limit that is too low sends tasks to people that were nearly done. A limit that is too high pays for tasks that never end. If the price hardly changes between two limits, take the lower one, because it protects you on the day when many tasks get stuck.

### On your own data

1. Run both models on 300 or more real questions, and fill in the four boxes from section 3.
2. Compute the best case: a perfect checker sends on only the wrong answers. In our example that is 200 questions, $1 + 2 = \$3$. If the best case saves too little to pay for the work, stop here.
3. Build the simplest checker, choose the limit on half of the questions, and test on the other half.
4. Compare with the large model with the paired "not worse" test from [lesson 7.36](../../07-llm-applications/advanced/36-did-it-get-better.md). Decide first how much worse you accept.

Published savings can guide you, but not replace this. The [FrugalGPT](https://arxiv.org/abs/2305.05176) paper reports matching the best single model with "up to 98% cost reduction", and [RouteLLM](https://arxiv.org/abs/2406.18665) reports costs cut "by over 2 times in certain cases". "Up to" and "in certain cases" carry a lot of weight. They depend on the price gap, the tasks and the checker, and yours are different.

## 8. One door for every model call

Twelve services in a company call models. Each has its own key from the provider in its settings. Then one service gets stuck in a loop and uses up the limit that all of them share. Finance asks which team spent the money, and nobody can say.

An **LLM gateway** is one internal service between your programs and all model providers. Programs call it by a task name, such as `support-answer`, and not by a model name. It does five jobs:

| Job | How |
|---|---|
| Keys | only the gateway holds the providers' keys. Each team gets a key of its own, which can be switched off |
| Budgets | adds the most a call can cost *before* it is sent, as in section 6 |
| Choice of model | the task name points to a model. A change is made in one place, and tested first |
| Fallback | another model when a provider fails |
| Records | team, task, model, tokens, dollars and time for each call. Decide with care whether to keep the texts (lesson [8.33](../../08-ai-agents-security/advanced/33-privacy.md)) |

![Three programs call one gateway by task name. The gateway sends each call to a provider or to our own GPUs, and writes a record](../images/one-door.svg)

No program on the left knows a provider's key or the name of a model.

**What a budget saves.** A loop makes 3 calls a second at \$0.02 each. That is \$216 an hour, and \$12,960 over a weekend of 60 hours. With a limit of \$100 a day, the first day ends after 28 minutes. Give each team a warning at half of it.

**What a fallback buys.** Say a provider fails 0.5% of the time: $0.005 \times 730 = 3.65$ hours a month. With a second one just as good, and independent, both fail together $0.005^2 = 0.0025\%$ of the time. But now every call passes the gateway. If that is down 0.1% of the time, the total is about $0.1025\%$, or 45 minutes a month. **The gateway is now the weakest part.** Run several copies, and keep it simple.

A fallback has traps of its own:

- **It is another model.** The prompt was tested on the first one. Run your test set on the second, before the bad day.
- **It must accept the load.** Your whole traffic arrives there at once. Check your limit with that provider.
- **"Too many requests" has two meanings.** On [Anthropic's API](https://platform.claude.com/docs/en/api/rate-limits), status 429 can mean "wait some seconds", or "your monthly cap is reached". The second has no `retry-after` header, and trying again fails until the cap is raised or the month ends. The gateway must tell them apart.
- **A bad request stays bad.** If the prompt is too long, do not send it to everyone in turn.

**Build or take?** [LiteLLM](https://docs.litellm.ai/docs/simple_proxy) is an open-source gateway with team keys, budgets and fallbacks. Whatever you choose holds *all* your keys, so treat it like a password store. In March 2026, two versions of the LiteLLM Python package were published with code that [collected passwords and cloud keys](https://docs.litellm.ai/blog/security-update-march-2026). Pin versions and hashes (lesson [8.34](../../08-ai-agents-security/advanced/34-supply-chain.md)).

With one team and one provider, a shared function and the provider's own spending limit are enough. (Pages read on 23 December 2026.)

## 9. Where it breaks

**The errors you never see.** In our example, 690 answers were kept and 50 of them are wrong. No alarm rings, because the checker liked them. So send a small random share of the *kept* answers to a person. If 14 of 200 are wrong, that is 7%, with a range of 4.2% to 11.4% (`wilson`, lesson 7.5). That range tells you whether the checker still works.

**The limit gets old.** You update the small model, and its scores move. The same limit now sends on 10% or 70%. Watch the share that is sent on, every day. It is the first number to move when anything changes. Choose the limit again after each change of model or prompt.

**The large model is busy.** The small model has a bad day, the checker sends on twice as many, and the large model gets double its load. If you serve it yourself, plan for that day. Decide what happens when it is full: show the small answer with a warning, or make the user wait?

**Two voices.** One answer is short and friendly, the next long and formal. In a conversation, stay with the large model once you have moved to it. This also keeps its prefix cache.

**The price gap closes.** You built a router to save \$5.90 for every 1,000 questions. Then the price of the large model halves. The router still has to be tested, watched and repaired. At 100,000 questions a month, \$5.90 for each 1,000 is \$590 a month. That does not pay for much of an engineer's time.

## Exercises

**1. A perfect checker.** It sends on exactly the 200 wrong answers, and the large model gets 95% of them right. What are cost and quality? (Answer: $1 + 2 = \$3$, and $800 + 190 = 990$ right. That is better than the large model alone, so it is an upper limit. With 80% on the hard ones it is 960.)

**2. A random checker.** It sends on 31% of all questions, whether right or wrong. How many are right, and how does this compare with the coin? (Answer: 248 of the right ones and 62 of the wrong ones go on. $552 + 310 \times 0.95 = 846.5$, for \$4.10. That is below the coin's 852, because the coin does not pay for the small model when it uses the large one. A cascade with a useless checker is worse than no checker.)

**3. A longer agent.** A task takes 12 steps, starts at 3,000 tokens and adds 500 for each step. How many tokens does it read? (Answer: $12 \times 3{,}000 + 500 \times 66 = 69{,}000$.)

**4. Retry or person?** A run costs \$0.10 and works 80% of the time. A test shows every failure. You try once more before you call a person for \$5. What does a task cost, if the two tries are independent? And if every task that fails once always fails again? (Answer: $0.10 + 0.20 \times 0.10 + 0.04 \times 5 = \$0.32$. In the other case, $0.10 + 0.02 + 0.20 \times 5 = \$1.12$, which is worse than not trying again. Measure which of the two you have.)

## Check yourself

<details>
<summary>A vendor says its router saves 60% and "keeps 98% of the quality". What do you ask?</summary>

Compared with what, on which questions, and at what price gap? What does a random mix score at the same cost? And what happens to the hard questions, which the average hides?
</details>

<details>
<summary>Why may the large model score lower on the questions it receives than on the whole test?</summary>

It receives the questions where the small model looked wrong. Those are harder than average for both models.
</details>

<details>
<summary>Why does an agent with twice the steps cost more than twice as much?</summary>

Each step reads everything before it. The total grows with the square of the number of steps.
</details>

## Summary

- A router judges the question. A cascade judges an answer, pays twice for what it sends on, and makes the slowest answers slower.
- Compare with small alone, large alone and a coin at the same cost.
- The price of a wrong answer decides. In our example the large model wins above 38 cents, or above 17 cents if hard questions are hard for both.
- For agents, count the price of a finished task, with the person who repairs the failures. Tokens are often the small part.
- Limits on steps and money live in code, and are checked before the step.
- When several teams call models, one gateway holds the keys, the budgets and the fallback. It must be more reliable than what stands behind it.

**Next: [11.18 Who Could Misuse This Design?](18-misuse.md)** A cheap system that shows one school the chats of another is not a bargain. We take the chat service again and ask who could misuse it.

## Further reading

- Chen, Zaharia and Zou, [*FrugalGPT*](https://arxiv.org/abs/2305.05176) (2023). Cascades of paid models, and other ways to spend less.
- Ong et al., [*RouteLLM*](https://arxiv.org/abs/2406.18665) (2024). Routers that learn from human preferences.
