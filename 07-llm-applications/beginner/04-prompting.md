# 7.4 Prompting as a Skill

A prompt sorts customer messages into teams. One message goes to the wrong team, so you add a sentence that fixes it. The next week you add another. After two months nobody knows which sentences still matter.

Every change was judged on one message. **A prompt is a program that you test, not a spell.** It needs parts with a purpose, one change at a time, and a fixed test that can say no.

By the end you will be able to:

- say what text the model really receives, and in what order
- write rules that a stranger could follow
- choose worked examples without tilting the answers or leaking the test
- decide when reasoning, a second prompt or a vote is worth its cost
- compare prompts without picking a lucky one

**You need:** lessons [7.1](01-prompt-rag-or-fine-tune.md) and [7.3](03-reliable-output.md). We also use the paired test of [lesson 7.5](05-build-the-test-first.md), explained here in short. **Time:** about 2 hours, plus the lab.

The code is in [`code/prompting_lab.py`](../code/prompting_lab.py). It has not been run with a real model, so there are no scores here, only hand sums, settings and labelled examples.

## 1. The task, and a fix that breaks three things

Oddwell Tool Hire, our invented shop, gives each message one label: `booking`, `return`, `fault`, `bill` or `other`. The first prompt is one sentence:

> You sort messages sent to a tool hire shop. Give each message one label: booking, return, fault, bill, other.

Suppose it sends "You took 40 pounds twice." to `other`. The quick fix is a new rule: *if the message mentions money, the label is bill.* If the model follows it perfectly, four of our test messages come out like this:

| Message | Right label | With the new rule | |
|---|---|---|---|
| You took 40 pounds twice. | bill | bill | fixed |
| How much is the floor sander per day? | booking | bill | broken |
| The sander stopped after ten minutes. Do I still have to pay? | fault | bill | broken |
| Finished early. If I bring the drill today, do I get money back? | return | bill | broken |

One fixed, three broken. If you check only the message that annoyed you, you see a success. The rule names a *word* that often goes with bills. It does not say what makes something a bill.

## 2. What the model really reads

You send a list of messages with **roles**: `system` for the standing instructions, `user` for the input, and `assistant` for the model's own replies. The model does not see a list. A **chat template** joins it into one long text, with special tokens around each message. For the small Qwen model of this course, it has this shape:

```text
<|im_start|>system
You sort messages sent to a tool hire shop. ...<|im_end|>
<|im_start|>user
You took 40 pounds twice.<|im_end|>
<|im_start|>assistant
```

The model continues from there. So:

- **It has no memory of earlier calls.** Your code sends the whole conversation each time.
- **Roles are a habit, not a wall.** Models can be [trained to give the system message more weight](https://arxiv.org/abs/2404.13208). That makes obedience more likely, not certain. Course 8 covers messages that try to give orders.
- **No system message may not mean an empty one.** The [template of this Qwen model](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct/blob/main/tokenizer_config.json) adds a default if you send none.

### The order of the parts

A useful prompt has up to five parts: the **task**, the **rules** for deciding, the **output form**, a few **examples**, and the **input**. Two forces decide the order.

**Cost.** Many services charge less when a request *starts* with the same text as an earlier one. So put everything that never changes first and the input last. Today's date near the top spoils the saving.

**Attention.** [Liu and others (2023)](https://arxiv.org/abs/2307.03172) found that models often used a fact best when it stood near the beginning or end of a long input, and worse in the middle. For long documents, [Anthropic's guide](https://platform.claude.com/docs/en/build-with-claude/prompt-engineering/claude-prompting-best-practices) advises putting them near the top and the question at the end.

**Mark where the input begins and ends.** We wrap each one in `<message>` tags. They keep your text and the customer's apart, but they are no protection against an attack.

(The provider pages in this lesson were read on 23 December 2026.)

## 3. Write rules a stranger could follow

Give the prompt and ten messages to a new colleague who is clever and knows nothing about your shop. Every question they ask is a hole in the prompt. "Use bill for payment issues" fails at once: is a price question a payment issue? Here is our version:

```text
Label by what the customer wants us to do now, not by every subject they mention.
Go down this list and stop at the first line that fits:
1. fault: one of our tools, now with the customer, is broken or unsafe.
   This wins even if they also mention money.
2. bill: money already charged, a refund, an invoice or a receipt.
3. return: bringing a tool back, having it collected, or keeping it longer.
4. booking: hiring a tool, including questions about its price before the hire.
5. other: everything else.
```

What does the work here:

- **A principle before the cases.** "What the customer wants us to do now" helps with messages that no rule foresaw.
- **An order.** "The sander stopped. Do I still have to pay?" fits `fault` and `bill`.
- **Borders, not just centres.** The useful words are "money *already charged*" against "its price *before the hire*".
- **A place for the rest.** Without `other`, some messages must go into a wrong box.

Now try it by hand on the message about bringing the drill back early. Not a fault. Line 2 says "a refund", so the list gives `bill`. But our test says `return`, and so does the principle: they want us to take the drill back.

**Our rules disagree with each other**, and no model can fix that. A sharper line 2 would say "a refund *for a hire that is over*". We left the flaw in the script for you to repair in exercise 2.

Let two people label 20 messages using only the written rules. Where they disagree, the text is unclear.

## 4. Worked examples

In **few-shot prompting**, each example is a user message with the right assistant reply after it. The real input comes last.

What do examples teach? [Min and others (2022)](https://arxiv.org/abs/2202.12837) replaced the labels in the examples with random ones, and on many tasks the scores hardly fell. The examples mostly showed *which labels exist, what inputs look like and what form the answer takes*. That is no reason to use wrong labels. But if you have a rule, write it down as well.

### Which ones to choose

- **Choose cases near the borders.** "The pump hums but no water comes out. I paid for three days!" shows that a fault beats money.
- **Make them look like real input**, spelling mistakes included.
- **Vary what does not matter.** If every `fault` example is about a pump, "pump" may become a sign of a fault.
- **Check every label twice.** A wrong example is a rule you did not mean to write.

### Balance

Suppose 70% of real messages are bookings. If you pick 10 examples from your logs, expect $10 \times 0.7 = 7$ bookings. The other four labels then share 3 places, so at least one is never shown.

[Zhao and others (2021)](https://arxiv.org/abs/2102.09690) found that GPT-3 leaned towards labels that were frequent in the prompt, and towards those near its end. So start with an equal number for each label. Our pool has two for each of the five.

If one label really is far more common, that lean can raise the overall score and hurt the rare labels, so look at the score *for each label*.

### Order

[Lu and others (2021)](https://arxiv.org/abs/2104.08786) found that the order of the examples alone could move a model from near its best score to near guessing, and that a good order for one model was not good for another. Test yours:

> Run it yourself: `python code/prompting_lab.py order`

It runs one prompt with five shuffles. Read the *spread* of the scores. If they differ by 3 messages, a gain of 2 from some other change means little. Do not keep the best shuffle, because that is picking the luckiest of five. Mix the labels, fix one order and move on.

### Leakage

**An example must never come from the test.** If "You took 40 pounds twice" is in both, that point is free. It usually starts when a test message fails and you paste it into the prompt with the right answer. We keep three lists:

| List | Messages | Use |
|---|---|---|
| Pool | 10 | The only source of examples |
| Development | 40 | Read the failures, compare variants |
| Final | 40 | Used once, at the end |

`python code/prompting_lab.py leaks` prints the closest pair of messages between the lists, by shared words. It cannot see the same meaning in other words, so ask someone else to read the lists. When a development message shows a gap, write a *new* example of the same kind and put that in the pool.

## 5. Let it reason first

A model writes from left to right. If you ask for steps first, each step becomes text that the next token can use. This is called **chain of thought**.

On some tasks the gain is large. [Wei and others (2022)](https://arxiv.org/abs/2201.11903) showed it with worked examples that include the steps, and [Kojima and others (2022)](https://arxiv.org/abs/2205.11916) with only the words "Let's think step by step". On others it is small. [Sprague and others (2024)](https://arxiv.org/abs/2409.12183) covered over 100 papers and found strong gains mainly in maths and logic. For exact sums, use code (lesson 7.1).

So ask: **would a careful person need scratch paper?**

### The cost, by hand

Take the prices of lesson 7.1: \$0.17 per million tokens read and \$0.25 per million written. Say the prompt is 600 tokens. The bare label takes 3 tokens, and with reasoning 150 (example counts).

For a million messages, reading costs $600 \times 0.17 = 102$ dollars. Writing adds $3 \times 0.25 = 0.75$ or $150 \times 0.25 = 37.50$. That is \$102.75 against \$139.50, or 36% more. The wait may matter more: at an example speed of 50 tokens a second, 150 tokens take 3 seconds and 3 tokens take 0.06.

### Ask for the right kind of reasoning

A pointed question is easier to check than "think step by step":

> First write one or two short sentences: what does the customer want us to do now? Then give the label.

End with a fixed line such as `Answer: bill`, so that code can find the label. If there is none, `read_label` counts the reply as wrong. Dropping unreadable replies would flatter exactly the prompts that cause them.

### Models that already reason

Some models are trained to write long reasoning before they answer. For these, OpenAI's [guide](https://developers.openai.com/api/docs/guides/reasoning-best-practices) says that asking for step-by-step thinking is unnecessary and can sometimes hurt, and advises trying without examples first. Anthropic's guide says that a general request to think often works better than a hand-written plan.

So state the goal, the rules and the limits, and leave the method to the model. If you can set the amount of reasoning, test the levels like prompts.

**Do not treat the written reasons as proof.** [Turpin and others (2023)](https://arxiv.org/abs/2305.04388) pushed models towards an answer with a hidden hint. The models often gave it with a sensible explanation that never mentioned the hint.

## 6. Split one hard prompt into two

Splitting gives each call one job, and gives you a place to look in between. Our lab first asks for one sentence that says what the customer wants. A second call gives the label.

### Splitting is not free

Say each step is right 95% of the time, and a bad first step always ruins the result. Then the chain is right

$$
0.95 \times 0.95 = 0.9025
$$

of the time. (Example values.) That beats a single prompt that scores 85%, and loses to one that scores 92%. You also pay and wait for two calls.

Two choices make a split safer:

- **Pass the original along**, so step 2 can recover from a poor summary.
- **Let code do one of the steps.** This is often the best split. Ask the model yes-or-no questions: is one of our tools broken? Has money been charged? Then a few lines of Python apply the order. The model reads and the code decides.

## 7. Ask several times and vote

With a temperature above zero, the same prompt can give different answers. **Self-consistency** ([Wang and others, 2022](https://arxiv.org/abs/2203.11171)) asks several times, lets each reply reason in its own way, and keeps the most common final answer.

### The majority vote by hand (optional)

> Optional, go deeper. You can skip this now and come back in Intermediate.

Say each answer is right with chance 0.7, a made-up value, and the answers are independent. We count the vote as right when more than half of the answers are. With 3 answers, that means 3 right or exactly 2:

$$
\underbrace{0.7^3}_{0.343} + \underbrace{3 \times 0.7^2 \times 0.3}_{0.441} = 0.784
$$

The wrong answer can come first, second or third, so we count that case 3 times. With 5 answers:

$$
\underbrace{0.7^5}_{0.168} + \underbrace{5 \times 0.7^4 \times 0.3}_{0.360} + \underbrace{10 \times 0.7^3 \times 0.3^2}_{0.309} = 0.837
$$

From 70% to 84%, for five times the price.

### Why the sum is too good (optional)

> Optional, go deeper. Take one result with you: voting removes random slips, not a misunderstanding that all answers share.

**It assumes that every message is equally hard.** Suppose half are easy, and always right. On the other half each answer is right 40% of the time. The average is still 70%. Now vote with 3 on a hard one:

$$
0.4^3 + 3 \times 0.4^2 \times 0.6 = 0.064 + 0.288 = 0.352
$$

Voting made the hard messages *worse*, because the majority is usually wrong there. Overall we get $(1 + 0.352)/2 = 0.676$. Three times the price, and the score went **down** from 0.70.

**It assumes that errors have nothing to do with each other.** All the answers come from one model that reads one prompt. If the prompt says "money means bill", they all make the same mistake. In the extreme case you have one answer written five times, and the vote stays at 0.7. These are **correlated errors**.

A second model helps less than you might hope. [Kim and others (2025)](https://arxiv.org/abs/2506.07962) studied over 350 models. On one leaderboard, when two models were both wrong, they agreed 60% of the time.

So voting removes *random* slips, not a misunderstanding. Before you pay for it, ask ten failed development messages five times each. If the right answer often appears, voting may help. If the same wrong answer keeps coming back, fix the rules.

A split of 3 against 2 is still a useful warning: send that message to a person.

## 8. Change prompts like code

The lab builds each prompt from named parts:

```python
VARIANTS = {
    "plain": {},
    "rules": dict(rules=True),
    "rules+examples": dict(rules=True, examples=True),
    ...
}
```

`build` joins the chosen parts, fixed ones first and the message last. Change one part at a time. If you change the rules and the examples on the same day, a better score cannot tell you which one helped.

**Any model can plug in.** It is a function from a list of chats to a list of replies. The lab has the Qwen model from lesson 7.3 and a toy made of keyword rules.

> Run it yourself: `python code/prompting_lab.py dev --toy`

The toy only tests the harness. Its scores say nothing about language models.

**Keep a record.** Prompts belong in git, next to the code, so that each change has a history and a reason. With every score, save:

- a **fingerprint** of the prompt, a short code that changes when any letter changes
- the model version, settings, test set and every reply

The same prompt on a newer model is a new system, so fix the model version in production and run the test again before you move.

## 9. Compare variants without fooling yourself

Run both prompts on the same messages and ignore those where they agree. Count the rest: **fixed** (wrong before, right now) and **broken** (right before, wrong now). If the two prompts were equally good, each would be a coin flip. `mcnemar` from lesson 7.5 gives the chance $p$ of a split at least this uneven.

**By hand.** The new prompt fixes 8 and breaks 1. There are $2^9 = 512$ ways for nine coins to fall. One way has nothing broken, and nine have exactly one. We double it, because the split could be uneven in the other direction too:

$$
p = \frac{2 \times (1 + 9)}{512} = 0.039
$$

Below 0.05, so it looks like a win. The money rule from section 1, with 1 fixed and 3 broken, gives $2 \times (1 + 4)/16 = 0.625$. Four messages prove nothing.

### The best of many

Suppose you try 10 new prompts that are no better than the old one, and each has a 2.5% chance of looking like a clear win by luck. If those chances were independent, at least one false win would appear with chance

$$
1 - 0.975^{10} = 0.22
$$

That is more than one time in five. Lesson 7.5 shows the same effect with useless versions of a search engine. Two defences:

1. **Raise the bar.** Divide 0.05 by the number of variants you compare. Our lab tries six against `plain`, so it asks for $p < 0.05/6 = 0.0083$. The 8 to 1 split fails that. A split of 8 to 0 has $p = 2/256 = 0.0078$ and passes.
2. **Use the final set once.** Choose one variant on the development messages. Then run it against `plain` on messages that no choice was based on. Only one comparison is made there, so 0.05 is enough.

Count the variants you deleted, too.

### The experiment

The seven variants are `plain` (one sentence), `rules`, `examples`, `rules+examples`, `rules+reason`, `rules+split` and `rules+reason+vote`.

> Run it yourself: `python code/prompting_lab.py dev`

For each variant, on the 40 development messages, you see the score with its Wilson range, the score for each label, and every fixed and broken message. How to read it:

- **No variant passes the bar.** You cannot tell them apart with 40 messages. Keep the shortest prompt, or collect more messages.
- **Same total, different labels.** Decide which mistake costs more.
- **The vote does no better than one answer.** The errors may be shared, as in section 7.

Then pick one, put its name in place of `rules`, and only then:

> Run it yourself: `python code/prompting_lab.py final rules`

The script refuses to run a second time.

**What 40 messages cannot show.** Even if a prompt breaks nothing, 5 fixed gives $p = 2/32 = 0.063$. It takes 6 to reach $2/64 = 0.031$. So this test cannot confirm a gain smaller than 6 in 40, or 15 points.

## 10. Where it breaks

**The prompt is tuned on the test.** You read a failure, change a rule, run again, and repeat 30 times. The prompt slowly becomes a list of patches for 40 messages. The sign: the development score rises while users see as many failures as before. Collect new messages for the final set.

**The rules fight.** Two of them disagree, as in section 3. Writing "VERY IMPORTANT" will not settle it. State an order, or delete one.

**The prompt moves to another model.** [Sclar and others (2023)](https://arxiv.org/abs/2310.11324) changed only the formatting and found large swings in some open models. Test again after every move.

### When to stop

Before fine-tuning, give prompting one serious day: clear rules, 5 to 10 border cases, one try at splitting. Then read what is left:

- **The failures lack a fact.** Go to search, from [lesson 7.6](06-keyword-search-bm25.md).
- **People also disagree on the failures.** Define the task better. Training on unclear labels teaches the confusion.
- **The rules are clear and the model still slips.** Try a stronger model, then consider fine-tuning. Your test is ready for it.
- **It works, but the long prompt costs too much at your volume.** That is a good reason to tune a small model. [Project 7.39](../advanced/39-project-small-model.md) runs that contest fairly.

## Exercises

**1. Vote on a mixed set (optional, section 7).** Of your messages, 80% are easy (always right) and 20% are hard (each answer right 30% of the time). What are the scores of one answer and of a vote of 3? (Answer: one answer gives $0.8 + 0.2 \times 0.3 = 0.86$. On a hard message the vote gives $0.027 + 3 \times 0.09 \times 0.7 = 0.216$, so the total is $0.8 + 0.2 \times 0.216 = 0.843$. The vote is worse.)

**2. Repair the rules.** Label the 40 development messages by hand with the five rules, and find where the rules and our labels disagree. Change the rules *or* the label, and say why. (Answer: the early return from section 3 is one. If only a refund for a hire that is over goes to `bill`, both kinds have a clear home.)

**3. Harder.** Write the split where code decides: the model answers yes-or-no questions in JSON, and a Python function applies the order. Add it as a variant. What is the new bar? (Answer: you need four questions, one each for fault, bill, return and booking. If all are no, the label is `other`. With seven variants the bar is $0.05/7 = 0.0071$.)

## Check yourself

<details>
<summary>You add a rule, and the message that failed now passes. What do you know?</summary>

Only that one message changed. Run the whole development set, and read what the rule broke.
</details>

## Summary

- The model reads one long text. Put fixed parts first and the input last, inside clear marks.
- Good rules give a principle, an order and the borders between cases. Two people should agree when they use them.
- Examples show form and hard cases. Balance the labels, fix the order, and never take them from the test.
- Reasoning, splitting and voting cost more. Voting removes random slips, not shared mistakes.
- Change one part at a time, count fixed and broken, and raise the bar when you try many.

**Next: [7.5 Build the Test First](05-build-the-test-first.md).** We kept saying "measure it". Now we do: how many examples you need, how far you can trust a score, and what the paired test really says.

## Further reading

- Zhao et al., [*Calibrate Before Use*](https://arxiv.org/abs/2102.09690) (2021). How the balance and order of examples tilt the answers.
