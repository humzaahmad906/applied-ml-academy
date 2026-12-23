# 7.1 Prompt, RAG or Fine-Tune?

You connect a language model to your product, and it gives bad answers. One person says "we should train it on our data". Another says "we need RAG". A third starts rewriting the prompt. Each could be right, and each could waste a month. This lesson shows how to find out by hand, before you build anything.

By the end you will be able to:

- say what is wrong with a bad answer: missing facts, wrong behaviour, or a job that was never right for a language model
- test each case cheaply
- work out what each choice costs over time
- say "none of these" when that is the honest answer

**You need:** basic Python. This is the first lesson, so we explain everything else as we go. **Time:** about 2 hours with the lab.

The results come from running [`code/three_ways_lab.py`](code/three_ways_lab.py). It downloads a small open model, [Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct) (3 GB), and runs it on your own computer. It needs about 6 GB of free memory and no graphics card.

```bash
cd code
pip install torch transformers numpy
python three_ways_lab.py
```

## 1. What you are working with

A **large language model**, or LLM, is a program that reads some text and predicts what comes next, one small piece at a time. The pieces are called **tokens**. A token is a short word or a part of a word.

What it learned is stored in its **weights**: a long list of numbers, about 1.5 billion of them in our small model. They were set during **training**, when the model read a very large amount of text. Then training stopped, and the weights stopped changing.

The text you send is called the **prompt**. When a model answers you, what it says can come from only two places: its weights and your prompt. That leaves three things to change.

| Choice | What you change |
|---|---|
| **A better prompt** | The instructions and examples you send |
| **RAG** | The facts you send. Code searches your documents and pastes what it finds into the prompt |
| **Fine-tuning** | The weights. You continue the training with your own examples |

RAG stands for *retrieval-augmented generation*. It means: look it up first, then ask.

## 2. A better prompt that made things worse

Our example is Oddwell Tool Hire, a shop that lends tools. We invented the shop and its 24 tools, and a random number generator picked every price. So no model can have read them anywhere.

Staff want to type a question at the counter and see the answer on the till. The screen has room for 20 characters. Here is one page of the shop's handbook:

> Cement mixer, model Drumlin 120. One day costs 31 pounds. We take a deposit of 100 pounds and give it back when the tool returns clean. If it comes back late, we charge 18 pounds for each hour. Staff will find it on shelf H783. To keep it longer, the customer must ring extension 7585 before noon.

First we ask with no help: *how much does the Drumlin 120 cement mixer cost for one day?*

> I'm sorry, but I'm not able to assist with that.

Useless, and too long for the screen. So we improve the prompt. We tell the model that it answers staff at the counter, and to write only the value, in at most 20 characters. It answers:

> \$1,200

It is short, it fits, and it is completely wrong. The price is 31 pounds.

There were two problems, and we fixed one:

1. **The form was wrong.** The prompt fixed that.
2. **The fact was missing.** The prompt could not fix that, because the price is not in the weights and we did not send it. Worse, by asking for "only the value" we took away the model's room to say it did not know.

The rest of this lesson keeps these two apart.

## 3. Name the gap first

**Missing knowledge.** The model does not have the fact, or has an old one. Signs: names and numbers are wrong, or it says it cannot help. Your prices, your customers and last week's news all live here.

**Wrong behaviour.** The model has what it needs and does the wrong thing with it. Signs: too long, wrong format, wrong tone, ignores a rule.

**The wrong tool.** The task needs an exact result: a sum, a count, a date rule, a lookup by number. A program that predicts likely text can be right many times and wrong the next, and nothing in the answer tells you which.

Do not guess from the overall score. Read 20 bad answers and put each one under a heading. Then test your guess. Each gap has a test you can do by hand:

![Three kinds of bad reply, the cheap test for each, and what to build](images/01-decision.svg)

- **Knowledge: be the search engine yourself.** Find the right page, paste it above the question, and ask again. If the answer is now right, a system that finds the page for you will help. If it is still wrong with the page in front of it, better search cannot save you.
- **Behaviour: write the rule, then show it.** Say what you want in plain words, and add a few good examples if words are not enough. Showing examples in the prompt is called **few-shot prompting**. If that fixes it, you are finished. Fine-tuning is for what is left after an honest try, or for when the long prompt itself costs too much.
- **Exact work: ask if ordinary code could do it.** If a few lines of Python or one database query give the exact answer, use them.

Go in order of effort. You can change a prompt in a minute. For RAG you must collect, cut up and search your documents. For fine-tuning you must write many good examples, train, test, and do it all again for each newer model.

## 4. Build the test

**The prompts.** A chat model takes a list of messages. The **system** message holds the standing instructions, and the **user** message holds the question. The facts are nothing more than text placed above the question:

```python
def chat(system, question, facts=""):
    return [{"role": "system", "content": system},
            {"role": "user", "content": f"{facts}\n\n{question}".strip()}]
```

**The checks.** We score knowledge and behaviour *separately*. One combined score would hide which part is wrong.

```python
def verdict(reply, question, expected):
    stated = set(values(reply)) - set(values(question))   # numbers and shelf codes it states
    return "right" if expected in stated else "made up" if stated else "no value"

def fits(reply):
    return 0 < len(reply) <= SCREEN and "\n" not in reply
```

"Made up" and "no value" are both failures, but they are not equally bad. A clerk who sees no value walks to the shelf and looks. A clerk who sees a made-up price charges it.

**The questions.** Each page gives five questions: day price, deposit, late fee, shelf and phone extension. We used 4 pages (20 questions) to choose a prompt, and 8 other pages (40 questions) for the results. We split by *page*, so nothing we tuned on appears in the result. Lesson 7.5 shows what goes wrong otherwise.

### Choosing the prompt

We tried three prompts on the 20 questions, with and without the right page.

| Prompt | With the page: right and fits | Without the page: made-up values |
|---|---|---|
| The rule: only the value, 20 characters | 20 of 20 | 18 of 20 |
| Rule + "if you were not given the value, write: not sure" | 20 of 20 | **12 of 20** |
| Rule + "not sure" + four example replies | 20 of 20 | 17 of 20 |

With the page, all three are perfect. The difference shows only when the fact is missing, so **always test your prompt on questions it cannot answer.** We kept the second one.

The examples did not help here. Asked for an extension without the page, the model wrote "extension 2150", copied straight from one of our examples. Twenty questions give a hint and not proof, but watch for it: a small model may treat an example as a fact.

## 5. The results

Forty new questions, one row for each way of asking:

| | Right value | Made-up value | No value | Fits the screen |
|---|---|---|---|---|
| No help | 1 | 2 | 37 | 0 |
| Rule only | 0 | 36 | 4 | 38 |
| Better prompt (rule + "not sure") | 0 | 30 | 10 | 37 |
| Right page, no instructions | 39 | 1 | 0 | 0 |
| **Right page + better prompt** | **40** | **0** | **0** | **40** |

![Right values, made-up values and replies that fit, for four ways of asking](images/01-three-ways.svg)

Forty questions is a small test, so each count has a range around it. For 40 out of 40, the true rate is somewhere from 91% to 100%. For 0 out of 40, it is from 0% to 9%. (Lesson 7.3 shows how to work these out.) The differences below are far bigger than that.

**Each fix solved only its own problem.** The prompt took "fits the screen" from 0 to 37 and gave us no right values. The page took right values from 1 to 39 and did nothing for the form. You need both, because there were two problems.

**The better prompt was dangerous alone.** With no help, the model made up 2 values. With the rule, it made up 36. Adding "write: not sure" brought that down to 30. Six replies went from made up to no value and none went the other way, so the line does help (p = 0.03 with the paired test from lesson 7.3). But 30 invented answers out of 40 is still terrible. A larger model may obey better, but it cannot know Oddwell's prices either. Lesson 7.10 returns to this.

**The one right answer with no help was luck.** The model wrote that the deposit "is typically \$100". The page says 100 pounds. Even the currency was wrong.

### From by hand to RAG

So far we picked the page ourselves. In a real system, code must find it. The smallest RAG is two lines, using the keyword search from lesson 7.4:

```python
best = engine.search(question, 1)[0][0]            # number of the best matching page
messages = chat(better, question, pages[best])
```

When staff use the handbook's own names, this finds the right page for 40 of 40 questions. The prompts are then the same as those we built by hand, so the bottom row of the table is also the score of this small RAG system. At work, the model is often a paid service and the search is bigger, but the idea is the same.

## 6. What each choice costs over time

A paid model charges for tokens: one price for those it reads, another for those it writes. Let $r$ and $w$ be the tokens read and written for one request, and $p_r$ and $p_w$ the prices per million tokens. One request costs

$$
c = \frac{r\,p_r + w\,p_w}{1{,}000{,}000}
$$

There are two other kinds of cost. $S$ is the **setup**, paid once: people's time, examples, training. $F$ is the **fixed cost per month**, paid even if nobody asks anything, such as a rented machine. With $N$ requests a month, after $m$ months you have paid

$$
\text{total} = S + m\,(F + N c)
$$

Each choice puts its weight on a different letter:

| | Setup $S$ | Fixed $F$ | Per request $c$ |
|---|---|---|---|
| Better prompt | Small | None | Grows with every rule and example you add |
| RAG | Medium | The search system | The question plus the pages found |
| Fine-tuning | Large, and again for each new base model | A machine, if you must run the model yourself | Smallest: the rules are in the weights, not in the prompt |

Fine-tuning trades a big $S$, and often a big $F$, for a small $c$. When does that pay?

### Work one out by hand

You sort customer messages with a long prompt: 2,000 tokens in, 50 out. On 22 December 2026, [Together AI](https://www.together.ai/pricing) charged \$0.17 per million tokens read and \$0.25 per million written for the model Qwen3.5 9B. So

$$
c = \frac{2000 \times 0.17 + 50 \times 0.25}{1{,}000{,}000} = 0.0003525 \text{ dollars}
$$

Someone suggests a fine-tuned model that no longer needs the long prompt. This provider [serves fine-tuned models on a machine reserved for you](https://docs.together.ai/docs/deploying-a-fine-tuned-model), billed by the minute "even when idle". One H100, a large graphics card for running models, was \$5.49 an hour on the same price page. A month has about 730 hours, so $F = 5.49 \times 730 = 4007.70$ dollars. For that price, extra requests cost nothing until the machine is full.

The two monthly bills are equal when $N c = F$:

$$
N = \frac{F}{c} = \frac{4007.70}{0.0003525} \approx 11.4 \text{ million requests a month}
$$

Below that, the long prompt is cheaper **forever**. Now add the setup. We assume ten days of work at \$500 a day, so $S = 5000$ dollars.

- **5 million requests a month.** The prompt costs \$1,762.50 and the machine \$4,007.70. It never pays back.
- **20 million a month.** The prompt costs \$7,050.00, so the machine saves \$3,042.30 a month. The setup is paid back after $5000 / 3042.30 = 1.6$ months.

Check three things before you trust such a sum:

- **Can one machine carry 20 million requests a month?** We did not test that. Lesson 7.26 shows how.
- **Is there a cheaper way to serve the tuned model?** Some providers [bill some tuned models per token](https://docs.fireworks.ai/fine-tuning/deploying-loras). Then $F = 0$ and the answer changes completely.
- **Is the long prompt really full price?** Some providers charge less when many requests start with the same text. On [Anthropic's price list](https://platform.claude.com/docs/en/about-claude/pricing), re-reading saved text cost a tenth of the normal price or less (read on 22 December 2026).

### Do you even need search?

We could paste all 24 pages into every prompt and skip the search. That is 2,093 tokens per request against 171 for one page. At the same prices:

| Requests a month | One page, found by search | The whole handbook |
|---|---|---|
| 3,000 | \$0.09 | \$1.07 |
| 300,000 | \$9.06 | \$107.07 |
| 30,000,000 | \$906.34 | \$10,707.26 |

(Counted with our small model, for replies of the same length. Other models cut text differently.)

At 3,000 questions a month, search saves about one dollar. **If all your documents fit in the prompt and you have few requests, try pasting them first.** Then check that the model still finds the right line among 24 pages:

> NEEDS RUN: `python three_ways_lab.py --full`

## 7. Where it breaks

### The customer uses other words

Staff say "cement mixer". A customer says "the thing that turns concrete". We asked the same 40 questions with descriptions like that in place of the tool's name. We chose words that avoid the handbook's own, so this is close to the worst case.

Search found the right page for only 5 of 40. The till showed 5 right values (range 5% to 26%), 27 wrong ones, and 8 replies with no value. All 40 fit the screen.

The price for "the thing that turns concrete" came back as "25 pounds". That is not invented. It is a real price from another tool's page.

So when a RAG system gives a wrong answer, **look at the page it was given before you touch the prompt.** Lessons 7.4 to 7.8 are about making this search better.

### Teaching facts by fine-tuning

"Why not train the model on the handbook?" It is usually the wrong move.

- **It learns facts badly.** [Ovadia and others (2023)](https://arxiv.org/abs/2312.05934) compared the two directly. RAG did better than fine-tuning, both for facts the model had seen before and for new ones.
- **It can make the model less honest.** [Gekhman and others (2024)](https://arxiv.org/abs/2405.05904) found that models learn new facts slowly in fine-tuning, and that once they have learned them, they make up more answers.
- **Facts change.** When a price changes, you edit one page of a handbook. In a tuned model you must train and test again.

We did not run this comparison ourselves. The short rule is **RAG for facts, fine-tuning for form**, and a system can use both. Fine-tuning starts in lesson 7.13.

### Sums

Give the model two full pages and ask for a bill: *a customer hires the tile cutter for 3 days and the stump grinder for 4 days. Add both deposits. What is the total?* All the facts are there, and the form is easy. Python gets this right every time, because it calculates and does not predict.

We tried 30 of these, asking for the total only, and scored 0 out of 30. **Do not believe that number.** We allowed 20 tokens per reply. The model ignored the instruction, started to explain, and was cut off in the middle:

> The total cost for the Slatewell 3 tile cutter for 3 days is 3 days *

So the 0 measures our limit and says nothing about its arithmetic. When a score is 0% or 100%, read the replies before you explain it. The fair test, with room to work in steps, takes longer:

> NEEDS RUN: `python three_ways_lab.py --full`

Whatever it shows, the decision stays the same. A model that is right 99 times out of 100 still sends one wrong bill in every hundred. Code that multiplies sends none.

## 8. Three worked decisions

**Decision 1. The till at Oddwell.** Staff want prices on the screen.

- *Gap:* knowledge, plus one rule about form.
- *Cheap tests:* paste the page, write the rule. Together they gave 40 right out of 40.
- *Decision:* a short prompt plus facts. With 24 pages and 3,000 questions a month, try the whole handbook first, and add search only if the model gets lost in it. No fine-tuning, because there is nothing left for it to fix.
- *What would change our mind:* thousands of pages, or customers typing the questions.

**Decision 2. Sorting 20 million messages a month.** A large company sends each customer message to one of 12 teams. The rules take up 2,000 tokens of prompt, and they rarely change.

- *Gap:* behaviour. Everything needed is in the message and the rules.
- *Cheap test:* the long prompt, scored on messages people have already sorted. Say it does well.
- *Decision:* ship the prompt now. Then look at section 6. At this volume, a tuned model can pay for itself in about two months, if one machine can carry the load.
- *What would change our mind:* 5 million messages and not 20, or rules that change every week. Each change would mean training again.

**Decision 3. "How much did each branch earn last month?"** A manager wants to ask this in a chat window. The team plans to paste the sales records into the prompt.

- *Gap:* neither. The records exist, and the form is easy. The task is adding up thousands of rows.
- *Cheap test:* could a database query do it? Yes, exactly, every time.
- *Decision:* **none of these.** Run the query. A model may help turn the manager's sentence into a query, but it should not do the sum. Course 8 covers models that use tools like this.
- *What would change our mind:* a question such as "why do customers complain about this branch?" That needs reading, not adding.

## Exercises

**1. By hand.** Your prompt is 1,200 tokens and the reply is 100. Reading costs \$0.17 per million tokens and writing \$0.25. What do 100,000 requests a month cost? (Answer: \$0.000229 each, so \$22.90 a month.)

**2. Break-even.** At that price, how many requests a month would pay for a \$4,007.70 machine? (Answer: about 17.5 million.)

**3. Name the gap.** For each one, name the gap and the cheap test. (a) The bot calls customers "dude". (b) The bot quotes last year's delivery times. (c) The bot says that 4 March is always 5 days after 28 February. (Answers: (a) behaviour, so write the rule. (b) knowledge, so paste this year's page. (c) the wrong tool. It is 5 days in a leap year and 4 in other years, so subtract the dates in code.)

**4. Fewer inventions.** The chosen prompt still made up 30 values of 40. Try to do better with wording alone. Choose on the first 4 pages, and run your winner once on the others.

**5. Harder.** Help the search. Add a line to each page with two other names for the tool. How far does the "other words" result recover? Write the names *before* you look at the questions, or you are copying the answers in.

## Check yourself

<details>
<summary>A model gives a wrong price. You paste the right page into the prompt, and it is still wrong. Would RAG help?</summary>

No. RAG can only do automatically what you just did by hand. Look at the prompt, the page or the model first.
</details>

<details>
<summary>Why did "write only the value" make the model invent more?</summary>

It fixed the form and left the fact missing. The model was told to give a value, had none, and wrote a likely one. Before that, it had room to say it could not help.
</details>

## Summary

- Missing knowledge needs facts in the prompt. Wrong behaviour needs a better prompt first, and fine-tuning only for what is left. Exact work needs ordinary code.
- Score facts and form apart. Our better prompt took "fits the screen" from 0 to 37 out of 40, and made-up values from 2 to 30.
- Fine-tuning can save money, but only at high volume. Do the sum with your own prices.

**Next: 7.2 Reliable output.** Our replies had to fit a small screen. Usually another program reads them, and one missing bracket breaks it. We will make a model that cannot write the wrong format.

## Further reading

- Lewis et al., [*Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks*](https://arxiv.org/abs/2005.11401) (2020). Where the name RAG comes from.
- Brown et al., [*Language Models are Few-Shot Learners*](https://arxiv.org/abs/2005.14165) (2020). Showed how far examples in the prompt can go.
- The two papers on teaching facts by fine-tuning, linked in section 7.
