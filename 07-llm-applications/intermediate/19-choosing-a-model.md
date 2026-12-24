# 7.19 Choosing a Model

Two models have answered the same 200 questions from the staff of Oddwell Tool Hire. Model A gets 180 right and costs 0.45 cents a call. Model B gets 168 right and costs 20 times less.

One colleague says: "Take the best one." Another says: "Take the cheap one." Both have skipped the question that decides. What does a wrong answer cost the shop?

By the end you will be able to:

- rule out models before you spend a day on testing them
- set up a test that is fair to both sides
- work out what an answer costs, with its mistakes included
- say whether your test is large enough to make the choice, or whether you need more questions
- pin a model, and plan for the day it is switched off

**You need:** lessons [7.5](../beginner/05-build-the-test-first.md) and [7.18](18-serving-and-cost.md). **Time:** about 2 hours.

The code is in [`code/choose_model_lab.py`](../code/choose_model_lab.py). Its first command, `check`, proves the sums of this lesson and needs only NumPy. The part that runs two real models has not been run, so we report no scores for them. The scores of A and B are invented, so they have no product names.

## 1. First, what rules a model out

A proper test takes work. So begin with the questions that need no test. One "no" is enough.

1. **Does the text fit?** The **context window** is the most a model can read and write in one call. Count your longest prompt plus the answer, not the average.
2. **Can it read what you have?** Your language, and pictures or sound if you use them.
3. **May the data go there?** Look at the place where the model runs, and at the contract. This one is often decided by a lawyer, so ask early.
4. **May you use it for this?** A model that you download comes with a licence, and some licences forbid business use. Lesson [8.34](../../08-ai-agents-security/advanced/34-supply-chain.md) has more on what else to check in a download.
5. **Is it fast enough?** Look at the time to the first token and the time per token (lesson 7.18), measured with your prompts.
6. **Will it still be there next year?** Hosted models get switched off. Section 7 comes back to this.

### By hand

Suppose Oddwell opens a branch in Austria. The new assistant needs 6,000 tokens for its longest prompt and answer. The customers write German. A contract says that their messages stay in the building. The first word must appear within 2 seconds, and the product must run for at least 12 months.

Here are five example models:

| Model | Context | German | Can run in the building | Business use | First word | Available for |
|---|---|---|---|---|---|---|
| V | 200,000 | yes | **no** | yes | 0.8 s | 14 months |
| W | **4,096** | yes | yes | yes | 0.5 s | no limit |
| X | 32,000 | yes | yes | yes | 1.1 s | no limit |
| Y | 128,000 | yes | yes | **no** | 1.6 s | no limit |
| Z | 40,000 | yes | yes | yes | 1.9 s | no limit |

V falls out because the messages would leave the building. W is too short by about 1,900 tokens. Y may be used for research only. X and Z are left, and nobody has written a single test question yet.

("No limit" is for models whose files you hold. Nobody can switch them off.)

"Knows German" on a model page is a claim, not a score. So use the table to throw out clear cases, and let your test decide the rest.

> Run it yourself: `python code/choose_model_lab.py limits`

Change `MODELS` and `NEEDS` at the top of the file to your own. The command prints the reasons for each model.

## 2. Public rankings make the shortlist

A public ranking can tell you which three or four models to try. It cannot choose for you. The people behind it did not ask your customers' questions, and small gaps are often luck. Section 7 of lesson [7.5](../beginner/05-build-the-test-first.md) and section 8 of lesson [6.20](../../06-llms-from-scratch/intermediate/20-evaluating-base-models.md) show how to read them.

So take three candidates from the ranking, and go on with your own questions.

## 3. A fair test

Five rules keep the contest fair.

**The same questions for everyone.** Then the comparison is paired, and hard questions are hard for both (lesson 7.5, section 5).

**The same number of tries for each prompt.** Your prompt was probably written for the model you use today. You changed it until that model behaved, so the old model has a head start. So give each candidate the same budget, for example five versions of the prompt, and keep the best one of each. Set the number before you start.

**All tries on the development set.** The best of five tries looks better than it is. Compare the winners once, on questions that no try has seen.

**A broken format is a wrong answer.** Suppose 8 of B's 200 replies cannot be read by your program. If you leave them out, B has $168/192 = 87.5\%$. But the customer behind a broken reply got nothing. The honest number is $168/200 = 84\%$. The same goes for timeouts.

**Count every token that is written.** Some models write a long text to themselves before they answer. You may never see it, and you still pay. Anthropic's page, for example, [says](https://platform.claude.com/docs/en/build-with-claude/thinking/pricing) that these tokens "are billed as output tokens, whether or not the response shows them" (read on 24 December 2026). Take the number of tokens from the usage that comes back with each reply, not from the length of the answer.

At the end you need four counts. Two models can both be right, both be wrong, or only one of them can be right:

| | B right | B wrong |
|---|---|---|
| **A right** | 160 | 20 |
| **A wrong** | 8 | 12 |

A has $160 + 20 = 180$ right, and B has $160 + 8 = 168$. The two counts that matter are the 20 and the 8. We will need them in section 5.

## 4. The cost of an answer, with its mistakes

You pay twice for an answer. First for the call. Then, if the answer is wrong, for what the mistake causes: a second call from the customer, ten minutes of a colleague, a refund.

Let $c$ be the price of the call, $p$ the share of right answers, and $w$ the cost of a wrong one. On average, an answer costs

$$
c + (1 - p)\,w
$$

For the call we take two rows from the table in lesson 7.18, with 2,000 tokens read and 50 written. A costs \$0.0045 and B costs \$0.000225.

**A wrong answer costs 5 cents.** Perhaps the staff member notices and looks it up.

- A: $0.0045 + 0.10 \times 0.05 = 0.0095$
- B: $0.000225 + 0.16 \times 0.05 = 0.0082$

B is cheaper, with all its extra mistakes.

**A wrong answer costs 10 cents.**

- A: $0.0045 + 0.10 \times 0.10 = 0.0145$
- B: $0.000225 + 0.16 \times 0.10 = 0.0162$

Now A is cheaper, although each call costs 20 times more.

Somewhere between 5 and 10 cents they are equal. Set the two costs equal and solve for $w$:

$$
c_A + (1 - p_A)\,w = c_B + (1 - p_B)\,w
\quad\Rightarrow\quad
w = \frac{c_A - c_B}{p_A - p_B}
$$

The top is what you pay extra for each call. The bottom is the share of mistakes that this extra money prevents. So the result is **the price of one prevented mistake**:

$$
w = \frac{0.0045 - 0.000225}{0.90 - 0.84} = \frac{0.004275}{0.06} = 0.071
$$

A saves you a wrong answer for about 7 cents. If a wrong answer costs you more than that, buy it. If it costs less, do not. We call this number the **border**.

### What does a wrong answer cost?

Nobody has this number ready. You can still get close. Write down what happens after a wrong answer, step by step, and put a price on each step.

*Example.* Staff time costs 24 dollars an hour. The assistant gives a shelf number that does not exist. The colleague sees it at once and asks again: 5 seconds, 3 cents. Now it gives a shelf that exists and is the wrong one. They walk there, find nothing, and look it up: two minutes, 80 cents. And if it tells a *customer* a deposit that is 100 pounds too low, there is an argument at the counter.

If your product makes several kinds of mistakes, do the sum for each kind of question. Sending each kind to its own model is the subject of lesson [11.17](../../11-system-design/intermediate/17-routing.md).

And look at the size of the whole thing. At 5 cents, B saves about 0.13 cents an answer. With 30,000 answers a month that is 38 dollars. A meeting about it costs more.

## 5. How sure is that border?

So the border is 7 cents. Suppose your wrong answer costs 20 cents, almost three times as much. Is A the right choice?

Be careful. The 0.06 came from 200 questions, and other questions would have given another number. So here is the paired formula from lesson [7.15](15-testing-rag.md), section 4, step by step.

Give each question a difference: $+1$ if only A is right, $-1$ if only B is right, and 0 if they agree. We have 20 times $+1$, 8 times $-1$ and 172 times 0.

1. The average is $(20 - 8)/200 = 0.06$. That is A's lead, 6 points.
2. The squares are 1 for the 28 questions where they differ. Their average is $28/200 = 0.14$.
3. Subtract the square of the average: $0.14 - 0.06^2 = 0.1364$. The root is 0.369. That is how much a single difference spreads.
4. For the average of 200, divide by $\sqrt{200}$: $0.369/14.14 = 0.026$.
5. The 95% range is $0.06 \pm 1.96 \times 0.0261 = 0.06 \pm 0.0512$.

So A leads by something between **0.9 and 11.1 points**. The whole range is above zero. By the usual rule, A is clearly better, and McNemar's test agrees: a split of 20 to 8 has $p = 0.036$.

Now put both ends into the border:

$$
\frac{0.004275}{0.1112} = 0.038 \qquad\qquad \frac{0.004275}{0.0088} = 0.485
$$

If A's true lead is 11 points, a prevented mistake costs 4 cents. If it is only 0.9 points, it costs almost 49 cents. **The border lies somewhere between 4 and 49 cents.**

| Your wrong answer costs | What the test says |
|---|---|
| 2 cents | Take B. Even with the largest lead, A does not pay |
| 20 cents | This test cannot tell you |
| 5 dollars | Take A. Even with the smallest lead, it pays |

This is the main point of the lesson. "A is significantly better" was true and did not help. **The question is not whether A is better, but whether it is better by enough.** And for very cheap and very dear mistakes, even a rough test gives a clear answer.

It also tells you how exact your guess of $w$ has to be. If you are sure that a mistake costs dollars and not cents, you do not need to know if it is 3 or 8.

### When the test cannot tell

**Ask more questions.** At 20 cents, A pays if its lead is more than $0.004275/0.20 = 0.0214$, about 2 points. We saw 6. So the range must become narrower than $0.06 - 0.0214 = 0.0386$ on each side. The half-width is $1.96 \times 0.369/\sqrt{n}$, so

$$
n = \left(\frac{1.96 \times 0.3693}{0.0386}\right)^2 \approx 352
$$

About 150 more questions would do, *if* the shares stay as they are. They will move, so treat this as a plan. And set the number before you look again. If you stop as soon as you like the answer, luck gets many chances.

**Or choose, and know what it costs to be wrong.** Take the two ends again, at 20 cents:

- You take A, and the true lead is only 0.0088. Then A costs $0.004275 - 0.0088 \times 0.20 = 0.0025$ dollars too much for each answer.
- You take B, and the true lead is 0.1112. Then B costs $0.1112 \times 0.20 - 0.004275 = 0.018$ dollars too much for each answer.

The second mistake is seven times larger. So if you must decide today, take A, and write down that the test did not prove it.

> Run it yourself: `python code/choose_model_lab.py table 0.05`

It prints both costs, the border with its range, and "A", "B" or "test more". Try 0.02, 0.20 and 5 as well. At 0.05 it says "test more", although our sum in section 4 favoured B. Both are right: B is the better guess, and the range does not rule out A. Then put your own counts and prices into `TEST` at the top of the file.

With few differences, say fewer than 10 in each direction, this simple formula is too optimistic. Lesson [7.36](../advanced/36-did-it-get-better.md) has a better one.

## 6. Start with the biggest or the smallest?

**Begin with the best model that passes the limits.** First find out whether this can be done at all. If the best model gets 60%, the trouble is probably in your pages, your prompt or the task. If you had started with a small model, you would not know whether to blame the model or yourself.

**Then go down until your test complains.** A group of practitioners who wrote down their first year of building such products [put it like this](https://applied-llms.org/) (section 2.2.4, read on 24 December 2026): "Choose the smallest model that gets the job done." A better prompt or a few examples can help the small model catch up.

A small model also tends to answer sooner, and that is not in our formula. If your users wait for the text, give speed a limit in section 1.

## 7. Write it down, pin it, plan the change

**Write it down.** Half a page is enough: the limits, the candidates, the four counts, the border with its range, your guess for the cost of a mistake, and the date. When a new model comes out, you change a few numbers and do the sum again.

**Pin the exact version.** Many providers offer a fixed name for one version and a short name that moves to the newest. With the moving name, your model can change without a word, and your test result belongs to a model that you no longer use. Use the fixed name, and log the name that comes back in the reply.

**Plan the change.** Fixed versions do not live forever either. For public models, Anthropic [gives](https://platform.claude.com/docs/en/about-claude/model-deprecations) at least 60 days' notice, and "requests to retired models fail" (read on 24 December 2026). Look up what your provider promises, and keep three things ready:

- **the test**, so that a new candidate takes a day and not a month
- **the saved answers of the model you use now**, because you cannot make them once it is gone
- **the second choice**, with its own prompt, already tested once

Changing the model is a release like any other. It goes through the same gate as a new prompt, and it needs a way back. Lesson [10.35](../../10-mlops/advanced/35-releasing-a-prompt.md) shows how to do that with prompt, model and settings in one bundle.

## 8. The lab: two real models

The lab can hold this contest with two small models that you can download, Qwen2.5-1.5B-Instruct (as A) and Qwen2.5-0.5B-Instruct (as B).

- **Data:** the 120 booking messages from lesson [7.3](../beginner/03-reliable-output.md). Code knows the right answer for each.
- **Compared:** both models with the same prompt. That prompt was written for A, so by section 3 the contest is not quite fair. Exercise 6 repairs this.
- **Score:** a reply is right when tool, days and delivery are all right. A broken format is wrong.
- **Range:** the messages come from only 20 wordings, with six tools each. Six near copies are not six independent questions. So the lab averages over each wording first, and takes the range over the 20 wordings with the bootstrap from lesson 7.6.

> Run it yourself: `python code/choose_model_lab.py real 0.0045 0.000225`

The two model files are 3.1 and 1.0 GB, about 4 GB together. It uses a GPU if you have one. Without one it works on the CPU, slowly. The two numbers are the prices of a call to A and to B. The ones above are only the examples of this lesson, so put in what you would pay. A third number sets the cost of a wrong answer. It is 10 cents if you leave it out.

How to read it:

- **B has few valid replies.** Then many of its mistakes are broken formats. Constrained decoding (lesson 7.3) can repair those without a larger model. Do that before you choose.
- **The upper end of the border is `inf`.** The range of A's lead includes zero. No price of a mistake can prove that A is worth it, with this test.
- **The range is wide.** Expect that with 20 wordings. To narrow it you need new sentences, not more tools in the same ones.
- **B leads.** Then there is no border, and B wins on both counts. Check first that A's prompt is not broken.

## 9. Where it breaks

**The name "latest" moves.** You tested one model and use another (section 7).

**The new model has seen your test.** If your questions come from a public set, they may be in the training data of the newer model and not in the older one's. The newer one then looks better than it is. Keep questions of your own that were never published.

**The cheap model talks more.** Price lists compare tokens, and models differ in how many they write. If B writes three times as many as A, its call is dearer than the list suggests. Always work with the price of a *call*, from real usage.

**The two models refuse different things.** Both have 84%. One says "I don't know" when it fails, the other invents a price. Those mistakes do not cost the same. If refusals matter in your product, give them their own cost, as in lesson [7.9](../beginner/09-answers-you-can-check.md).

**The judge belongs to the family.** If a model marks the answers, it may prefer text from its own family (lesson 7.5, section 7). Use a judge from a third family, or check in code.

## Exercises

**1. By hand.** A is right 95% of the time and costs \$0.012 a call. B is right 92% of the time and costs \$0.002. Where is the border? (Answer: $0.010/0.03 = 0.33$ dollars. If a wrong answer costs more than 33 cents, take A.)

**2. Too close.** On 200 questions, only A is right 14 times and only B is right 12 times. A costs more. Can you choose by quality? (Answer: no. The lead is $2/200 = 0.01$. The spread is $\sqrt{0.13 - 0.0001} = 0.360$, and $1.96 \times 0.360/14.14 = 0.050$. So the range is $-4$ to $+6$ points. Unless a mistake is very expensive, take the cheaper one, if both pass the limits. If it is very expensive, test more.)

**3. Move a limit.** In section 1, the contract changes and the messages may leave the building. Which models are worth a test now? And if the product must also run for 24 months? (Answer: V, X and Z. With 24 months, V falls out again, because it is only available for 14.)

**4. Two numbers.** A model is 3 points better in the public ranking and 2 points worse on your 200 questions. Which number do you use? (Answer: yours, with its range. Two points on 200 questions may well be luck, so the likely result is "no clear difference", and then the price decides.)

**5. Harder: B thinks first.** Before it answers, B writes a long text to itself, so it writes 600 tokens where A writes 50. Both read 2,000. Use the prices of Claude Haiku 5.5 for B and Claude Sonnet 5.6 for A from lesson 7.18. What does a call to B cost now, and where is the border, if the scores stay 90% and 84%? (Answer: $(2000 \times 0.10 + 600 \times 0.50)/1{,}000{,}000 = 0.0005$ dollars, more than twice as much as before. The border is $(0.0045 - 0.0005)/0.06 = 0.067$. It hardly moves, because B is still nine times cheaper than A. What may move is the waiting time, and the score. Test B again *with* its thinking.)

**6. Make the lab fair.** Write three versions of the prompt for each model, choose on the messages of 10 wordings, and compare the two winners on the other 10. (There is no fixed answer. If A's lead shrinks, a part of it came from the prompt.)

## Check yourself

<details>
<summary>A is significantly better than B. Is that a reason to pay for it?</summary>

Not yet. It tells you that the lead is above zero. You need to know if the lead is large enough to pay for the dearer call, at your price of a mistake.
</details>

<details>
<summary>The range of the border goes from 4 to 49 cents, and your mistake costs about 5 dollars. Do you need more questions?</summary>

No. Your price is far above the whole range, so A pays in any case. More questions would only make a clear answer clearer.
</details>

<details>
<summary>Why save the answers of the model you use today?</summary>

When it is retired, you cannot ask it anything. The saved answers let you compare every later candidate with it, question by question.
</details>

## Summary

- Rule models out first: size of the text, language, place, licence, speed, and how long they stay. That needs no test.
- Be fair. Same questions, same number of tries for each prompt, broken formats count as wrong, hidden tokens count as written.
- An answer costs $c + (1 - p)\,w$. The border is the extra price of a call divided by the lead in right answers.
- The border has a range. If your price of a mistake lies outside it, choose. If it lies inside, ask more questions, or take the side where being wrong costs less.
- Pin the version, keep the test and the old answers, and have a second choice ready.

**Next: [7.20 Keeping It Healthy](20-keeping-it-healthy.md).** The model is chosen and people use the product. Now we need to know when it goes wrong, before the customers tell us.

## Further reading

- Yan and others, [*What We've Learned From A Year of Building with LLMs*](https://applied-llms.org/) (2024). Sections 2.2.2 to 2.2.4 are on moving prompts, pinning versions and small models.
- Anthropic, [*Model deprecations*](https://platform.claude.com/docs/en/about-claude/model-deprecations). An example of what a provider promises. Find the same page of your own provider.
- AWS, [*Content Domain 1*](https://docs.aws.amazon.com/aws-certification/latest/ai-professional-01/ai-professional-01-domain1.html) of its exam for generative AI developers. Skills 1.2.1 and 1.2.2 list what choosing a model means in that job.
