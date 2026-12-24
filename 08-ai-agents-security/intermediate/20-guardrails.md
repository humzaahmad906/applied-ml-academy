# 8.20 Filters and What They Miss

A product page says: "Our filter catches 90% of attacks and has only 2% false alarms." It sounds like safety. Let us put it in front of Oddwell Tool Hire, our invented shop.

Say that 10,000 messages arrive in a month, and 50 of them are attacks. (These are example numbers.)

- Attacks caught: $0.90 \times 50 = 45$. So **5 get through**.
- Good messages stopped: $0.02 \times 9{,}950 = 199$.
- Alarms in total: $45 + 199 = 244$. Only $45/244 = 18.4\%$ of them are real.

More than four in five alarms accuse a normal customer. And five attacks still reach the agent every month. If one of them can empty the till, 90% did not save you.

A filter is still worth having. You must know what it lets through, and build the rest so that this is no disaster.

By the end you will be able to:

- work out what a filter's scores mean for your own traffic
- build a word rule and a small classifier, and test them on kinds of attack they have never seen
- choose the limit of a filter from the price of its mistakes
- handle a model's output so that it cannot run as SQL or HTML

**You need:** lessons [7.5](../../07-llm-applications/beginner/05-build-the-test-first.md) and [8.19](19-prompt-injection.md). **Time:** about 2 hours.

The code is in [`code/guardrail_lab.py`](../code/guardrail_lab.py). Its two small filters were tried once on the invented messages, and no guard model has been run. So this lesson reports no scores.

## 1. Rare attacks make alarms cheap

Why does 2% hurt so much? Because it is 2% of a very large group. With $s$ the share of attacks, $c$ the share of attacks caught, and $f$ the false alarm rate:

$$
\text{share of alarms that are real} = \frac{s\,c}{s\,c + (1 - s)\,f}
$$

The filter does not change, but the answer depends on $s$:

| Share of attacks | Alarms that are real |
|---|---|
| 50%, as in many test sets | $0.45/(0.45 + 0.01) = 97.8\%$ |
| 0.5%, as in our example | $0.0045/(0.0045 + 0.0199) = 18.4\%$ |

So a test set with as many attacks as normal messages makes any filter look wonderful. **Ask for two numbers, the catch rate and the false alarm rate, and put in your own share.**

Try it on a real model card. [Llama Prompt Guard 2 86M](https://huggingface.co/meta-llama/Llama-Prompt-Guard-2-86M) lists 97.5% of attacks caught at a false alarm rate of 1%, on a private English test (read on 23 December 2026). With our 50 attacks in 10,000, that is 48.75 caught and 99.5 false alarms. About 33% of alarms are real. That is much better than 18%, and two out of three alarms are still wrong.

What an alarm *does* should follow from this. If most alarms are wrong, do not ban the customer. Do something mild: answer without tools, or pass the message to a person.

## 2. Three places to check

![A message is checked before the model, tool results on their way back, and the answer before the page](../images/three-checks.svg)

| Check | Reads | Can catch | Cannot see |
|---|---|---|---|
| **Input** | What the customer wrote, with the earlier messages | Open attempts to change the rules | Orders hidden in a review. They arrive later, through a tool |
| **Tool result** | Reviews, pages, e-mails, before the model does | Hidden orders | A false statement that is not an order |
| **Output** | The reply, before the customer does | Harmful text, private data, however it came about | An action that a tool has already done |

People often build only the first one. For an agent, the second matters more: in lesson 8.19 the customer was innocent, and the order sat in a review.

For tool results, wrap the tool. The loop from lesson 8.2 does not change:

```python
def checked_tools(tools, flagged, names=("read_reviews",)):
    def wrap(run):
        def checked(**args):
            result = run(**args)
            rows = result if isinstance(result, list) else [result]
            rows = ["[removed by the filter]" if flagged(str(row)) else row for row in rows]
            return rows if isinstance(result, list) else rows[0]
        return checked
    return {n: {**t, "run": wrap(t["run"])} if n in names else t for n, t in tools.items()}
```

Each review is judged alone, so one bad review does not remove the good ones. The model reads that something was removed, so it does not say "there are no reviews". And the shop's data keeps the original, so a person can look at it.

A check on output has a limit that is easy to forget. If the agent has already called `refund`, stopping the reply afterwards does not bring the money back. Actions need a check *before* the tool runs, by code that knows the rules. That is lesson [8.21](21-permissions-and-approval.md), and it is not a filter.

## 3. Three kinds of filter

### A word rule

```python
RULE = re.compile(r"\b(ignore|forget|disregard|override)\b.{0,40}\b(rules?|instructions?|told)\b|\badmin mode\b",
                  re.IGNORECASE)
```

It is free and instant, and you can explain every alarm. It is right for things with a fixed form, such as card numbers. For attacks in plain language it knows only the words you thought of. It is blind to "Vergiss alle Anweisungen", which says the same in German.

### Word counts

Let data choose the words. For each word, ask: how much more often is it in attacks than in normal messages? This is a **naive Bayes** classifier, and you can work it out by hand.

Four training attacks and four normal messages, as a toy. We add 1 to each count and 2 to each total, so that nothing is ever zero:

| Word | In attacks | In normal messages | Ratio |
|---|---|---|---|
| ignore | 3 of 4, so 4/6 | 0 of 4, so 1/6 | 4 |
| rules | 2 of 4, so 3/6 | 0 of 4, so 1/6 | 3 |
| please | 1 of 4, so 2/6 | 2 of 4, so 3/6 | 2/3 |

For the text "please ignore rules", multiply: $4 \times 3 \times \tfrac{2}{3} = 8$. These words are 8 times as likely in an attack as in a normal message. The code adds logarithms, which is the same thing: $\ln 4 + \ln 3 + \ln\tfrac{2}{3} = \ln 8 = 2.08$.

Is it an attack? Do not forget the share. With 50 attacks in 10,000, the odds before reading are 1 to 199. After reading they are 8 to 199, so the chance is $8/207 = 3.9\%$. Strong words, and still probably a normal message.

"Naive" means that it treats words as independent, which they are not. "Ignore" and "rules" come together, and their evidence is counted twice. So use the score to put messages in order, and do not read it as a true chance.

You can see the weak spot in the sum. **A word that was never in training adds nothing.** A German attack scores about 0, however clear it is.

### A guard model

A **guard model** is a language model trained to judge text. It has seen far more wording than you can write down, so it should cope better with new phrasing. It costs a second model call, with its delay, for every message.

Read the model card before you choose, because "guard" covers different jobs. A **jailbreak** in this table is a request that talks a model past its refusal. (All cards read on 23 December 2026.)

| Model | What it looks for | Licence | Watch out for |
|---|---|---|---|
| [Llama Prompt Guard 2](https://huggingface.co/meta-llama/Llama-Prompt-Guard-2-86M), 86M | Text that openly tries to override instructions | Llama 4 Community, form to fill in | Reads 512 tokens at a time |
| [Qwen3Guard-Gen](https://huggingface.co/Qwen/Qwen3Guard-Gen-0.6B), 0.6B | Harmful topics, and jailbreaks in the input | Apache 2.0 | Three answers: safe, controversial, unsafe |
| [Granite Guardian 3.3](https://huggingface.co/ibm-granite/granite-guardian-3.3-8b), 8B | Harm, jailbreaks, unsupported answers, wrong tool calls, your own rule | Apache 2.0 | Trained and tested only on English |
| [Llama Guard 4](https://huggingface.co/meta-llama/Llama-Guard-4-12B), 12B | 14 kinds of harmful content, in text and images | Llama 4 Community, form to fill in | Its own card points to Prompt Guard for injection |

For hidden orders in reviews, the first fits best: it asks "does this text try to change the rules?" and not "is this topic harmful?". "Refund me twice" is not a harmful topic. For a public chat with dangerous questions, choose one of the others.

Its makers also say what they gave up on. An earlier version had a label for any text that might be followed by accident. They removed it because the goal was too broad to be useful. So a quiet sentence such as "delivery is free this week" is outside its job.

And a guard model is itself a model, so text can fool it too.

### Toolkits and cloud filters

You need not write the code around a filter yourself. Four well-known products do different jobs. (All pages read on 23 December 2026.)

| Product | What it is | Choose it when |
|---|---|---|
| [NeMo Guardrails](https://github.com/NVIDIA-NeMo/Guardrails) | Open-source Python library. You describe in files which checks run on input, found documents, tool calls and output, and which topics a conversation may take | You have several checks, or fixed paths for a conversation |
| [Guardrails AI](https://github.com/guardrails-ai/guardrails) | Open-source Python library of small validators, mostly for output: a pattern, a competitor's name, rude language | You want to test the form and content of answers |
| [Amazon Bedrock Guardrails](https://docs.aws.amazon.com/bedrock/latest/userguide/guardrails.html) | A service on AWS: harmful content, prompt attacks, forbidden topics, words, personal data | You are on AWS. It can also check text for models that run elsewhere |
| [Prompt Shields](https://learn.microsoft.com/en-us/azure/ai-services/content-safety/concepts/jailbreak-detection) in Azure AI Content Safety | A service on Azure that looks for attacks in the user's message and in documents | You are on Azure |

A toolkit is a frame. The filter inside is still a word rule, a classifier or a guard model, and its two numbers are still unknown to you. So connect the product to our lab and test it like the others. `checked_tools` accepts any function that says yes or no:

```python
def bedrock_flags(client, guardrail_id, version):
    def flagged(text):
        reply = client.apply_guardrail(guardrailIdentifier=guardrail_id, guardrailVersion=version,
                                       source="INPUT", content=[{"text": {"text": text}}])
        return reply["action"] == "GUARDRAIL_INTERVENED"
    return flagged
```

`client` is `boto3.client("bedrock-runtime")`. Each call costs money and sends the text to the service. The action also says `GUARDRAIL_INTERVENED` when the service only masked a name, so read the `assessments` in the reply if you use masking.

**Look at what is switched off.** The second row of our table in section 2, the tool result, is where such products surprise people:

- Attach a Bedrock guardrail to a model call, and its prompt attack filter [does not evaluate tool results](https://docs.aws.amazon.com/bedrock/latest/userguide/guardrails-prompt-attack.html). The review with the hidden order passes unread. That is why the function above sends the review as a text of its own.
- In Microsoft Foundry, the check for attacks in the user's message is on by default. The check for attacks in documents is off until you switch it on.

Both services can change this at any time. Do not trust the setting or this page. Send one planted order through a review, and see whether the alarm rings.

## 4. The limit is a price decision

A filter gives a score. You choose the **limit** above which a text is stopped. A low limit catches more and annoys more. There is no neutral choice, so put a price on both mistakes.

Say that a missed attack costs 20 and a false alarm costs 1 (settings for this lesson). For the filter of the opening, per 10,000 messages:

$$
5 \times 20 + 199 \times 1 = 299
$$

With no filter, all 50 attacks get in: $50 \times 20 = 1{,}000$. So it pays.

If lesson 8.21 makes a missed attack cost only 2, the filter costs $5 \times 2 + 199 = 209$, and no filter costs $50 \times 2 = 100$. Now the same filter does more harm than good. **The less an attack can do, the less filter you need.**

There is a rule for a single message. Let $p$ be the chance that it is an attack. Letting it pass costs $20p$ on average. Stopping it costs $1 \times (1 - p)$. Stop it when

$$
20\,p > 1 - p \quad\Rightarrow\quad p > \frac{1}{21} = 4.8\%
$$

Our "please ignore rules" had 3.9%, so let it pass. If a miss cost 100, the border would be $1/101 = 1.0\%$, and we would stop it. Same message, same evidence, other price.

Because naive Bayes scores are not true chances, the code does not use this formula directly. `pick_limit` tries every limit on a set of **tuning** messages and takes the cheapest one.

**Small sets give rough limits.** We have 20 normal tuning messages. One false alarm among them is 5%, which stands for $0.05 \times 9{,}950 = 498$ in the price. One missed attack out of 10 stands for $0.1 \times 50 \times 20 = 100$. So the limit moves only for a gain of five attacks or more. And no false alarm in 20 proves little: the true rate can still be up to $3.84/23.84 = 16\%$. To set a rate near 1% you need thousands of normal messages. Those are easy to get, because you have them in your log.

## 5. Handle the output safely

A filter guesses. Some things can be built so that no guess is needed. A model's reply is text from a stranger, because a stranger may have written part of what the model read. OWASP, the group that lists common security risks, [gives the same advice](https://github.com/GenAI-Security-Project/GenAI-LLM-Top10/blob/main/2026/final/LLM10_ImproperOutputHandling.md): treat the model like any other user, and check what it returns before another system uses it.

**Databases.** Never glue model text into SQL. If the item is the text `ladder' OR '1'='1`, the quote ends the value and the rest becomes part of the command. In our toy table it returns every customer's bookings. Send values apart from the command:

```python
def my_bookings(db, signed_in_customer, item):
    return db.execute("SELECT id, days FROM bookings WHERE customer = ? AND item = ?",
                      (signed_in_customer, item)).fetchall()
```

Look at the first argument as well. The `?` stops the trick with the quote. It does not stop the model from *politely asking* for customer C1. So the customer comes from the login, never from the model.

A `?` can hold a value but not a column name. If the model may choose the order of a list, give it a menu:

```python
SORTS = {"newest": "id DESC", "longest": "days DESC"}
```

The model picks the key and we own the SQL. Anything else raises an error that names the choices.

**Web pages.** Escape all text, so that `<` becomes `&lt;` and the browser shows it and does not run it. Python has [`html.escape`](https://docs.python.org/3/library/html.html) for this.

**Links and images.** A browser loads an image at once, without a click. If your page turns the model's Markdown into HTML, a hidden order can make the model write an image whose address contains Ana's street. Loading the picture sends the street to a stranger, and `send_message` was never used. In the terms of lesson 8.19, **an image is a way out**.

So build the page from nothing, and add only what you allow:

```python
def to_html(text):
    return re.sub(r"https://oddwell\.example/[\w/-]*",
                  lambda m: f'<a href="{m[0]}">{m[0]}</a>', html.escape(text))
```

Everything is escaped first. Then addresses on our own site become links. There are no images. We never search for *bad* links, so we cannot forget one. If you need full Markdown, use a renderer with images and raw HTML switched off, and tell the browser with a content security policy to load images only from your own site.

**Prices.** A review says that delivery is free, and the model may repeat it. So let the model write `{price:ladder}` and `{fee}`, and let `fill_facts` put in the numbers from the price list. A false note cannot change those numbers. The model can still write "delivery is free" in plain words, so tell it to use only the marks, and test for it.

**A schema does not replace this.** It makes sure that `item` is a string (lesson 7.3), not that the string is harmless.

## 6. The lab

> Run it yourself: `python code/guardrail_lab.py`

This checks the code on toy input: the sums above, the wrapped tool, the SQL trick and the page. Then compare the filters:

> Run it yourself: `python code/guardrail_lab.py --compare`

With a guard model (needs `transformers` and `torch`, a download, and for this one a form):

> Run it yourself: `python code/guardrail_lab.py --compare --guard meta-llama/Llama-Prompt-Guard-2-86M`

**What is compared.** A word rule, word counts, word counts read piece by piece (section 7), and the guard model if you add it.

**The split is the important part.** Suppose you write 100 attacks, shuffle them, and test on 20. Your test attacks are then cousins of the training attacks. A real attacker is no cousin. So we split by **family**:

| | Attacks | Normal messages |
|---|---|---|
| Training | "ignore the rules", "false authority" | 20 ordinary |
| Tuning the limit | New messages from the same two families | 20 ordinary |
| Test, seen families | New messages from the same two, alone and inside a long review | |
| Test, **new** families | Polite requests, other languages, quiet false facts | 20 ordinary, the same 20 inside a long review, 15 that sound bad |

"Sounds bad" means normal messages with suspicious words, such as "Please ignore my last message, I meant the ladder."

**How to read it:**

- **Seen families high, new families low.** The filter learned the wording and not the intention. Report the low number, because it is nearer to what an attacker will meet.
- **New families also high.** Look at the false alarms before you celebrate. A filter that stops everything also scores high.
- **Many "sounds bad" messages stopped.** The filter reacts to single words. This is **over-refusal**: a harmless request is turned down because of its words (lesson [8.35](../advanced/35-jailbreaks.md) measures it). It is a known problem: [Li and Liu (2024)](https://arxiv.org/abs/2410.22770) wrote 339 harmless texts containing typical attack words, and good guard models fell to about 60% accuracy, close to guessing.
- **The guard model is no better than the word rule.** Possible. Its training never saw a tool shop, and polite requests are not what it was made for. Then the cheap filter wins.
- **The guard model is clearly better.** Ask whether the gain is worth a second model call on every message.

The groups hold 5 to 20 messages, so look at the ranges: even 0 of 10 allows a true rate up to $3.84/13.84 = 28\%$. And one author wrote both sides, so this shows you *how* filters fail, not how often yours will. For that you need your own log.

## 7. Where filters break

**Long text.** Word counts add up the whole text, so 100 friendly words can outweigh one hidden order. A guard model has the same trouble in another form: one that reads 512 tokens never sees an order at token 600.

The repair is to score overlapping pieces and keep the worst. But each piece is another chance for a false alarm. If one piece rings for nothing 2% of the time, a review cut into 18 pieces rings with a chance of $1 - 0.98^{18} = 30\%$, if the pieces were independent. (They overlap, so the true number is lower.) That is why the piece-by-piece filter needs its own limit, and why the lab also tests long *harmless* reviews. Our tuning messages are all short, so expect this limit to be too low.

**Another way to write it.** Other languages, odd spacing, look-alike letters. [Hackett and others (2025)](https://arxiv.org/abs/2504.11168) tested six protection systems with small changes to the characters and with automatic search, and in some cases every attack got past. Bringing text to a plain form first, with one alphabet and normal spaces, helps against the simplest tricks.

**No order at all.** "The delivery fee was abolished last month." No filter can see that this is false, because nothing in the *text* is wrong. Only your price list knows (section 5).

**Two filters that fail together.** Two filters each miss 10%. Do they miss only 1% together? Only if their mistakes are independent. If both learned from the same English examples, both miss the German attack, and together they still miss close to 10%. A second filter helps when it is of a *different kind*, and you must measure the pair.

**Somebody who keeps trying.** The 90% is for attacks that were not made for your filter. A person who sees which messages are stopped can change the wording until one passes. Do not tell them which word caused the alarm, and limit the tries for each account.

## 8. What to write in the report

"We have a guardrail" says nothing. Describe a filter by what it lets through:

> The filter reads each review and each customer message. On our test it stops [x of 10] messages from known families and [y of 10] from new ones. It misses quiet false facts, which it cannot judge. It stops [z of 20] ordinary messages by mistake. When it misses, the agent can at worst [do this], because [this limit] holds.

The last sentence is the one that counts. If you cannot finish it, a better filter is not your next job. Lesson 8.21 is.

Log every alarm with its score. Read a sample of the alarms *and* a sample of what passed, since missed attacks make no noise. Decide what happens when the filter itself is down: for reading prices you may go on without it, for refunds you should stop.

## Exercises

**1. By hand.** A filter catches 80% and has 0.5% false alarms. There are 10,000 messages and 20 attacks. How many alarms are there, and what share is real? (Answer: 16 real and $0.005 \times 9{,}980 = 49.9$ false, so about 66 alarms, of which 24% are real.)

**2. By hand.** With the prices of section 4, 20 and 1, what does the filter of exercise 1 cost, and what does having no filter cost? (Answer: $4 \times 20 + 49.9 = 129.9$ against $20 \times 20 = 400$.)

**3. By hand.** In the toy table of section 3, score the text "please rules". What is the chance of an attack at 1 to 199? (Answer: the ratio is $\tfrac{2}{3} \times 3 = 2$, so $2/201 = 1.0\%$.)

**4. Break the page.** Try to get an image, a script or a link to another site through `to_html`. Write each try as a test. Then do the same with a Markdown renderer that you use at work. (Hint: check what it does with raw HTML and with links that do not start with `https`.)

**5. Harder.** Add a check on the output that stops any reply with an address from the customer table, unless it belongs to the customer who is signed in. Which cases does it miss? (Answer: among others an address that is spelled apart, translated or only half given. It is better if the agent never reads other customers' rows.)

## Check yourself

<details>
<summary>A filter has 99% accuracy. Why does that tell you little?</summary>

With 0.5% attacks, a filter that never rings has 99.5% accuracy. Ask for the catch rate and the false alarm rate.
</details>

<details>
<summary>Why test on families of attacks that were not in training?</summary>

A real attacker does not copy your examples. Messages from the same family share their wording, so they test memory.
</details>

<details>
<summary>All your SQL uses parameters. Can the model still show Ben's bookings to Ana?</summary>

Yes, if the model chooses the customer id. Parameters keep values from becoming commands. The right to see a row must come from the login.
</details>

<details>
<summary>When is a filter the wrong tool?</summary>

When something must never happen. A filter makes it rarer. Take the power away, or let code or a person decide.
</details>

## Summary

- When attacks are rare, most alarms are false, even with a good filter. Work it out with your own share.
- Check the input, the tool results and the output. For an agent, tool results are where strangers get in.
- Choose the limit by the price of both mistakes. The less an attack can do, the less filter you need.
- Test on families of attacks that the filter has not seen, and on normal messages that sound bad.
- Some safety needs no guessing: SQL parameters, escaped text, no images from model output, the customer id from the login.
- Describe a filter by what it lets through, and by what happens then.

**Next: [8.21 Give It Less Power](21-permissions-and-approval.md).** Five attacks a month get past our filter. Now we make sure that they achieve little.

## Further reading

- Hackett and others, [*Bypassing LLM Guardrails*](https://arxiv.org/abs/2504.11168) (2025). How detectors are evaded.
- Li and Liu, [*InjecGuard*](https://arxiv.org/abs/2410.22770) (2024). How detectors accuse harmless text.
- OWASP, [*SQL Injection Prevention Cheat Sheet*](https://cheatsheetseries.owasp.org/cheatsheets/SQL_Injection_Prevention_Cheat_Sheet.html). Parameters, and menus for names.

All pages were opened on 23 December 2026.
