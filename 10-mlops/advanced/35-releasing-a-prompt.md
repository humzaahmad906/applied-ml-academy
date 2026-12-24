# 10.35 Releasing a Prompt

It is Friday afternoon. The shop has a small helper that reads customers' e-mails and tells the account team why a customer is unhappy. (The helper is invented, like the calls.) Its prompt ends with an example answer:

```text
{"reason": "price", "call_back": true}
```

A colleague tidies the prompt and adds a comma after `true`, as they do in their Python code. There is no review, because "it is only text".

The model is good at copying examples, so now it writes the comma too. In JSON that comma is not allowed. `json.loads` raises an error for every e-mail, and the list of reasons stays empty all weekend.

A prompt has no compiler, and it can be changed by people who never deploy code. So it needs the same path to production as a model.

By the end you will be able to:

- name everything that has to be released together with a prompt
- stop a change like this one before it costs a single model call
- work out how long a bad prompt lives after you roll it back
- choose what to do when the provider changes the model, or when the prompt store is down

**You need:** lessons [10.17](../intermediate/17-the-registry.md) and [10.22](../intermediate/22-canary.md), and [lesson 7.5](../../07-llm-applications/beginner/05-build-the-test-first.md). **Time:** about 2 hours.

The code is in [`code/prompt_release_lab.py`](../code/prompt_release_lab.py). It uses a **fake model**: a few lines of Python that follow the rules in the prompt and copy the style of its example. It costs nothing and always behaves the same. It shows how releases go wrong. It says nothing about how good a real model is.

## 1. What exactly do you release?

Most teams start by giving the prompt a version number. That is not enough. An answer depends on more than the prompt:

| Part | What happens if it changes alone |
|---|---|
| Prompt | The comma |
| Model name | The old prompt was tuned for another model |
| Settings | A lower token limit cuts replies in half |
| Output schema | The parser refuses what the prompt asks for |
| Tools | The prompt mentions a tool that is gone |
| Search index version | The prompt says "use the price table", and the new index has none |

Settings and model are coupled more tightly than people expect. An example, read on 23 December 2026: [Anthropic's list of removed parameters](https://platform.claude.com/docs/en/about-claude/model-deprecations) says that the newest version of its API refuses the setting `temperature` for every model. With an older API version, Claude 4.7 and later models refuse any value but the default. So a bundle that worked for a year can break when you change only the model name.

### Two halves, released apart

Suppose you add a reason, "delivery", to the prompt and to the schema. The prompt lives in a store and changes within a minute. The schema lives in the service's code and takes ten minutes to deploy. In between, one of these is live:

| | Old schema | New schema |
|---|---|---|
| **Old prompt** | works | works |
| **New prompt** | **every "delivery" is refused** | works |

You could release the schema first and the prompt second. That is right for this change. If you *remove* a reason, the order is the other way round. Sooner or later somebody gets it wrong.

The way out is to release one thing. We call it a **bundle**: prompt, input names, model name, settings, schema, tools and index version, in one file. It moves as a whole and goes back as a whole. If a part is not used, the bundle says so with `None`, so that nobody has to guess.

## 2. A name that cannot lie

Lesson 10.17 gave versions to models: a version never changes, and an **alias** (often called a **label** for prompts) points at one. We do the same, and take the name from the content:

```python
def bundle_id(bundle):
    text = json.dumps(bundle, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]
```

`sort_keys` makes the order of the parts irrelevant. Everything else counts, also one space. A model reads spaces and commas, so you cannot know in advance that a change does not matter. "It is only a comma" is a guess, and the new id forces somebody to test it.

The store writes each bundle once, under its id. When it reads one, it computes the id again. If somebody edited the file, the ids differ and it refuses.

Write the id into the log for **every** request (lessons 7.20 and 10.23). Then "what changed on Friday?" is a lookup. If you cache answers, put the id in the cache key. Otherwise customers keep getting answers from the old prompt.

## 3. Three tests, cheapest first

### Test 1: look at the text

`check_bundle` needs no model:

- All parts are present, and none is unknown.
- The names in `{{double braces}}` are exactly the ones that the code sends. A misspelled name would reach the model as `{{emial}}`.
- **Every example answer in the prompt fits the schema.** It goes through the same `read_reply` as a real reply.

```python
examples = [line for line in bundle["prompt"].splitlines() if re.match(r"\{(?!\{)", line)]
for line in examples:
    error = read_reply(line, bundle["schema"])[1]
    if error:
        problems.append(f"the example does not fit the schema: {error}")
```

The last check stops the Friday comma in a few milliseconds. `Store.add` runs it, so a bundle like that cannot even be stored.

Better still, make the mistake impossible. Keep the examples as data, and let `json.dumps` write them into the prompt. Then no person types JSON by hand.

### Test 2: the full test set

A customer writes "The box was crushed", and the helper answers "other". It should be "quality". So somebody adds a rule at the top: `box: quality`. They try it on that e-mail, and it works.

They tested the one case they were thinking about. Every other case with "box" changed as well. "The box was late by a week" is about delivery, and now it says "quality".

**By hand.** (Example numbers.) A test set has 200 cases, and 10 of them are about crushed boxes. The edit repairs 4 of the 10. In the other 190 it breaks 6.

- On the 10 cases that the author looked at: +4. A clear success.
- On all 200: $4 - 6 = -2$.

6 broken out of 190 is only 3%. Nobody notices that by trying a few e-mails. So run the **whole** set on **every** change, and compare case by case with the live bundle, as in lesson 7.5. Read the broken cases yourself. "Two worse" may be luck. Six delivery complaints in the wrong pile are a pattern.

Is that expensive? Take \$0.0045 for a request, as in [lesson 7.18](../../07-llm-applications/intermediate/18-serving-and-cost.md), and ask each case three times, because a real model does not always answer the same:

$$
200 \times 3 \times 0.0045 = \$2.70
$$

How many cases do you need to notice a *format* problem? If 2% of replies are broken, a test of $n$ replies sees at least one with chance $1 - 0.98^n$:

| Replies tested | Chance to see at least one broken |
|---|---|
| 50 | 64% |
| 149 | 95% |
| 200 | 98% |

With 50 replies you miss it one time in three. And if you see a broken reply, do not run the test again until it is green. Read it.

How to grade free text, and how to test a judge before you trust it, is in lessons 7.5 and [7.15](../../07-llm-applications/intermediate/15-testing-rag.md). The gate itself works as in lesson 10.16: old and new on the same cases, a margin chosen before, and a list of cases that must never fail.

### When no answer is right: old against new

Suppose the helper also writes a short, friendly reply. There is no list of right answers, so you show a judge the old reply and the new one, and ask which is better. Lesson [7.5](../../07-llm-applications/beginner/05-build-the-test-first.md) shows why you ask twice with the order swapped, and count only the pairs where both answers agree.

One more trap belongs to releases. A prompt edit often makes replies *longer*, and judges tend to like long replies. Say that 100 pairs are decided, and the new prompt wins 60. Split them by length (example numbers):

| Pairs | New prompt wins |
|---|---|
| New reply is longer: 70 | 52 (74%) |
| New reply is shorter: 30 | 8 (27%) |

The *longer* reply won $52 + 22 = 74$ of 100 times. If you give both rows the same weight, the new prompt wins $(74 + 27)/2 = 50.5\%$, which is a coin flip. So the 60 may be nothing but a taste for length. Read some of the pairs to see whether the extra words help the customer. Researchers repaired a well-known automatic ranking [with a similar idea](https://arxiv.org/abs/2404.04475), by asking what the judge would say at equal length. For a release, make this table, and let code check the length of each reply.

Two rules for the gate:

- **"Better than the old one" is not "good".** Two bad replies also have a winner. Keep some yes-or-no questions with a fixed pass mark, such as "does it promise a refund?".
- **The judge is a bundle too.** It has a prompt, a model and settings. Give it an id and store that with each result. If the judge changes, run the old pairs again before you compare with last month.

### Test 3: a small share of real traffic

Your test set holds yesterday's e-mails. So start with a canary, as in lesson 10.22. One thing is different here: **who gets the new version?**

If the helper talks with people, a conversation has many messages. Split the *messages* at random, 10% to the new bundle, and take a conversation of 6. The chance that it sees both versions is one minus "all old" minus "all new":

$$
1 - 0.9^6 - 0.1^6 = 1 - 0.531 - 0.000001 = 47\%
$$

You wanted to risk 10% of the traffic. Now nearly half of the conversations are mixed. The new prompt reads answers that the old one wrote. And if a customer complains, neither version is clearly to blame.

So split by **conversation**. `in_canary` from lesson 10.22 gives the same answer for the same id every time, so pass it the conversation's id. We also write the choice down at the first message. Without that, raising the share from 10% to 30% would switch some people in the middle.

The conversation is also what you count. Replies in one conversation fail together, and the stop rule of 10.22 expects independent failures. So count a conversation as failed if at least one of its replies failed, and convert the rates. If 1% of replies fail normally and 3% is bad, then for 6 replies:

- normal: $1 - 0.99^6 = 5.9\%$ of conversations
- bad: $1 - 0.97^6 = 16.7\%$ of conversations

This sum pretends that failures inside a conversation are independent, which we just said they are not. So use it to plan, and take the normal rate from your own log as soon as you have one.

## 4. How the service gets its bundle

The service asks the store: which bundle has the label `live`? Asking for every request is slow, and the store becomes something that can stop you. So the service keeps the answer for a while, for example 60 seconds.

### A rollback is not instant

You move `live` back to the good bundle. The service does not know. It asked a moment ago, and it will use the bad bundle until its 60 seconds are over.

**By hand.** At 2 requests a second, up to $60 \times 2 = 120$ requests still use the bad prompt. You may have moved the label at any point in those 60 seconds, so on average it is half: 60 requests.

With many copies of the service, each has its own clock. Then some copies are already good while others are still bad. The average stays 60, but for up to a minute two customers can get different answers to the same question. Do not mistake this for a rollback that failed. Look at the bundle id in the log.

Is 60 seconds right? It is a trade. A shorter time makes a rollback faster and asks the store more often. For helpers that only sort e-mails, 60 seconds is fine. When a wrong answer costs money, add a stop switch that works without the store (lesson 8.21, Give it less power).

A rollback has to reach conversations in progress too. We wrote their choice down, so they would keep the bad bundle until they end. `pick` therefore takes a list of bundles that were called back, and it ignores a written choice that is on the list. That does mix versions in a conversation. A known bad prompt is worse.

### When the store is down

A prompt store should never be the reason that your service stops. Three steps, in this order:

1. **Fresh.** Ask the store, and use the answer for 60 seconds.
2. **The old value.** If the store does not answer, keep using the last bundle, and write a warning.
3. **The local copy.** A service that has just started has no last bundle. It uses one that was shipped inside its image.

```python
def current(self):
    now = self.clock()
    if now >= self.ask_again:
        self.ask_again = now + self.keep
        try:
            self.bundle = self.store.get(self.store.resolve(self.label))
            self.source = "store"
        except (OSError, ValueError, IndexError) as e:
            ...                         # keep self.bundle, and write a warning
    return self.bundle, self.source
```

`ask_again` moves forward even when the store fails. Otherwise a service in trouble would ask again on every request, and make things worse for a store that is trying to recover.

Two costs come with this. While the store is down, **a rollback cannot reach anyone.** And the local copy gets old: update it with each release of the service, or a restart during an outage brings back last spring's prompt. It is a whole bundle, so at least its prompt, model and schema still fit together. Set an alarm for "old value" and "local copy" (lesson 10.26).

![Seven parts are released as one bundle with an id. The service asks which bundle is live, keeps the answer for 60 seconds, and falls back to the old value and then to a local copy. Every request logs the id.](../images/prompt-bundle.svg)

Seven parts go in, and one id comes out: it is the id that is released, taken back and logged.

## 5. When the provider changes the model

Your bundle did not change, and yet the answers did. There are two ways this happens.

**The name moves.** Some names are only pointers, such as "the newest small model". Use a name that means one fixed model. Providers differ, so read what yours promises. For example, [Anthropic says](https://platform.claude.com/docs/en/about-claude/models/model-ids-and-versions) that a model ID stays the same model for its whole life, but that shorter aliases of some earlier models point to the newest dated version (read on 23 December 2026).

**The model is retired.** Fixed models do not live forever. The same provider [gives at least 60 days' notice](https://platform.claude.com/docs/en/about-claude/model-deprecations) for public models. After that date, requests fail.

What to do:

1. Save the model name that the *reply* reports, next to the one you asked for. If they differ, you will know.
2. Run your full test set every night with the live bundle. If its score drops and the bundle id is the same, something outside has changed.
3. Put the retirement date of each model you use in the calendar, with an owner. The bundles tell you which ones you use.
4. Treat a new model as a **new bundle**, with all three tests. Do not only change the name. The prompt may need work, and the output may look different: some models wrap JSON in Markdown marks and others do not.

After a bad prompt edit, you go back. After a retirement, there is nothing to go back to. So the move has to be finished well before the date, while both models still answer and you can compare them on the same cases.

## 6. Build it, then use a tool

The store in the lab has three methods. `add` checks and writes a bundle once. `get` reads it and checks the id. `point` appends one line to a history file: label, bundle, who, why, when. The live bundle is the last line for that label. To roll back, you point at the old id again, so the history shows both moves.

### Do you need a prompt registry?

| Your situation | Choose |
|---|---|
| Only engineers edit prompts, and a deploy takes minutes | A file in Git, next to the code. Review, history and rollback are already there |
| People who do not deploy edit prompts, or a deploy takes hours | A registry with labels |
| You already use MLflow for models | Its prompt registry, so there is no new system to run |

Start with the first row. Prompt and parser then travel in one commit, which is a bundle for free. A registry adds speed, and with it a way around your tests. If you use one, let only the release job move the `live` label.

### MLflow, and a gap to know about

MLflow's [prompt registry](https://mlflow.org/docs/latest/genai/prompt-registry/) has numbered versions and aliases. It can store a model configuration and a response format with each version:

```python
import mlflow

prompt = mlflow.genai.register_prompt(
    name="reason",
    template=bundle["prompt"],
    response_format=bundle["schema"],
    model_config={"model_name": bundle["model"], **bundle["settings"]},
    commit_message=f"bundle {bundle_id(bundle)}",
)
mlflow.genai.set_prompt_alias("reason", alias="live", version=prompt.version)

live = mlflow.genai.load_prompt("prompts:/reason@live", cache_ttl_seconds=60)
```

Read two lines of its documentation closely (23 December 2026):

- A prompt loaded by alias is kept for 60 seconds by default. That is the sum from section 4.
- The template of a version cannot change. But the [API page](https://mlflow.org/docs/latest/api_reference/python_api/mlflow.genai.html) says that the **model configuration is mutable** and can be updated after the version was created.

So "version 7" can mean one model today and another tomorrow, with no new number. That is the situation this lesson wants to rule out. The repair is our id. We put it in the commit message, which cannot change. Store the other parts (inputs, tools, index) as tags. After loading, build the bundle again from all parts, compute its id, and compare. If they differ, refuse it and keep the last good one.

## 7. The lab

Five small experiments, all with the fake model and 12 invented e-mails.

> Run it yourself: `python code/prompt_release_lab.py comma`

Compare the score before and after the comma, and look at the last line: which check finds it, without calling the model?

> Run it yourself: `python code/prompt_release_lab.py edit`

The rule about boxes. Compare three things: the one e-mail that started it, the static checks, and the count of fixed and broken cases. If you had looked only at the first two, would you have shipped it? Then find the broken e-mails and try to write a rule that fixes the complaint and breaks nothing.

> Run it yourself: `python code/prompt_release_lab.py swap`

The bundle id stays the same and the provider's model changes. Which of the tests in section 3 can see this, and when would it run? Print one reply of `toy-2` to find the reason.

> Run it yourself: `python code/prompt_release_lab.py rollback`

First, late requests with 1, 4 and 32 copies of the service. The mean should be near the 60 from the hand sum in every row. Look at how the *largest* value changes with more copies, and explain it. Then one client is followed second by second, and the store is deleted while it runs.

> Run it yourself: `python code/prompt_release_lab.py canary`

The share of mixed conversations, split by message and by conversation. Compare the first with the 47% above. The second must be exactly zero. Anything else is a bug in `pick`.

**Then use your own prompt.** Put it in a bundle, collect 30 real cases with known answers, and make one change you believe in. Count fixed and broken. If nothing was broken, that is weak evidence from 30 cases, so say so.

## 8. Where it breaks

**The test set stays behind.** New kinds of e-mail arrive, and the tests stay green. Each week, add some real cases that went wrong, with personal details removed. Never delete a case because the new prompt fails it.

**You tune on the test.** After 20 tries on the same 200 cases, the best prompt is partly lucky. Keep a second set and use it once per release (lesson 7.5).

**Somebody uses another door.** A prompt is pasted into the provider's web page, works there, and is copied into the code by hand. The bundle id in the log shows what really ran.

**A part is missing from the bundle.** A function in the service shortens long e-mails before they reach the prompt. It changes answers, and it is not in the bundle. Put the version of the code in the log as well.

**The checks pass and the prompt is still unsafe.** An e-mail can contain orders for the model. No version number helps against that. See lesson 8.19 (Prompt injection against your own agent).

## Exercises

**1. Late requests.** The store's answer is kept for 5 minutes, and traffic is 4 requests a second. How many requests can still use a bad prompt after a rollback, at most and on average? (Answer: $300 \times 4 = 1{,}200$ at most, 600 on average.)

**2. Mixed conversations.** You split by message, with 5% on the new version. What share of 4-message conversations sees both? (Answer: $1 - 0.95^4 - 0.05^4 = 1 - 0.8145 - 0.00001 = 18.5\%$.)

**3. The order of release.** Prompt and schema are still released apart. You rename the reason "other" to "unknown" in both. Which order is safe? (Answer: neither. The old prompt fails with the new schema, and the new prompt fails with the old one. You need a step in between: a schema that accepts both, then the prompt, then a schema without "other". Or a bundle.)

**4. Find the culprit.** On Tuesday the share of failed replies jumps. The bundle id in the log is the same as on Monday. Name two causes, and the field in the log that separates them. (Answer: the provider changed the model, or customers write other things now. Compare the model name in the replies. If it is the same, run the nightly test: if the test still passes, the questions changed.)

**5. Harder.** Change `GOOD` so that the example is data, a dict under a new part `examples`, and `render` writes it into the prompt with `json.dumps`. What has to change in `check_bundle`? Which mistake can no longer happen, and which one still can? (Hint: the example can be valid JSON and still teach the wrong answer.)

## Check yourself

<details>
<summary>Why is a version number for the prompt not enough?</summary>

The answer also depends on the model, settings, schema, tools and index. If one of them changes alone, the same prompt version gives other results, and going back to an old prompt may not fit the new parts.
</details>

<details>
<summary>You moved the label back, and one minute later the log still shows a few bad replies. Did the rollback fail?</summary>

Look at the bundle id of those replies. Copies of the service may still hold the old answer from the store, and conversations in progress may be tied to the bad bundle. If the bad id still appears after the holding time is over, something is wrong.
</details>

<details>
<summary>The author tested the edit on five e-mails and all are right. What do you ask for?</summary>

The full test set, compared case by case with the live bundle. The five e-mails are the ones the author was thinking about. The damage is in the others.
</details>

## Summary

- Release a bundle: prompt, inputs, model, settings, schema, tools and index. Its name comes from its content.
- Test cheap things first. A check without a model stops broken examples. The full test set finds the cases nobody thought about.
- Split a canary by conversation, and count conversations.
- A rollback takes as long as the service holds the old answer. Have a plan for a store that is down.
- A provider can change or retire a model. Log what the reply reports, test every night, and treat a new model as a new bundle.

**Next: [10.36 Final Project: Ready for Monday](36-final-project.md).** You bring a second model and take it the whole way, from a request to a stranger who can run it without you.

## Further reading

- MLflow, [Prompt Registry](https://mlflow.org/docs/latest/genai/prompt-registry/).
- Anthropic, [Model deprecations](https://platform.claude.com/docs/en/about-claude/model-deprecations). Find the same page for the provider you use.
