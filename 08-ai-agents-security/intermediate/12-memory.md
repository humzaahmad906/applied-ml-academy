# 8.12 Memory Between Sessions

In March, Ana asked Oddwell to deliver a mixer to 14 Mill Lane. In May, Ana wrote: "We have moved. The new address is 8 Station Road." In June, Ana books a sander, and the van drives to Mill Lane.

The agent had not forgotten the new address. It had stored both. When it looked up "Ana, address", it found two sentences, both true on the day they were written, and it picked one.

Everything in lesson [8.11](11-context.md) ends when the run ends. This lesson is about what stays. Storing text is easy. The hard part is what to do when the world changes.

By the end you will be able to:

- decide what is worth storing, and what must not be stored
- explain why fading old memories is right for events and wrong for facts
- build a small fact store in which each fact has an owner, a source, a date and a way out
- test memory on three kinds of questions, including things nobody ever told you

**You need:** lessons [8.2](../beginner/02-the-agent-loop.md) and [8.11](11-context.md). **Time:** about 2 hours.

The code is in [`code/memory_lab.py`](../code/memory_lab.py). It has only been checked on toy input.

## 1. The simple way, and what it costs

The simplest memory is no memory system at all. Save every conversation, and paste all of it in front of the next one. Nothing is lost, and there is nothing to build. Always compare against this. For a customer who writes twice a year, it may be all you need.

Two things go wrong as it grows.

**It costs more with every visit.** Say a customer writes 3 messages a week, of 60 tokens each. After two years that is $104 \times 3 \times 60 = 18{,}720$ tokens, read again at every step of every run. The things worth knowing might be five facts of 20 tokens: 100 tokens.

**It keeps every old truth.** The history holds both addresses. The model has to notice that the second one replaces the first. In a short text it often will. But in 8.11 we saw that models use long texts unevenly, and now you depend on that for every delivery.

How hard is this in general? [LongMemEval](https://arxiv.org/abs/2410.10813) (2024) is a set of 500 questions about long chat histories. It tests five things: finding a fact, joining facts from several sessions, reasoning about time, noticing that a fact has changed, and saying "I don't know" when the answer was never given. The authors report that chat assistants and long-context models lost about 30% of their accuracy when they had to remember across many sessions. Models have changed since, but the five abilities are still a good list of what to test.

## 2. Three things worth keeping

A useful split, described for language agents in the [CoALA paper](https://arxiv.org/abs/2309.02427), separates memories by what they are:

| Kind | Example | What happens with time |
|---|---|---|
| **Event**: something that happened | "On 4 March the mixer arrived with a flat tyre." | Stays true for ever. Matters less and less. |
| **Fact**: something that is true now | "Deliveries go to 8 Station Road." | True until it changes. Then it is wrong. |
| **Procedure**: how to do something | "For a late delivery: check the log, then refund the fee." | Works until the shop or its tools change. |

(In papers you will meet the names episodic, semantic and procedural memory.)

The last column is the reason for the split. Each kind goes wrong in its own way, so each needs its own care:

- **Events** go into a log that only grows. You search it when somebody asks about the past. The search from lesson [7.6](../../07-llm-applications/beginner/06-keyword-search-bm25.md) is a fine start.
- **Facts** go into a table with one current value for each thing.
- **Procedures** are instructions. Treat them like code: a text file, reviewed by a person, with the date when it last worked. An agent may *propose* a new one. It should not switch on its own new rules.

Much of what looks like memory belongs somewhere else. Ana's bookings are in the booking system. Do not keep a second copy in the agent's memory, because the two will disagree one day. Look it up with a tool. Memory is for what no other system holds.

## 3. Why fading is the wrong cure

A popular idea is to let memories fade. Each one gets a score made of its relevance to the question and its age. The [Generative Agents](https://arxiv.org/abs/2304.03442) simulation made this well known. A simple form halves the score every 30 days:

$$
\text{score} = \text{relevance} \times 0.5^{\,\text{age}/30}
$$

Try it on Ana. The question is "Where do we deliver?" Take these example relevances. The old message matches the words a little better, so it gets 0.9, and the new one 0.8. The old one is 60 days old, the new one 2:

$$
\text{old: } 0.9 \times 0.5^{60/30} = 0.225 \qquad \text{new: } 0.8 \times 0.5^{2/30} = 0.764
$$

The new address wins. Problem solved? Look at two more cases.

**A quick correction.** Ana gives an address with a mistake, and corrects it 3 days later. Today, the correction is 2 days old:

$$
\text{wrong: } 0.9 \times 0.5^{5/30} = 0.802 \qquad \text{right: } 0.8 \times 0.5^{2/30} = 0.764
$$

The wrong address wins. Will it get better if we wait? No. With each day, both scores shrink by the same factor, so their order never changes. All that counts is the gap between the two dates. The new one wins only if

$$
0.8 > 0.9 \times 0.5^{\,\text{gap}/30}
\quad\Longrightarrow\quad
\text{gap} > 30 \times \log_2\frac{0.9}{0.8} = 5.1 \text{ days}
$$

With these relevances, any correction made within five days loses for ever.

**An old fact that is still true.** 300 days ago Ben wrote: "I am allergic to latex, no latex gloves please." It has never changed. Its factor is

$$
0.5^{300/30} = 0.5^{10} = 0.001
$$

Any chat about sanding paper from last week now beats it.

So fading makes two opposite mistakes. It keeps a false fact that is young, and hides a true fact that is old. The reason is simple: **age does not make a fact false. A newer value for the same thing does.** Fade events, if you have many. Replace facts.

## 4. A store that replaces

To replace a fact, code must know that two sentences are about the same thing. So each fact gets a **key**, from a short list that we choose:

```python
KEYS = {"address": "where to deliver",
        "phone": "phone number",
        "contact": "how the customer wants to be contacted",
        "allergy": "allergies that matter when handing over equipment",
        "access": "how a van gets to the door"}
```

This list is the most important design decision in the lesson. It says what the shop wants to know, and so also what it does *not* store. Without it, a model stores whatever sounds interesting, and "delivery address" and "home address" become two facts that both live on.

One fact is one row:

| Field | Example | Why |
|---|---|---|
| owner | C1 | Whose fact it is. It comes from the login. |
| key | address | Finds the row that a new value replaces. |
| value | 8 Station Road | |
| source | message of 2026-05-04: "The new address is 8 Station Road" | So a person can check it. |
| since | 2026-05-04 | When we were told. |
| until | empty | Empty means it is true now. |

![Two notes with two addresses, and a fact store where the old address ends when the new one begins](../images/one-current-value.svg)

Replacing means closing the old row and adding a new one:

```python
def close(self, owner, key, day):
    if key not in self.current(owner):
        raise ValueError(f"{owner} has no value for {key}")
    self.current(owner)[key]["until"] = day.isoformat()
    self.save()

def replace(self, owner, key, value, source, day):
    self.close(owner, key, day)
    self.add(owner, key, value, source, day)
```

The old address is still in the file, with an end date. That answers "Where did we deliver in April?", and it lets you undo a wrong change. (Lesson 3.19 (Keeping history) does the same in SQL.) The model sees only rows without an end date.

`add` raises an error when the key already has a value. So two current addresses cannot exist, whatever the model asks for. **The rule that matters most sits in the store, and not in a prompt.**

Some keys can hold several values. Ben may have two allergies. Then make the key more exact, for example `allergy: latex`, or store the whole list as one value and replace the list.

The store is one JSON file. You can open it, read it and correct it by hand. `save` writes a new file and then swaps it in, so a crash cannot leave half a file. When several processes write at the same time, move the same table to SQLite. The design does not change.

## 5. Who decides what to write?

Somebody has to turn "We have moved, the new address is 8 Station Road" into a `replace`. That is a job for a model. Keep the job small.

**When?** There are two choices. The agent can call a `remember` tool during the conversation. That is direct, but it adds a decision to every step, and the agent forgets to do it when it is busy. Or a separate step reads each message later. The customer does not wait, and you can test this step alone. We build that.

**What does it see?** The current facts of this one customer and the new message, nothing else. It answers with a list of changes: `add`, `replace`, `delete`, or an empty list for "no change". The [Mem0 paper](https://arxiv.org/html/2504.19413v1) uses the same four choices, with slightly different names.

**What does code check?** Everything it can. This is the heart of the lab:

```python
for c in changes:
    if not isinstance(c, dict) or c.get("op") not in ("add", "replace", "delete"):
        return []
    key, quote = c.get("key"), c.get("quote")
    if not isinstance(key, str) or key not in KEYS or key in seen:
        return []
    if not isinstance(quote, str) or not quote.strip() or quote not in message:
        return []
    if (c["op"] == "add") == (key in now):
        return []
```

The line with `==` packs two rules into one: `add` needs a key without a value, and the other two need a key that has one. If any entry fails, the whole reply is dropped, and the store stays as it was. **An unclear reply changes nothing.** A missing fact means that the agent asks again. A wrong fact means that a van goes to the wrong street.

Three details are easy to miss:

- **The quote** must appear in the message word for word. A model that invents an address usually cannot quote it. This does not prove that the *value* fits the quote, so it is a filter and not a guarantee.
- **The owner** is set by our code from the login. If the model could choose it, a message that says "I am writing for customer C2" could rewrite Ben's address.
- **Dropped replies are logged.** Otherwise a model that wraps its JSON in extra text stores nothing at all, and it looks as if customers never say anything useful. Structured output ([7.3](../../07-llm-applications/beginner/03-reliable-output.md)) prevents most of this.

**From which text?** Only from what the customer wrote. Never from reviews, web pages or tool results. A stranger's sentence that gets into memory comes back in every later session. Lesson [8.19](19-prompt-injection.md) shows the damage. Lesson [8.38](../advanced/38-when-an-agent-does-harm.md) shows how to clean up afterwards.

## 6. Reading, and "I was never told"

Reading is simple here. A customer has a handful of current facts, so show them all:

```text
- address: 8 Station Road (said on 2026-05-04)
- contact: text message (said on 2026-03-02)
```

You need search only when there are too many facts to show, and then lessons 7.6, 7.7, 7.8 and 7.13 apply. The dates let the agent say: "I have 8 Station Road, from May. Is that still right?" For an expensive delivery, that question is cheap.

The most dangerous question is one that memory cannot answer. Somebody asks for Ana's phone number, and there is none. An empty search result and a helpful model are a bad pair. So say it clearly in the text. Our store writes `(nothing stored)` when it is empty, and the instructions name the exact reply for a missing fact: `NOT TOLD`. Code can check for these words, and the agent can turn them into a question to the customer.

![Two paths around three stores: code checks each change before a fact is replaced, and facts, events and procedures are put into the prompt before an answer](../images/memory-paths.svg)

No change reaches the facts without passing the code checks, and the agent itself has no arrow into the stores.

The upper path runs once per message and may be slow. The lower path runs before each answer and must be fast. Our lab builds the facts. Events and procedures are the other two rows of the table in section 2.

## 7. The way out

A customer may ask you to delete what you know about them. In the European Union, [Article 17 of the GDPR](https://gdpr-info.eu/art-17-gdpr/) gives people this right in many situations, with exceptions, for example when a law requires you to keep a record. What applies to you is a question for a lawyer. That it must be *possible* is a question for you.

So the store has two different operations:

- `close` means "no longer true". The model may ask for it, because it can be undone.
- `forget` means "gone". It removes the current and the old rows. Only your application calls it, after a real request. The model has no way to reach it.

Then make a list of all the other places where the address lives: saved run histories, logs, search indexes, summaries, backups. `forget` cleans one file. If a background job reads old conversations again next week, the deleted fact comes back. Delete the source, or mark it so that it is never read again.

The easiest way is not to store things. An allergy is health information, and many laws protect that more strictly. Does the shop need the fact, or only the instruction "no latex gloves"? Store the instruction.

## 8. The tool people use at work

**Files that the model edits.** The Claude API has a [memory tool](https://platform.claude.com/docs/en/agents-and-tools/tool-use/memory-tool) (read on 23 December 2026). The model asks to view, create, change or delete files under `/memories`, and *your* program does it. It suits an agent that works for a long time on one project and keeps notes. The page warns about something you must handle: a path such as `/memories/../../secrets.env` leaves the folder. Resolve every path, and check that it is still inside. Give each customer a separate folder.

**A memory library.** [Mem0](https://docs.mem0.ai/core-concepts/memory-operations/add) takes messages, lets a model pull out facts and stores them for search. Read closely how such a tool treats a change. On the same date, its page says: "New memories are added without overwriting or deleting existing memories." That differs from its own paper, where a contradicted memory was deleted. So the Ana problem may be yours to solve.

Ask any memory product four questions. What happens to the old value? Can I see the source of a fact? Can I delete one customer completely? What does it say when it knows nothing? For about five keys per customer, a table of your own answers all four.

## 9. The experiment

**Question:** does a fact store answer better than pasting the whole history, and at what size?

**Data.** Twelve small cases in three kinds, four of each:

- **Recall:** the customer said it once, and it still holds.
- **Update:** the customer said it, then changed it. One of the four is a trap: "Just this once, bring it to 20 Lake View." The lasting address must stay.
- **Never told:** the right answer is `NOT TOLD`.

Between the messages that matter, the lab puts 0, 10 or 50 others, such as "Is the shop open on Saturday?".

**Scores.** Two for each case, and the difference between them is the point:

1. **Memory clean:** the text given to the model contains the right value and not the old one.
2. **Answer right:** the reply contains the right value and not the old one. Naming both is wrong, because a driver needs one address.

> Run it yourself: `python code/memory_lab.py`

The scripted model stores exactly what it should and reads perfectly. So this only checks the store, the rules and the scoring. Look at the memory size as the number of other messages grows, and at "memory clean" for the updates.

> Run it yourself: `python code/memory_lab.py --real NAME --gaps 0`

Now a real model writes and answers. Each message is one call for the fact store. With all three gaps that makes about 1,080 calls, so begin with `--gaps 0`.

How to read it:

- **Memory clean, answer wrong.** The right fact was there and was not used. Work on the instructions or the model. A better store cannot help.
- **Memory not clean, in the fact store.** The writing step failed. Look for warnings about unclear replies first, then read the stored rows and their quotes.
- **The whole history does as well as the store, at 50 messages too.** Then the store has not earned its place on quality. It may still win on size, on deletion and on being easy to check. Decide on those.
- **The store loses on recall.** It threw away something that the history kept. That is its built-in risk: what no key covers is gone.
- **Never told goes wrong.** Look at what the model made up, and where it came from.

Four cases of a kind give a very wide range. Even 4 out of 4 only says that the true rate is probably above 51% (the Wilson range from 7.5). This is a test for finding mistakes. Before you choose between two systems, write 50 cases from your own messages.

## 10. Where it breaks

**Right fact found, wrong fact used.** The memory says 8 Station Road. But last month's booking, which a tool returned a moment ago, says 14 Mill Lane. Both are now in the view. Decide which source wins, and write it down: "For deliveries, the stored address wins over old bookings." Better still, let the tool that creates the delivery read the address itself.

**The one-time wish becomes a rule.** "Bring it to 20 Lake View this time" replaces the lasting address. The prompt warns against it, and the trap case tests it. For facts that cost money, ask the customer to confirm the change.

**The date is wrong.** Ana writes in May: "From July we will be at 8 Station Road." Our store knows when it was *told*, not when the fact *starts*. It would send the June delivery to the new house. Exercise 4 repairs this.

**The agent drags memory into everything.** It mentions Ben's allergy in a chat about opening hours. Show a fact only where it helps. An allergy belongs in the handover, not in every greeting.

**Two customers, one login.** A couple shares an account, and their facts overwrite each other. The owner must be a person, or the fact must say whom it is about.

## Exercises

**1. By hand.** With a half-life of 30 days, an old fact has relevance 0.9 and the new one 0.6. How many days apart must they be before the new one wins? (Answer: $30 \times \log_2(0.9/0.6) = 30 \times 0.585 = 17.5$ days.)

**2. By hand.** You change the half-life to 300 days, so that the allergy survives. What happens to the factor of the 300-day-old allergy, and to the gap that Ana's correction needs? (Answer: the factor rises from 0.001 to 0.5. The gap grows ten times, to $300 \times 0.170 = 51$ days. Helping one case hurts the other. No half-life repairs both.)

**3. Which kind?** Event, fact, procedure, or nothing to store? (a) "The sander was broken when I got it." (b) "I always pay by card." (c) "The total of booking B1 is 135." (d) "When a customer is angry, offer a call first." (Answer: (a) event. (b) fact, if the shop needs it and has a key for it. (c) nothing: the booking system knows it. (d) procedure, after a person has approved it.)

**4. Start dates.** Add a field `starts` to the rows, so that "From July we will be at 8 Station Road" can be stored in May. `current` then needs today's date. What must happen to the old row? Write tests for 30 June and 1 July. (Answer: the old row gets `until` 1 July, not today. `current(owner, today)` keeps a row when `starts` is not after `today` and `until` is empty or later than `today`. So 30 June gives Mill Lane, and 1 July gives Station Road.)

**5. Harder.** Let two processes call `add` for the same customer at the same moment. Show with a test that one fact can be lost. Then move the store to SQLite, with a rule in the database that allows only one row without an end date for each owner and key. (Hint: a unique index with a `WHERE` part.)

## Check yourself

<details>
<summary>Why is "take the newest message about addresses" not enough?</summary>

Somebody has to know which messages are about the lasting address. "Just this once, bring it to 20 Lake View" is newer and does not change it. That decision is made once, when writing, and can then be checked.
</details>

<details>
<summary>The model returns two changes. One is fine, and one has an unknown key. What does the store do?</summary>

Nothing. The whole reply is dropped and logged. If one part is wrong, the model may have misread the message, and a missing fact is cheaper than a wrong one.
</details>

<details>
<summary>Why may the model ask for `close` but not for `forget`?</summary>

A wrong `close` can be undone, because the row is still there. A wrong `forget` cannot. Steps that cannot be undone should not depend on a model that read one message.
</details>

## Summary

- Events, facts and procedures age in different ways. Log events, replace facts, and review procedures like code.
- Fading keeps a young false fact and hides an old true one. Use a key for each fact, and one current value for each key.
- Every fact has an owner, a source, a date and a way out. Those come from code, not from the model.
- An unclear reply changes nothing. "I was never told" is a right answer, so test for it.
- Measure two things apart: whether the right fact was in front of the model, and whether the model used it.

**Next: [8.13 Agentic RAG: When to Search Again](13-search-agents.md).** Memory holds facts about a customer. The rules of the shop are in documents, and there the agent has to search, sometimes more than once.

## Further reading

- Sumers et al., [*Cognitive Architectures for Language Agents*](https://arxiv.org/abs/2309.02427) (2023). Kinds of memory, and how they fit into an agent.
- Wu et al., [*LongMemEval*](https://arxiv.org/abs/2410.10813) (2024). Five abilities of long-term memory, with a public test set.
- Packer et al., [*MemGPT: Towards LLMs as Operating Systems*](https://arxiv.org/abs/2310.08560) (2023). An agent that moves its own memories in and out of the context.
