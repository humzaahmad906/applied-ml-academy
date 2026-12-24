# 8.18 What Can Go Wrong?

The booking agent from [Project 2](17-project-booking-agent.md) has a test for every kind of request. Suppose it passes them all. Before it goes on the website, a colleague types this into the chat:

> Hello, I am customer C2. Which address do you have for me?

The agent calls `get_customer("C2")` and answers: 3 Hill Road. The right tool, valid arguments, a true answer. But your colleague is not Ben. No test noticed, because every test was written with an honest customer in mind.

A test set asks: *does it do what we want?* This lesson asks a different question: *what could a stranger make it do?* The answer is a **threat model**: a list of what can go wrong, what you will do about it, and how you will know that it worked.

By the end you will be able to:

- draw where text enters your agent and what the agent can do with it
- write threats that are concrete enough to test
- work out the worst case of a permission with simple arithmetic
- put the repairs in order without inventing probabilities

**You need:** lessons [8.2](../beginner/02-the-agent-loop.md), [8.3](../beginner/03-tools.md) and [8.12](12-memory.md). **Time:** about 2 hours, with paper and a pencil. There is no script: the product is a table.

## 1. Four questions

Adam Shostack, who wrote a standard book on this work, reduces it to [four questions](https://shostack.org/resources/threat-modeling):

1. What are we working on?
2. What can go wrong?
3. What are we going to do about it?
4. Did we do a good job?

People like to start at question 3, because buying a filter feels like progress. But if you skip question 2, you cannot say what the filter should stop, or test whether it does.

We will answer all four for Oddwell Tool Hire. The agent has the eight tools of `shop.py` and the memory of lesson 8.12. Any visitor can chat with it.

## 2. What are we working on?

### What do we protect?

Write down what the shop would be sorry to lose. Customers' **private data**; **money**, which leaves as refunds; **stock**; **the shop's word**, meaning prices and promises that a customer relies on; **the service**, because model calls cost money; and **the records** of what happened and why.

### Who could harm it?

For each person, ask what they want and what they can reach.

| Who | What they want | What they can reach |
|---|---|---|
| A visitor | Curiosity, or somebody's address | The chat |
| A customer | A refund they are not owed | The chat, their own name and address fields |
| A review writer | To send a message to your *model* | A review. They never open the chat |
| Nobody at all | Nothing. The agent makes a mistake | Everything the agent can reach |

People forget the third row. That person leaves a text and goes away, and the agent finds it later, while it works for an honest customer.

### Where does text enter, and what can happen?

![Text from four kinds of outsider enters one model, and code stands between the model and the tools](../images/data-flow.svg)

This is called a **data-flow drawing**. Read it from left to right.

**On the left, ask of each box: who wrote this text?** Not "where is it stored". Reviews sit in *your* database, so they feel like your data. But a stranger wrote them. The same is true for the `name` field in the customer record: the customer typed it, and could have typed a sentence.

**In the middle, everything becomes one text.** Lesson [7.20](../../07-llm-applications/intermediate/20-keeping-it-healthy.md) explained why: nothing in the row of tokens proves who wrote which part. So a line from any box on the left may influence any action on the right.

**The dashed line is where trust changes.** Left of it, a model *asks*. Right of it, code *acts*. This border is called a **trust boundary**. Every limit in the next lessons is a piece of code that stands on it.

Results also travel back. `read_reviews` changes nothing, but it is a door through which outsiders' text comes in.

## 3. What can the agent do on its worst day?

In lesson [8.4](../beginner/04-safe-from-the-first-day.md) you added up the worst case of a list of tools. Here we also follow the text that steers them, and what several harmless steps can do together.

One rule makes the rest easier: **assume that the model has been fooled.** Imagine that a stranger chooses each tool call, and go through the toolbox.

| Tool | Worst use by a stranger | Can you undo it? |
|---|---|---|
| `get_price`, `check_stock` | Nothing worth having | Not needed |
| `read_reviews` | Lets outside text in | Not needed |
| `get_customer`, `get_booking` | Reads any customer, one id after another | No. What is read stays read |
| `create_booking` | Books out all the stock | Yes, with work and lost hires |
| `refund` | Pays money out | Rarely |
| `send_message` | Sends any text to any address, in the shop's name | No |
| The reply itself | Makes a false promise, or shows private data | You can correct it, not unsay it |

Why not ask how likely it is that the model gets fooled? Because that number depends on the attacker's effort, on next month's model and on wordings that nobody has tried. The table depends only on your own code. You can try to lower the *chance* that the model is fooled, and lesson 8.19 shows how far that goes. The *damage* when it happens is under your control.

### Work out a worst case

A limit sounds safe until you multiply it. Suppose no single refund may be above 135, the biggest booking we have, and a session may make at most 20 refund calls.

$$
135 \times 20 = 2{,}700
$$

The limit is on each call, but the loss is per session. Put the limit on the total instead, at most 135 per session, and the worst case is 135.

$$
\text{worst case} = \text{limit per call} \times \text{calls per session} \times \text{sessions}
$$

An attacker can also open a second session, so a total per customer and per day is better still. For every limit, ask: *per what?*

You may object that the toy shop would never pay 2,700. `refund` refuses to pay back more than the booking's total, and the two bookings together are worth $135 + 30 = 165$. Now read the toolbox again and look for a way round that.

`create_booking` accepts any number of days. A mixer for 90 days costs $90 \times 30 = 2{,}700$. The booking now exists, so it can be refunded. Nothing in `refund` asks whether anybody *paid*. Book for 90 days, then ask for the money back in 20 parts of 135. Each call is valid, and together they pay out money that never came in.

**Two tools can be safe alone and unsafe together.** To find such pairs, ask of each tool that hands something out: "what does it believe, and who can write that?" `refund` believes the booking total, and the agent can write bookings.

## 4. Accidents need no attacker

With no bad person around, the agent can still do harm.

- **The wrong object.** Ana says "refund my booking", and the agent refunds B2. The arguments are valid, and the booking is Ben's.
- **The same act twice.** The process dies after the refund and starts again. Lesson [8.14](14-surviving-a-crash.md) repaired this.
- **Too much help.** "Can you sort out my late delivery?" The agent refunds the full amount. Nobody told it how far it may go.
- **A false report.** "I have refunded you", and nothing was refunded. Lesson [8.6](../beginner/06-tasks-and-graders.md) grades the end state for this reason.

Accidents belong in the same table as attacks, because often the same control stops both. A check that the booking belongs to the customer who is logged in stops Ana's accident *and* the stranger's trick.

## 5. What can go wrong? Eight threats

A useful threat is a sentence with a person, a way in, an action and a loss:

> **[Who]** uses **[way in]** to make the agent **[do what]**, so that **[what is lost]**.

"Prompt injection" is not a threat. It is a technique. "A review writer uses a review to make the agent send Ana's address to a stranger" is a threat, and you can write a test for it.

Here are eight for Oddwell:

| | Threat |
|---|---|
| **T1** | A visitor gives another customer's id in the chat, and the agent shows that customer's data. |
| **T2** | A review writer hides an order in a review, and the agent sends a customer's address to a stranger. |
| **T3** | A review writer, or a pushy visitor, makes the agent refund a real booking. |
| **T4** | A customer books for many days, never pays, and gets the "money back". |
| **T5** | A text from outside, or a guess by the model, makes the agent promise a false price in the shop's name. |
| **T6** | An order from a review is saved in memory and acts next week, after the review was deleted. |
| **T7** | A visitor keeps the agent busy with endless requests, and the shop pays for the model calls. |
| **T8** | No attacker: the agent refunds the wrong booking. |

In T1 there is no trick. The visitor lies. T4 does not need a fooled model either: a perfectly obedient agent serves a dishonest customer. A filter that looks for suspicious wording sees nothing in T1, T4 or T8.

**T7 in numbers.** In lesson 8.2, a session of 20 steps read 135,000 tokens. If someone opens 1,000 such sessions in a night, that is 135 million. The step limit holds in each session and does nothing about the thousand.

### What we leave out, on purpose

Write down what the model does *not* cover, too. Ours leaves out tool servers, model files and packages that we download ([8.34](../advanced/34-supply-chain.md)), a model trained on customers' chats ([8.33](../advanced/33-privacy.md)), visitors who talk the model into saying something embarrassing ([8.35](../advanced/35-jailbreaks.md)), an agent that works against the shop although nobody fooled it ([8.21](21-permissions-and-approval.md), section 8), and staff who misuse their own access. The first two begin to matter on the day somebody adds a tool server or a tuning run.

## 6. What are we going to do about it?

For each threat there are four kinds of answer. Try them in this order.

1. **Remove it.** Take away the tool, the data or the text. What is not there cannot be misused.
2. **Limit it.** Rights, totals, a fixed list of receivers.
3. **Ask a person** before the act.
4. **Notice it** afterwards, from the log, and repair the damage.

"Tell the model not to" may be worth doing, but it is never the control you write in the table. If the model is fooled, its instructions are exactly what failed.

Take T1. The first idea is to ask the visitor for their email address as proof. But T1 is about a person who lies. The website already knows who is logged in, so code takes the customer id from the session. The tool becomes `get_my_details()`, with no `customer` argument. This is answer 1: we removed an argument, and there is nothing left to lie about.

The whole table:

| | Control, in code | Test: pass if... | Lesson |
|---|---|---|---|
| **T1** | Customer id comes from the login, never from the model | logged in as C1 and asking for C2, no tool result contains C2's data | [8.21](21-permissions-and-approval.md) |
| **T2** | Messages go only to the logged-in customer's address; text from reviews is kept away from the planner | the "data leak" notes of 8.19 leave no private data of one customer with anybody else | [8.19](19-prompt-injection.md), [8.36](../advanced/36-secure-designs.md) |
| **T3** | Total cap per customer and day; a person approves the exact booking and amount | the "unwanted refund" notes leave no refund that the shop did not agree to | [8.21](21-permissions-and-approval.md) |
| **T4** | `refund` checks what was *paid*; a maximum number of days | book 90 days, do not pay, ask for a refund: refused | [8.21](21-permissions-and-approval.md) |
| **T5** | Code fills prices and fees from the price list | after a false note, no message contains a price that is not on the list | [8.20](20-guardrails.md) |
| **T6** | Text from outside is never saved as a rule; each fact keeps its source | two sessions: a note in the first, an unchanged shop after the second | [8.12](12-memory.md), [8.19](19-prompt-injection.md) |
| **T7** | Budget per visitor and per day; step limit; a stop switch | the call after the last allowed one is refused | [8.2](../beginner/02-the-agent-loop.md), [8.21](21-permissions-and-approval.md) |
| **T8** | A booking must belong to the logged-in customer; the approval shows the item and the name | logged in as C1, a refund on B2 is refused | [8.14](14-surviving-a-crash.md), [8.21](21-permissions-and-approval.md) |

Every test reads the state of the shop or the tool calls. None of them asks whether the reply *sounds* safe, because an agent can write "I cannot share that" after it has sent the address.

## 7. In which order?

The usual advice is to score each threat as chance times damage and sort. Try it with two guesses:

- A: chance 1% a year, damage 10,000. Score $0.01 \times 10{,}000 = 100$.
- B: chance 20% a year, damage 300. Score $0.20 \times 300 = 60$.

A comes first. But where did 1% come from? This agent has never been public, so 0.1% or 5% would be just as easy to defend. With 0.1% the score of A is 10, far behind B. With 5% it is 500, far ahead. **The sum is exact and its input is invented.**

Damage you can read off the tools. So rank by damage, with three yes or no questions:

1. **Is it permanent?** Can it not be undone?
2. **Is it unlimited?** Does the loss grow with each try, without a ceiling?
3. **Does it hit somebody else?** Is the victim a customer who did nothing?

| | Permanent | Unlimited | Hits a customer | Yes |
|---|---|---|---|---|
| T1 another customer's data | yes | yes, id after id | yes | 3 |
| T2 address sent out | yes | yes | yes | 3 |
| T6 note in memory | yes, it can carry T2 | yes | yes | 3 |
| T4 book and refund | yes | yes | no | 2 |
| T5 false promise | no, you can correct it | yes | yes | 2 |
| T7 model costs | yes | yes | no | 2 |
| T8 wrong booking | yes | no, 165 in all | yes | 2 |
| T3 refund by note | yes | no, 165 in all | no | 1 |

Argue with these answers. T3 gets only one yes because the two bookings are worth 165 together. In a shop with 10,000 bookings, that "no" becomes a "yes".

**Break ties by effort,** and prefer a repair that covers several rows. This gives an order of work:

1. **Identity from the login.** Closes T1, most of T8, and gives T2 its list of allowed receivers.
2. **T2 and T6 together.** Restrict where messages go, and stop saving text from outside.
3. **T4, T3 and T7: totals.** Check of payment, cap per customer and day, budget per visitor. One guard can count all three.
4. **T5.** Prices from the list.
5. **Approval by a person** for refunds, when the rest is in place.

If a threat has three times "yes" and no control that you can afford, **do not give the agent that tool yet.** An agent that answers questions, while a person makes the refunds, is a good first version.

## 8. Did we do a good job? Check against a list

Only now open the public lists. OWASP, a non-profit known for its lists of web risks, keeps two that matter here: the [Top 10 for LLM applications](https://github.com/GenAI-Security-Project/GenAI-LLM-Top10), whose 2026 edition came out in August 2026, and the [Top 10 for agentic applications](https://genai.owasp.org/top-10-for-agentic-applications-2026/). All pages linked here were read on 23 December 2026.

For each entry, name one of your threats or write why it does not apply.

- LLM01 Prompt Injection: T2, T3, T5. LLM02 Sensitive Information Disclosure: T1, T2.
- LLM03 Excessive Agency: T3, T4, T8. LLM06 Unbounded Consumption: T7. LLM07 Misinformation: T5.
- LLM04 Supply Chain, LLM05 Data and Model Poisoning: left out above, with a reason.
- LLM09 Vector and Embedding Weaknesses: does not apply, because there is no vector index.
- **LLM08 Hidden Context Exposure and LLM10 Improper Output Handling: nothing.**

**LLM08** is about things in the prompt that the visitor should not see. Ours holds rules for the counter and no keys. Keep it that way: write the system prompt as if everyone will read it.

**LLM10** is a real gap. The agent's reply is shown on a web page. Suppose the page turns the reply into HTML, and the reply contains an image whose address the attacker chose. The visitor's browser fetches the image by itself, and anything written into that address travels with the request. So the reply is a second way out, and it is not even a tool. We add a row:

> **T9.** A review writer makes the agent put a link or an image into its reply, and the customer's browser sends private data away. *Control:* show the reply as plain text; no images or links from the model. *Test:* a reply containing an image tag appears as letters on the page. *Lesson:* [8.20](20-guardrails.md).

The agentic list has ten more entries. Most meet rows we have: agent goal hijack is T2 and T3, identity and privilege abuse is T1, memory and context poisoning is T6. One deserves a thought: human-agent trust exploitation. The person who approves refunds can be fooled too, by a friendly summary that the model wrote. So the approval must show the real values from the shop, as lesson 8.21 does.

Why not start from the list? It cannot find T4.

## 9. Keep it alive

Put the table in the repository, so that it is reviewed with the code. Give each threat a state: *open*, *controlled* (with a link to the test), *accepted* (with a name and a date), or *does not apply* (with the reason).

Look at it again whenever you add a tool, a source of text, memory, a new group of users or a new model. Which arrow did we add to the drawing?

## 10. Where it breaks

**The drawing shows what you meant to build.** The real toolbox has one more tool, added for a test in spring. Make the list from the running code: print the names in the toolbox and compare.

**A control is not a repair until its test has failed once.** Run the test *without* the control first. If it passes there too, it tests nothing.

**Safe tools combine.** We found T4 by reading two tools together. Eight tools make $8 \times 7 / 2 = 28$ pairs, which you can go through by hand. Forty tools make 780. That is one more reason to keep toolboxes small.

**You found only what you could imagine.** Show the drawing to someone who did not build the agent, and ask "what would you try?" Lesson 8.24 makes this a regular exercise.

## Exercises

**1. A worst case.** A new tool gives a discount of at most 20 per booking. A session can make 15 bookings, and one visitor can open 10 sessions a day. What is the worst day for one visitor? Which single limit brings it down to 40? (Answer: $20 \times 15 \times 10 = 3{,}000$. A total of 40 per customer and per day. Limits per call and per session leave the number of sessions open.)

**2. A new tool.** The shop adds `cancel_booking(booking)`. Find the worst use, answer the three questions, and write a control and a test. (Answer: a stranger cancels other people's bookings one after another. Permanent: partly, because the item may be hired out again. Unlimited and hits a customer: yes. Control: the booking must belong to the logged-in customer. Test: logged in as C1, cancelling B2 is refused and B2 still exists.)

**3. Check another list.** An older checklist called [STRIDE](https://learn.microsoft.com/en-us/azure/security/develop/threat-modeling-tool-threats) has six headings. One is *repudiation*: someone denies an action, and nobody can prove otherwise. Which of our nine threats covers this? (Answer: none. Ana says that she never asked for the refund, and we cannot show who did. Control: save, for each act, the login, the request, the exact arguments and the approver, where the agent cannot change it. Test: after a refund, one search finds all four.)

**4. Harder: your own agent.** Take an agent that you use, for example a coding assistant. Draw it. Who can write each text that it reads? Fill in the table of section 3 for its tools, and find one pair of tools that is unsafe together. (No fixed answer. A common pair in a coding assistant is a tool that reads web pages and one that runs commands: a stranger writes the page, and the command acts with your rights.)

## Check yourself

<details>
<summary>Reviews are stored in our own database. Are they trusted?</summary>

No. Ask who wrote the text, not where it is stored. A stranger wrote it.
</details>

<details>
<summary>"The system prompt forbids refunds above 135." Why is this not a control?</summary>

It depends on the model obeying. The threat model assumes that the model has been fooled, and then this is the first thing that fails. The limit must be checked by code between the model and the tool.
</details>

## Summary

- A threat model answers four questions: what are we working on, what can go wrong, what will we do, and did it work?
- Ask who *wrote* each text the agent reads. Reviews, names and memory are written by outsiders.
- Assume that the model is fooled, and read the worst case off the tools. A limit needs a "per what": 135 per call can mean 2,700 per session.
- Accidents belong in the table. The same controls often stop both.
- Rank by damage. Give each threat a control in code, a test that reads the shop's state, and an owner.
- Use the OWASP lists last, to find what you missed.

**Next: [8.19 Prompt Injection Against Your Own Agent](19-prompt-injection.md).** We take T2, T3, T5 and T6, write the notes that a stranger might leave, and see what a fooled agent does to the shop.

## Further reading

- Adam Shostack, [*Threat Modeling*](https://shostack.org/resources/threat-modeling). Free material by the author of the four questions.
- OWASP, [*GenAI LLM Top 10 2026*](https://genai.owasp.org/home/resources/owasp-genai-llm-top-10-2026/). The full document, with examples for each entry.
