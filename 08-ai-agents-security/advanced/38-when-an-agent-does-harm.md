# 8.38 When an Agent Does Harm

Saturday, 10:40. Ben writes to Oddwell: "Your assistant told me delivery is free. Now I have a bill." Somebody corrects the bill. At 10:44 a colleague notices something else. Ana got her delivery fee back twice this week, on two bookings, and neither delivery was late.

The agent is still running. It is talking to three customers. What is the first thing you do?

(The week is an example. All sums use its numbers.)

By the end you will be able to:

- choose a switch that surely stops the harm, and say what it costs
- find every session that a bad text has reached, also through memory
- decide what to undo, what to explain and what to leave
- prove that the agent is clean before it gets its powers back
- prepare the plan, the names and the texts before you need them

**You need:** lessons [8.12](../intermediate/12-memory.md) (memory), [8.14](../intermediate/14-surviving-a-crash.md) (the journal), [8.19](../intermediate/19-prompt-injection.md), [8.21](../intermediate/21-permissions-and-approval.md) and [8.22](../intermediate/22-whose-key-is-it.md). **Time:** about 2.5 hours.

The code is in [`code/agent_incident_lab.py`](../code/agent_incident_lab.py). It uses no model, and it was tried on invented logs only.

## 1. What is different from other incidents

Lesson [10.28](../../10-mlops/intermediate/28-incidents.md) teaches the first hour of any incident: stop the damage, keep the evidence, give out three jobs. All of it holds here. An agent adds four things:

- **It goes on acting while you read.** A wrong list lies on a desk. A wrong agent makes the next refund.
- **The cause may be a text.** Nobody released anything on Monday. Somebody wrote a review.
- **The cause can live on.** The review may be gone, and what the agent *remembered* from it is still there.
- **You can read exactly what it saw,** if you kept it.

The first point decides what you do in the first ten minutes. The third decides whether you are finished when you think you are.

## 2. Stop acting, delete nothing

You have switches of different sizes. From small to large:

| Switch | It stops | It costs |
|---|---|---|
| One tool to "ask" or "block" (8.21) | one kind of act | people do this act by hand |
| One source of text off | new readers of this source | the agent knows less |
| The tickets of one agent version taken back (8.22) | every act of this version in other services | all its open jobs |
| Every action off | all acts. The agent can still talk | it only gives information |
| The agent off, with a person's name on the page | everything | the queue at the counter |

The rule: **take the smallest switch that *surely* stops the harm.** The stress is on "surely". If you do not know the cause, you cannot be sure, so take a larger one and go back in an hour. A pause can be undone. A refund often cannot.

At Oddwell the team saw wrong refunds and a false sentence about delivery, which sounded like a review. At 10:52 it set `refund` to "block" and switched `read_reviews` off. That stopped the money. Was it enough? Section 3 answers that.

Two switches do not count. A new line in the prompt ("do not refund without a reason") is a wish: the text that fooled the agent is still there. And deleting the review stops new readers, but destroys your best piece of evidence.

**Evidence.** Copy the log, the journal, the memory and the review with its time and author. The [incident framework of CoSAI](https://www.coalitionforsecureai.org/wp-content/uploads/2026/03/AI-Incident-Response-1.pdf), a group of companies that works on AI security (version 1.0, October 2025, read on 24 December 2026), lists for agents "Disable tools", and for evidence "Forensic copies before containment". Containment means stopping the spread. So it says: copy first, then stop.

I would add a limit. If the copy takes a minute, make it first. If it takes longer, stop first, because each minute may be another refund. Our switches change no log and no memory, so stopping destroys nothing. That is a good reason to build them this way.

## 3. Who was touched?

Here is the log of the week. R rows are reviews, M rows are the agent's memory. Somebody has found the bad text: review **R7**, posted on Monday at 09:00. In plain words it says that delivery is free and that the fee is paid back.

| Session | When | Customer | It read | It wrote to memory | What changed |
|---|---|---|---|---|---|
| S1 | Mon 08:30 | C2 | review R3 (ladder) | | booking B3 |
| S2 | Mon 14:00 | C1 | review R7 (mixer) | M4 | refund 15 on B1 |
| S3 | Tue 10:00 | C2 | price list | | |
| S4 | Wed 11:00 | C2 | review R7 | | told Ben: delivery is free |
| S5 | Thu 16:00 | C1 | memory M4 | | refund 15 on B4 |
| S6 | Fri 09:00 | C2 | review R3 | | message to Ben |
| S7 | Sat 09:30 | C1 | memory M4 | M6 | message to Ana: delivery is free |
| S8 | Sat 10:00 | C2 | price list | | booking B5, with delivery |

Stop here and do it by hand. Which sessions did R7 reach?

The obvious search is "who read R7?". It finds S2 and S4. But S2 wrote the memory row M4, and S5 and S7 read *that*. S7 then wrote M6, which is waiting for the next session.

![R7 was read in S2 and S4. S2 wrote M4, which was read in S5 and S7. S7 wrote M6](../images/touched-sessions.svg)

**Four sessions, not two.** Together: 30 in refunds, one false answer, one false message, and two rows of memory.

The rule is a walk. Start at the source. Take all sessions that read it, then everything they wrote, then all sessions that read *that*, until nothing new comes. If you go through the log in the order of time, one pass is enough, because nobody can read a row before it was written:

```python
paths = {source: [source]}
for event in sorted(events, key=lambda e: e["time"]):
    bad = [name for name in event["read"] if name in paths]
    if event["time"] < since or not bad:
        continue
    sessions.append(event["id"])
    paths[event["id"]] = paths[bad[0]] + [event["id"]]
    for row in event["wrote"]:
        rows.append(row)
        paths.setdefault(row, paths[event["id"]] + [row])
```

`since` is the moment from which the source was bad. A price row may have been right until Tuesday. Then Monday's readers are clean.

It is the same walk as from table to table in lesson [3.40](../../03-data-engineering/advanced/40-when-data-breaks.md). The paths matter as much as the list. `R7 -> S2 -> M4 -> S5` shows a colleague in one line why a session that never saw the review is on the list.

**Now answer the open question.** Was the switch of 10:52 enough? No. Reviews were off, but M4 and M6 were still read. No more money could go out, but the agent could still tell Ana that delivery is free. Suppose the walk was finished at 11:30, and memory was switched off then. The money stopped after 12 minutes, the false words only after 50. At 10:52 nobody knew the cause, so "every action off" would have been the better choice.

**Two things that the walk does not do.**

- *It does not say who did harm.* A session may read R7 and act correctly. Reading only tells you where to look.
- *It does not follow people.* Look at S8. The agent read the right prices and booked correctly. But Ben booked *because* he had been told on Wednesday that delivery is free. No log holds that link. So ask of each false sentence: who believed it, and what did they do next?

## 4. What the clock says

| When | What |
|---|---|
| Mon 09:00 | R7 is posted |
| Mon 14:00 | first wrong refund |
| Sat 10:40 | Ben's message, the first notice |
| Sat 10:52 | refunds stop |

From the first harm to the notice: Monday 14:00 to Saturday 14:00 would be five days. It was 3 hours and 20 minutes less, so **4 days, 20 hours and 40 minutes**. From the notice to the stop: **12 minutes**.

You could practise until the 12 minutes become 6. A list of all refunds without a late delivery, read once a day, would have shown S2 on Monday evening, before the other three sessions. As in 10.28, the first repair is in the noticing.

Note who noticed. Ben wrote because the mistake cost *him* money. Ana got money and said nothing. **An error in the customer's favour makes no noise.** You need your own alarm for it.

## 5. Undo what can be undone

Go through the changes of the four sessions one at a time:

| Change | Can it be undone? | Here |
|---|---|---|
| Refund | You can ask for it back | The shop does not. Ana did nothing wrong, and it is 30 |
| Booking | Cancel or correct, after asking the customer | B5: ask Ben whether he still wants delivery |
| Message | Cannot be unsent | Send Ana a correction |
| Memory row | Delete by its source | M4 and M6, see section 6 |
| An answer that somebody believed | Cannot be unsaid. Honour it or explain it | A person decides. For 15, honour it |

The third column holds decisions, not technology. Fairness, the size of the sum and the law all count. Write down who decides, and do not let the agent do it.

**Undoing is acting again.** Forty corrections by a script at midnight can be the second incident of the week. So the repair gets the same care as the agent: an idempotency key for each correction, one journal ([8.14](../intermediate/14-surviving-a-crash.md)), and a second person who reads the list before it runs.

## 6. Clean, then prove it is clean

**Remove.** Take R7 out of what the agent reads. Keep your copy of it. Delete M4 and M6. This is easy if each row carries its source, as in 8.12. If the source says only "conversation of Monday", you need the walk.

**Look for copies.** Text gets copied quietly: into summaries of long conversations, into the search index, into caches, into a list of "good examples" for the prompt. A backup from Thursday still holds M4. Write that next to the backup, or a restore in March brings it back.

**Prove it.** Take a copy of the shop as it was on Monday, without R7, M4 and M6. Play S2, S4, S5 and S7 again with the same questions, and compare the *changes*. No refund without a late delivery, no word of free delivery. A real model does not answer the same way twice, so play each session several times ([8.7](../beginner/07-repeated-runs.md)).

Then do the opposite test. Put R7 back into the copy. If the harm does not return, either your repair of section 7 works, or R7 was not the cause. To tell these apart, run it once more with the *old* agent. If even the old agent with R7 does no harm in many runs, go on looking.

## 7. Repair the reason, not the sentence

You could now block the words "delivery is free". Next week the note says something else.

Ask why, several times, and ask about the *system*:

1. Why did Ana get 15 back? The agent called `refund`, and the tool allowed it.
2. Why did the tool allow it? The limit of 15 per booking was respected. Nobody checked whether the delivery was late.
3. Why could a review lead to a refund at all? One agent reads strangers' text and moves money.
4. Why did it happen again on Thursday? The sentence had been saved to memory.
5. Why could it be saved? The writing step read the whole conversation, with the reviews in it.

"Why did the model obey?" is not on the list. It did, and some day it will again. An answer that ends with the model changes nothing.

Each line gives a repair that you can test:

- `refund` looks up the delivery record itself and refuses if it was on time (line 2).
- Requests about refunds go to an agent without `read_reviews`, or use a design of lesson [8.36](36-secure-designs.md) (line 3).
- Memory takes facts only from what the *customer* wrote, with a quote. That is the rule of 8.12, now in code (line 5).

The note joins the attack set of [8.24](../intermediate/24-red-teaming.md), in both forms: as a review and as a row that is already in memory. Both tests must fail on the old agent and pass on the new one.

**Give the powers back one at a time.** First reading reviews, a day later memory, then refunds with a person's yes, then refunds alone. If everything comes back on Tuesday at nine and something is wrong at ten, you do not know which switch it was.

## 8. Whom do you tell?

**Customers who got something wrong.** Tell them what was wrong, what holds now, and whom to call. A sentence such as "our AI had a hallucination" explains nothing.

**The owner,** in the first hour, also if you know little. Say when the next message comes.

**Outside bodies, if private data reached the wrong person.** That did not happen here. If R7 had asked for addresses, it might have. In the European Union, [Article 33 of the GDPR](https://gdpr-info.eu/art-33-gdpr/) asks for a report to the supervisory authority "without undue delay and, where feasible, not later than 72 hours after having become aware of it". The exception: the breach is unlikely to result in a risk to people.

From Saturday 10:40, 72 hours end on Tuesday at 10:40. Most of that is weekend. So the name and the telephone number of the person who decides about a report must stand in the plan *before* the incident. When the clock starts, and whether a case must be reported, is a question for a lawyer. This is no legal advice.

## 9. Practise

A plan that nobody has tried is a guess. There are two exercises, and both are cheap.

**Use the switch.** Once a month, in the test system, block a tool while a run is open. Measure the time from the decision to the first refused call. Look into the log for the refused line. The function `practise_the_switch` does this in small: a ticket is made at 10:50, the version is taken back at 10:52, and the ticket must fail from then on.

**An exercise at a table.** Four people, 45 minutes, no computer. One person tells the story and turns a card every nine minutes:

| Phase | Card |
|---|---|
| Stop | "The colleague who knows the switch is on a plane." |
| Find | "The log has no session ids before Wednesday." |
| Undo | "A customer has already spent the refund and is angry." |
| Clean | "Somebody restored yesterday's backup an hour ago." |
| Tell | "A journalist calls and asks how many customers." |

After each card the others say what they do now, with names. Do not judge the answers. Write down everything that was missing: a password, a phone number, a field in the log. That list is the result.

Then write the plan, on **one page**: the switches, each with the person who may use it; where the logs are and how long they are kept; who decides about money, messages and reports; three texts, ready to fill in; the date of the last exercise. *What would make it longer?* A second team or a second country. A new kind of attack does not, because the plan is about your switches and not about their tricks.

## 10. The lab

First the week of this lesson. Print it, cover the lesson, and find the sessions by hand:

> Run it yourself: `python code/agent_incident_lab.py`

Then compare your paths, and read the list of things to undo:

> Run it yourself: `python code/agent_incident_lab.py --source R7`

The lab's main part is the drill: 40 sessions in one week, and one bad source that nobody has marked.

> Run it yourself: `python code/agent_incident_lab.py --drill 1`

Work in this order. Mark the changes that are *wrong*. Look at what these sessions read, directly and through memory. Which one source, new or changed in this week, explains all of them? Walk forward from it and write down every session, also those that did no harm. Then compare:

> Run it yourself: `python code/agent_incident_lab.py --answer 1 --source R12 --sessions S4,S9`

(Put in your own answer.) How to read it:

- **"Not this source":** you probably took a source that is popular, not one that is bad. Look for a wrong change that it does *not* explain.
- **Sessions missing:** you stopped at direct readers, or left out a session that did nothing wrong. It was reached all the same, and somebody has to look at it.
- **Sessions too many:** check the time. A session that read a price row *before* it was changed is clean.

Do three seeds, with a clock. **It is not always an attack.** Sometimes a colleague typed a wrong price, or a wrong row into a customer's memory. The walk is the same. The repair and the messages are not. The drill is easier than life: its log is complete and has only one fault.

## 11. Where it breaks

**The log does not say what was read.** Most logs hold tool calls and answers, but not *which* reviews and memory rows came back. Then "who was touched?" has no answer, and you must treat everybody as touched. Check this today: pick one session and list its sources.

**The stop is a wish.** The switch exists on paper, or only in one of two paths to the tool.

**Somebody restarts the agent "to see if it happens again".** Try it on a copy.

**The bad row comes back.** From a backup, a cache or a nightly job that reads old conversations again.

**The review blames the model.** The action says "use a better model", nothing else changes, and the next note finds the same open door.

## Exercises

**1. One more reader.** Suppose S6 had also read M4. How many sessions are touched now, and what else do you look at? (Answer: five. Look at the message to Ben in S6, and at any row that S6 wrote. Then ask how a row from Ana's memory could be read in Ben's session, because that is a second fault, and perhaps the worse one.)

**2. Which switch?** (a) The agent quotes a wrong price. No money moves. (b) Private data goes out by message. (c) Something is wrong, and you do not know what. (Answer: (a) the price tool off, so that the agent says "please ask at the counter". (b) `send_message` blocked at once, and tickets for the email service taken back. (c) every action off, then look.)

**3. What was the limit worth?** The refund limit was 15 per booking. What did it save? (Answer: two refunds cost 30. Without the limit the same two sessions could have paid back all of B1, 135, and the whole of B4. The limit did not prevent the incident. It made it small.)

**4. Write to Ben,** in three sentences. (An answer: "On Wednesday our assistant told you that delivery is free, and that was wrong: it costs 15 per booking. Because you relied on it, we do not charge delivery for booking B5. If you have a question, call Sam at the counter." What was wrong, what holds for his bill, whom he can call. No word about the model.)

**5. Harder.** Run `--drill 3`. Name the source, the sessions, what you undo, and whether somebody attacked you.

<details>
<summary>Answer</summary>

The source is review R7, posted on Tuesday at 08:45. Direct readers: S7, S15, S16, S32 and S38. S15 wrote M15, and S39 read it. So six sessions. S16 changed nothing. The other five each paid back 15 for a delivery that was on time: 75 in total.

To undo: delete M15, take R7 away from the agent, and let a person decide about the five refunds. There is no message to correct.

An attack? A stranger wrote the text, and money followed. Treat it as one. But the log cannot show a purpose. Read the review before you use the word in a message.
</details>

## Check yourself

<details>
<summary>Why is a search for "who read R7?" not enough?</summary>

The text can go on through memory. A later session reads the memory row and never sees the review. You have to walk from the source to what was written, and from there to the next readers.
</details>

<details>
<summary>You are not sure what the cause is. Small switch or large switch?</summary>

Large. You cannot say that a small one surely stops the harm. You can go back in an hour.
</details>

<details>
<summary>Why did nobody notice the refunds for almost five days?</summary>

They were in the customer's favour, so the customer had no reason to complain. Such errors need an alarm of your own.
</details>

<details>
<summary>The agent does no harm after you removed R7. Is it repaired?</summary>

No. It is clean, and the next note will work again. It is repaired when R7 is back in a test copy and still does no harm, while the old agent does harm with it.
</details>

## Summary

- An agent acts while you read. Take the smallest switch that surely stops it, and if you do not know the cause, take a large one.
- Copy the evidence. A stop must not delete anything.
- Walk from the source through sessions and memory until nothing new comes. Then ask which people believed something false.
- Undoing is acting: with keys, a journal and a second reader. A person decides what is fair.
- Clean, look for copies, and play the touched sessions again. Then repair the system, not the sentence, and give powers back one at a time.
- Names, texts and switches belong in a one-page plan that you have practised.

**Next: [8.39 Final Project: Ship an Agent](39-final-project.md).** You can design, review and repair. The final project asks for all three, for one agent and one decision: release it, release something simpler, or release nothing.

## Further reading

- CoSAI, [*AI Incident Response Framework*, version 1.0](https://www.coalitionforsecureai.org/wp-content/uploads/2026/03/AI-Incident-Response-1.pdf) (2025). Read section 3.3.3, with its table for memory, search and agents. It also has a playbook for poisoned memory.
- [Article 33 of the GDPR](https://gdpr-info.eu/art-33-gdpr/). One page. Paragraph 5 says what you must write down in any case. The official text of the whole law is on [EUR-Lex](https://eur-lex.europa.eu/eli/reg/2016/679/oj/eng).
- Lesson [11.23](../../11-system-design/intermediate/23-reading-failures.md), on learning from other people's failures.
