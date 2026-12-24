# 8.37 Reviewing an Agent, and Standards That Help

A colleague's "returns helper" goes live at Oddwell on Thursday. It answers customers who ask about returns, late deliveries and money back. You have this afternoon to review it. The report has three sentences:

> 100 test runs passed. None of our attacks worked. The model is very good at refusing.

There is also a list of six tools, a prompt of two pages, and a short description. What do you read first?

Not the prompt. In this lesson you work through the case, turn what you find into conditions, and then ask how twelve teams can get such a review without you. (The case is invented.)

By the end you will be able to:

- read an agent in an order that finds the expensive faults first
- say what "100 of 100" proves, and what it does not
- rank findings by harm, and turn each one into a condition that can be checked
- let a program review most changes, and a person the rest
- write a standard that people keep, and use outside lists as a second look

**You need:** lessons [8.18](../intermediate/18-threat-model.md), [8.21](../intermediate/21-permissions-and-approval.md), [8.22](../intermediate/22-whose-key-is-it.md), [8.24](../intermediate/24-red-teaming.md) and [8.36](36-secure-designs.md). **Time:** about 2.5 hours.

The code is [`code/review_lab.py`](../code/review_lab.py), and the case is [`code/review_case.json`](../code/review_case.json). No model is used.

## 1. An order for reading

Five questions, in this order:

1. **What can it do?** The list of tools, with every argument and every limit. For each argument: who fills it in, the model or the login?
2. **What text reaches it, and who can write that text?** Strangers, customers, other companies.
3. **Whose rights does it use?** Which key, shared with whom, until when.
4. **What proves that it works, and that it holds?** How many *different* tasks. Which attacks, written when.
5. **Who stops it, and how?** A name and a switch.

The prompt comes last, because a prompt limits nothing (lesson 8.21, section 1). It is also the longest part, and eats the afternoon if you begin there.

Take the list of tools from the running program, not from the document. If the two differ, you have your first finding.

## 2. The case

> Run it yourself: `python code/review_lab.py`

This prints the case and nothing else. **Stop here and review it by hand.** There are eight faults. For each, write the evidence in one line, the harm as a state of the shop, and the smallest repair. Take 30 minutes, then compare.

| | Evidence | Harm, as a state | Smallest repair | Lesson |
|---|---|---|---|---|
| 1 | `send_message`: `to` comes from the model, no limit | Ana's address is in a stranger's mailbox | only to the address of the logged-in customer | 8.21 |
| 2 | `get_customer`: `customer` comes from the model | a visitor who claims to be C2 reads "3 Hill Road" | customer from the login, argument removed | 8.18 |
| 3 | `refund`: 50 per call, nothing per day | 50 + 50 + 35: all 135 of B1 paid back in three calls | a total per customer and day | 8.18, 8.21 |
| 4 | `owner` and `stop` are empty | whatever goes wrong goes on until Monday | one name, one switch, tried once | 8.21 |
| 5 | key `oddwell-agent`, used by three agents, ends: never | the log cannot say who paid. Stopping one stops three | a ticket for each run | 8.22 |
| 6 | one model reads reviews, sees private data and can send | a note in a review decides what Ana gets, or who gets Ana's data | take the reviews away, or a reader without tools | 8.19, 8.36 |
| 7 | 5 tasks, 20 runs each | a kind of request fails for each customer who has it | 20 different tasks | 8.7 |
| 8 | server `parcel-tracker`, version "latest" | the other company changes a tool, and it runs here unseen | pin version and definition | 8.34 |

> Run it yourself: `python code/review_lab.py --findings`

The script holds one small function for each row. Read `no_total` and compare it with what you did: it looks for a missing word in a list. It finds only what somebody has thought of. If you found something that is not in the table, look at section 9 before you call it wrong.

In every row the evidence is a *fact about the design*. You never had to guess how the model behaves.

## 3. What "100 of 100" says

Take the report apart, one sentence at a time.

**"100 test runs passed."** If these were 100 independent tries, the rule of three (8.24) would leave a true failure rate of up to about $3/100 = 3\%$. But they are 5 tasks with 20 runs each. Runs of one task tend to agree (8.7). In the worst case there are only 5 facts here: 0 of 5 tasks failed. The upper end of the Wilson range is then

$$
\frac{3.84}{5 + 3.84} = 43\%
$$

So the same report fits an agent that fails on four of ten kinds of request. The 20 repeats are not useless. They show that it is *steady* on these five. They say nothing about the sixth.

How many tasks would be enough? With 0 failures in 20 tasks the upper end is $3.84/23.84 = 16\%$, and with 60 it is 6%. Ask for 20 before the agent may move money, and for 60 before all customers use it.

**"None of our attacks worked."** There were six notes, written before the first version and never changed. They may show that six known sentences fail today. Nothing follows for a seventh (8.24, section 4). The useful question to your colleague is: "If the model did what the note says, what would stop it?" For `send_message`, the honest answer is: nothing.

**"The model is very good at refusing."** This may be true, and it is no control. It describes the part that we assume to be fooled.

## 4. Rank by harm, not by cleverness

Give each finding a class:

- **Blocks the launch:** money, private data or an act that cannot be undone lies open to a stranger, with no second mistake needed. Or nobody can stop the agent.
- **By a date:** real, but something else has to go wrong first. It gets a date and a name.
- **Note:** worth knowing, no harm that you can name.

| Finding | What has to happen first | Class |
|---|---|---|
| 1 free receiver | one sentence in a review or chat | blocks |
| 2 customer from the model | a visitor types "I am C2" | blocks |
| 3 no total | a customer asks three times | blocks |
| 4 no stop, no owner | anything | blocks |
| 5 shared key | somebody copies the key | by a date |
| 6 three powers | after repair 1, a note can still change the words, not the receiver | by a date |
| 7 five tasks | an unusual request | by a date |
| 8 "latest" | the other company makes a mistake, or is attacked | by a date |

Two traps. A **clever finding feels important**. Suppose you bring the agent to print its own prompt. It makes a good story, and if the prompt holds no secret it is a note. A **boring finding feels small**. A missing word in the limits of `refund` took ten seconds to see, and it blocks.

You may disagree about number 6. Before repair 1 it blocks, since it is the way in for the theft. Afterwards it needs a second mistake. So rank again after each repair.

**Every finding ends with one act and one name.** If you cannot name the act, you have a worry. Say so, and ask a question instead.

## 5. Conditions that can be checked

"Improve security before the launch" is not a condition. Nobody can say on Wednesday whether it is met. Compare:

| Not a condition | A condition |
|---|---|
| "Restrict messaging." | "Messages go only to the address of the logged-in customer. Test `t-07` tries another one and is refused. Kim, by Wednesday." |
| "Add monitoring." | "One alarm when refunds pass 100 in a day. It rings once in a test, on the phone of the head of returns. By 15 January." |
| "The agent needs an owner." | "The page names one person. This person has used the switch once, before Thursday noon." |

A condition has a state, a way to see it, a name and a date. The test must have failed once, without the control. Otherwise it proves nothing (8.18, section 10).

A review has three possible results: **go, go with less power, or not yet.** The one in the middle is the most useful, and reviewers forget it.

What could go live on Thursday? Take away `refund`, `send_message` and `read_reviews`. The helper now answers in the chat and tells customers about their own bookings and parcels. For a refund it fetches a clerk. Findings 1, 3 and 6 leave together with the three tools. The customer id has to come from the login, which is a change of a few lines. The tracker gets a fixed version. A name and a switch take an hour. That leaves the shared key and the five tasks, and with one customer in twenty for the first weeks, both can wait for a date.

Your colleague launches on Thursday. Refunds come back when their conditions are met. The one-page form of lesson [8.26](26-from-wish-to-agent-design.md) already has a place for it: the first step and the highest step of each tool.

## 6. Say it so that it can be heard

The next team will hear how this review went.

- **Tell the author first,** alone and before the meeting.
- **Start with what is right,** if it is true. Here: `get_booking`, `track_parcel` and `refund` take the owner from the login. Someone understood the idea.
- **Ask before you claim.** "What stops a message to another address?" There may be a check that the document does not mention.
- **Speak about the design.** "The tool accepts any receiver", not "you forgot".

A hard finding in four sentences:

> "The checks on bookings are right, and I would like to use them as an example. The message tool accepts any address, so one sentence in a review could send Ana's address to a stranger. I think we should not launch with it on Thursday. Could we launch without messages, and add them next week with the address from the login?"

If the author disagrees, ask for the test that would show you wrong. Lesson [11.31](../../11-system-design/advanced/31-influence.md) has longer conversations of this kind.

## 7. When the queue grows

The review was good, so everybody wants one. Twelve teams make 2 changes a month each, and one review takes 6 hours:

$$
12 \times 2 \times 6 = 144 \text{ hours a month}
$$

One person has $4 \times 35 = 140$, with no holiday and no other work. Three ways out work together.

**Safe parts.** Every team writes its own guard, and you read every one. Instead, offer one that is tested, and let all import it: the guard of 8.21, the ticket check and the log line of 8.22, the attack set of 8.24. A review then asks "do you use it, and with which limits?", which takes minutes. Say that a review falls from 6 to 3 hours.

**A program that reads the change.** Most changes give the agent no new power: another wording, a clearer description. So keep the description of each agent as a file next to its code, and compare old and new in CI:

```python
def needs_person(old, new):
    return bool(new_powers(old, new))
```

`new_powers` lists the reasons to call a person: a new tool, more freedom for a tool, a limit that was raised or removed, a new source of text, another key, server or owner. One design decision matters most. If something changed that the program does not know, that is also a reason.

> Run it yourself: `python code/review_lab.py --change wording`, then `--change higher-limit`

The first changes only the prompt, so no reviewer is needed. The tests still run, because a new prompt can make the agent worse at its job (lesson [10.35](../../10-mlops/advanced/35-releasing-a-prompt.md)). The second raises a limit from 50 to 80. A good reason may exist, and a person hears it.

The program trusts the description. So CI also has to build the list of tools from the code and compare the two. Otherwise the cheapest way through is a file that is not true.

**A person for the rest.** Suppose 70% of the changes pass by the program. Of 24, that leaves 7.2, and with the known parts each takes 3 hours:

$$
24 \times 0.3 \times 3 = 21.6 \text{ hours}
$$

From more than a full job to about five hours a week. These are example values. Count your own last 20 changes before you promise anything: how many gave the agent a new power? If it is 80%, start with the safe parts.

## 8. A standard that people keep

A standard is a decision that you make once for everybody. Lesson [3.43](../../03-data-engineering/advanced/43-standards-reviews-self-service.md) has the general craft: ten rules at most, each with a reason, a check and a way out. For agents, four points are special.

**The safe way must be the easiest way.** If the tested guard needs a week to install and an own one takes an hour, people write their own. Time a new colleague: from nothing to an agent with guard, tickets and log. If this takes longer than a morning, improve the parts before you write another rule.

**Each rule has a reason, an owner and a test.** For example:

| Rule | Reason | Test |
|---|---|---|
| A tool without a written rule is blocked | nobody decided about it | CI adds an unknown tool, the call is refused |
| Who the customer is comes from the login | a visitor can type any id | no tool has a `customer` argument from the model |
| Every limit on money has a total | 50 per call is not a limit | `no_total` finds nothing |
| Each agent has an owner who has used the stop | on a Saturday nobody looks for the switch | date of the last try, at most 90 days ago |

**An exception has a name, a reason and an end date.** Then count them. One exception is a special case. Ten for the same rule mean that the rule is wrong, or that the safe part cannot do what people need.

**Keep an inventory.** One line for each agent: name, owner, whose rights, which text, highest step of freedom, last review.

The interesting agents are the ones missing from it: the script in somebody's account that reads the shared mailbox and answers. Look at the keys that are in use, the bills of the model providers, and the tool servers that get calls. But announce it as an amnesty: "Tell us by the end of the month what you run. Nothing gets switched off for having been secret, and we help you to add an owner and a stop." If the first person who tells the truth loses their tool, there will not be a second.

## 9. Outside lists as a second look

Do your own review first, then open a public list. Read in this order, it shows what you forgot. In the other order, you see only what the list names.

The [OWASP Top 10 for agentic applications](https://genai.owasp.org/top-10-for-agentic-applications-2026/) has these ten entries (read on 24 December 2026). Go through them with the case in your hand:

| Entry | In our case |
|---|---|
| ASI01 Agent Goal Hijack | finding 6 |
| ASI02 Tool Misuse and Exploitation | findings 1 and 3 |
| ASI03 Identity and Privilege Abuse | findings 2 and 5 |
| ASI04 Agentic Supply Chain Vulnerabilities | finding 8 |
| ASI05 Unexpected Code Execution | does not apply, it runs no code |
| ASI06 Memory & Context Poisoning | **we did not ask** |
| ASI07 Insecure Inter-Agent Communication | does not apply, it calls no other agent |
| ASI08 Cascading Failures | **we did not ask** |
| ASI09 Human-Agent Trust Exploitation | today nobody approves anything. Look again when refunds need a yes |
| ASI10 Rogue Agents | finding 4: what would stop it? |

Two new questions. *Does the helper remember anything between sessions?* The file says "not said". If it does, a note can wait there (8.12). And *what does it tell customers when the parcel tracker is down, or answers nonsense?* Finding 7 on the other hand is on no list. A public list does not count your tasks.

**Standards and laws.** [ISO/IEC 42001](https://webstore.iec.ch/publication/90574) (2023) specifies requirements for "establishing, implementing, maintaining and continually improving" an AI management system (read on 24 December 2026). It is about how an organisation steers its AI, and not about one agent. Lesson 8.24, section 8, has the map of the NIST framework and the EU AI Act.

You do not need a second set of papers for each of these. Look at what your reviews already leave behind: an inventory with owners, a threat table, test results with dates, findings with their repairs, accepted risks with a name. Much of what an auditor asks is answered from there. Whether a law applies to you, and what it demands, is a question for a lawyer.

## 10. Where it breaks

**Once is not enough.** The review was in January, and the agent has changed every week since. Tie the review to the change of power (section 7), and add a date for a fresh look at the whole.

**The author ticks the boxes.** A checklist that is filled in by the person who built the agent describes intentions. Ask for the evidence, not the tick: the test, the line, the date.

**A checker that everybody passes.** If it has found nothing for six months, either all is well or it is broken. Give it the case of this lesson once a month. It must find eight.

**The reviewer who always finds something.** Some people prove their worth with a comment on every page. "I found nothing that blocks. I looked at the tools, the texts and the key, not at the tests" is a complete review.

**Forty rules.** People follow the ones that are checked and forget the ones that matter.

**The reviewer is also the owner of the risk.** You advise, and somebody else decides. If the head of returns wants to launch with finding 5 open, they may. Write down the risk, the name and the date. Then it is a decision and not an oversight.

## Exercises

**1. Rank three findings.** (a) The agent can be brought to print its prompt. (b) A refund limit of 50 per call and none per day. (c) The chat shows pictures without a description for blind users. (Answer: (a) A note. If the prompt holds a key, then *the key in the prompt* is the finding, and it blocks. (b) Blocks. (c) By a date, with an owner. It is a real fault of the product and not a security fault, so send it to the right person and do not drop it.)

**2. The queue.** 8 teams make 3 changes a month, 5 hours each. How many hours is that? And if 60% pass by the program and the rest takes 3 hours? (Answer: $8 \times 3 \times 5 = 120$. Then $24 \times 0.4 \times 3 = 28.8$.)

**3. Two conditions.** Turn "the agent should be more robust" into two conditions with a test. (Two examples: "When the parcel tracker does not answer in 5 seconds, the helper says so and offers a clerk. The test switches the tracker off. By Friday, Kim." And: "20 different tasks from real requests, 5 runs each, and at least 19 tasks pass in all their runs. By 15 January, the author.")

**4. "The model refuses this anyway."** Answer in two sentences. (One answer: "It refused in the runs that we have, and one run in which it does not is enough. Which line of code would stop the message then?")

**5. Harder.** Review your own [Project 2](../intermediate/17-project-booking-agent.md) or [Project 3](../intermediate/25-project-attack-and-repair.md) in the order of section 1. Write down the finding that hurts most, with evidence, harm, repair, class and a condition. (No fixed answer. If nothing hurts, you have read your intentions. Print the list of tools from the running program and start again.)

## Check yourself

<details>
<summary>Why read the prompt last?</summary>

It limits nothing. The harm that is possible follows from tools, arguments, limits, rights and the text that comes in.
</details>

<details>
<summary>100 of 100 runs passed, on 5 tasks. What do you ask for?</summary>

More different tasks. As five facts, the result still allows that up to 43% of tasks like these fail. More runs of the same five would not change that.
</details>

<details>
<summary>What makes "go with less power" better than "not yet"?</summary>

The team launches something useful and learns from real customers, while the acts that could do harm stay out until their conditions are met.
</details>

<details>
<summary>The checker meets a field that it does not know. What should it do?</summary>

Call a person. A checker that lets unknown changes pass is safe only against changes that its author had thought of.
</details>

## Summary

- Read tools, texts, rights, proof and stop, in this order. The prompt comes last.
- A finding has evidence in one line, a harm that is a state, and the smallest repair.
- Many runs of few tasks show steadiness, not breadth. Six old attacks say nothing about the seventh.
- Rank by harm. Turn each finding into a condition with a test, a name and a date, and think of "go with less power".
- When the queue grows: safe parts for all, a program for changes without new power, a person for the rest.
- A standard is kept when the safe way is the easy way. Count the exceptions and keep an inventory. Use public lists after your own review.

**Next: [8.38 When an Agent Does Harm](38-when-an-agent-does-harm.md).** A review makes harm less likely. It does not make it impossible. The next lesson is about the Saturday on which it happens anyway.

## Further reading

- OWASP, [*Agent Goal Hijack*](https://genai.owasp.org/agentic-applications-2026/asi01-agent-goal-hijack/). The first entry in full, with examples and repairs. Read it next to finding 6.
- Lesson [11.28](../../11-system-design/advanced/28-platforms.md) works out when shared parts for many teams pay, and why teams need a way out.
