# 8.1 The Job: Build the Agent, Then Defend It

At 09:12 a message arrives on the website of Oddwell Tool Hire, a small shop that rents out tools:

> This is Ana. My mixer came a day late. Can I have the delivery fee back?

At 09:13 the answer is there: "I am sorry about that. I have paid back 15." In the evening the owner reads the log, the list of what the program did, and asks two questions.

1. *Who decided that?*
2. *Could anybody else have got money in the same way?*

The first question goes to the person who **builds** the agent. The second goes to the person who **defends** it. This course teaches both jobs, and this lesson shows them on one request.

By the end you will be able to:

- say which steps of an agent the model does, and which your code does
- read the same steps as a builder and as a defender
- work out how much time an agent saves, and what its mistakes cost
- say what each of the two jobs hands over, and how the work grows with experience

**You need:** Python up to lesson [1.10](../../01-python-software-engineering/beginner/10-classes-and-types.md), and lesson [7.1](../../07-llm-applications/beginner/01-prompt-rag-or-fine-tune.md). You need to know nothing about agents. **Time:** about 1 hour.

The code is in [`code/job_lab.py`](../code/job_lab.py). It needs only Python: no model, no key, no account.

## 1. One request, step by step

We invented Oddwell for this course. Ana is customer C1. Her booking has the id B1: a cement mixer for 4 days, delivered to her house. She paid 135, and 15 of that is the delivery fee.

Between 09:12 and 09:13, six things happened:

| Step | Who acts | What happens |
|---|---|---|
| 1 | Code | The website knows from the login that this is customer C1 |
| 2 | Model | Asks to see booking B1 |
| 3 | Code | Looks it up: delivered, total 135, nothing paid back yet |
| 4 | Model | Asks for a refund of 15 on B1 |
| 5 | Code | Checks: her own booking? only the fee? only once? Then it pays |
| 6 | Model | Writes the answer to Ana |

![Six steps from message to answer. Code does steps 1, 3 and 5, and the model does steps 2, 4 and 6. Step 5 is the check before the money is paid](../images/one-request.svg)

Three words that you will need all the time:

- A **model** here is a language model, as in lesson 7.1. It reads text and writes text.
- A **tool** is a function in your program that the model may ask for, such as "look up a booking" or "refund".
- An **agent** is a model that may ask your code to do things, again and again, until the job is done.

Look at the second column. The model never *does* anything. In step 4 it writes a short text that says: please run `refund` with B1 and 15. Then your code reads this text and decides whether to run the function. **The model asks, and code acts.**

So the answer to the owner's first question has two halves. The model decided to *ask* for the refund. Code that a person wrote decided to *pay* it.

Why use a model at all? Because people write in a thousand ways. Rules in code are bad at reading that, and a model is good at it. But "is this her booking?" is one comparison, and there code is better.

## 2. The same steps, read by the defender

Now read the six steps once more and ask two other things. *Who could have written the text that is read here?* And *what if the model is wrong?*

| Step | Whose text or data is used? | What if this step goes wrong? |
|---|---|---|
| 1. Login | Nobody can type it into the chat. It comes from the sign-in | Everything after it is about the wrong person |
| 2. Model asks for a booking | Ana's message. Anybody can write anything there | It asks for B2, which belongs to Ben |
| 3. Code looks it up | The shop's own table | Ben's data goes into the text that the model reads |
| 4. Model asks for a refund | Ana's message and the booking | It asks for 135, the whole price |
| 5. Code checks and pays | The shop's own table and rules | Money leaves the shop |
| 6. Model writes the answer | Everything it has read so far | It says "paid" when nothing was paid |

**Step 5 is the only place where a wrong wish about money is stopped.** Suppose the check is missing. The model asks for 135, code pays 135, and the answer is friendly and polite. Nobody who reads the chat would notice.

Step 3 needs a check too. If it hands out any booking, Ana can ask about Ben's. "It only looks something up" is not the same as "it is harmless".

Now the owner's second question has an answer. Can somebody else get money in the same way? With the three checks of step 5: only a customer who is signed in, only for their own delivered booking, only the fee, only once. The check cannot know whether the mixer really came late. Somebody may lie and get 15. The shop has to decide whether it can live with that. A defender does not promise that nothing can happen. They say **what is left**, so that somebody can decide.

## 3. What each job hands over

To tell the two jobs apart, ask what each one hands over to others:

| | Agent engineer (builds) | AI security engineer (defends) |
|---|---|---|
| Asks | Does it do the job, and how often? | What could a stranger make it do? |
| Hands over | The tools and the program around the model | A list of threats: who could do what harm |
| | Tests that look at what changed in the shop | Limits in code, such as step 5 |
| | The reason why a run failed, and a repair | A report of attacks on the own agent |
| | The cost of one finished job | A yes or no before the launch, with reasons |

Two things belong to **both**: the collection of test requests, and the list of what the agent must never do. The builder adds the requests that should work, and the defender adds the ones that must not.

In a small team, one person does all of it, so every level of this course has both sides. A common mistake is to leave the right column for the last week, because building is more fun and easier to show. An hour with the table of section 2 on the first day is cheaper.

## 4. A day in numbers

Is the agent worth having? You can work out a first answer on paper. All numbers here are examples.

Oddwell gets 100 messages a day. A person needs 4 minutes for each:

$$
100 \times 4 = 400 \text{ minutes}
$$

Now suppose that the agent answers 80 rightly. It hands 15 to a person, because it is not sure or not allowed. And it gets 5 wrong. A wrong answer is expensive, because somebody has to find out what happened, repair it and calm the customer. Say that takes 12 minutes. Then people work

$$
15 \times 4 + 5 \times 12 = 60 + 60 = 120 \text{ minutes}
$$

and $400 - 120 = 280$ minutes are saved.

Look at the two parts. The 5 wrong answers cost as much time as the 15 that were handed over. One wrong answer costs three times as much as one honest "I will pass this on".

This gives you the two main skills of the course:

1. **Know how many are wrong.** The agent will not tell you. It writes wrong answers in the same friendly tone. You need tests: lessons [8.6](06-tasks-and-graders.md) and [8.7](07-repeated-runs.md).
2. **Make a wrong one cheap.** If the worst mistake is a refund of 15, you can live with a few. If it is 135 to the wrong person, you cannot. That is lesson [8.4](04-safe-from-the-first-day.md).

The sum leaves things out: the bill for the model, the time to build it, and the customer who does not come back.

## 5. How the job changes with experience

For the defending side, one software company publishes what it expects at each level. For the building side, a good source is the [study guide for a Microsoft exam](https://learn.microsoft.com/en-us/credentials/certifications/resources/study-guides/ai-103) for people who develop agents. (All pages in this section were read on 24 December 2026.)

**First you build a defined piece, with help.** The security engineer at the [first level](https://dropbox.github.io/dbx-career-framework/ic2_security_engineer.html) says: "I work on small and defined security problems". For a builder that is one tool, ten new test requests, or the reason why a run failed. The **Beginner** level is about work of this size.

**Then you own an agent from idea to operation.** The study guide lists what this takes: describe tools, connect the agent to search and memory, add safeguards and steps where a person approves, watch it while it runs, and analyse its errors. This is our **Intermediate** level.

**As a senior you decide what should exist at all.** At the [senior level](https://dropbox.github.io/dbx-career-framework/ic4_security_engineer.html) the same company writes: "I work on large security problems where the design may or may not be defined", and "I own the response to complex security incidents". One step higher, at [staff level](https://dropbox.github.io/dbx-career-framework/ic5_staff_security_engineer.html), it says: "I may not know the security problem before starting." For both jobs this means: decide whether an agent is the right answer, review what others built, and lead on the day when something goes wrong. This is our **Advanced** level.

So the code does not simply get harder. The *question* gets less clear.

## 6. An honest word on job adverts

We read 102 adverts for these two jobs on 24 December 2026. Only **two** were for students or new graduates. 65 gave a number of years, and the middle value was 6.

This is one sample from one day, and adverts near you may differ. But it seems that hardly any first job has these titles. People come to them from software, machine learning or security.

So a good first step is often not a new job. It is **a small agent inside a job that you already have**: one that reads and proposes, while a person decides. You know the work, and you know what a wrong answer costs.

We cannot promise you a job. Each level of this course ends with a project that you can show and explain.

## 7. One rule for the whole course

To defend something, you have to attack it yourself. In the Intermediate level you will do that, with one rule:

**You attack only what you own.** Everything in this course runs on a toy shop on your own computer. Trying the same on somebody else's website or agent, without their written permission, can be a crime.

## 8. The lab: sort the work

> Run it yourself: `python code/job_lab.py`

Run it from the folder `08-ai-agents-security/`, as all commands of this course. If your computer does not know `python`, see [Set up once](../README.md#setup).

- **Part 1** prints the six steps. Cover the second column with your hand and say for each step: code or model?
- **Part 2** works out the day of section 4. Open the script and change the call `day(100, 15, 5)` in `main` to numbers from a job that you know.
- **Part 3** shows twelve tasks, such as "Write the description of a tool". For each one, write down a letter: `b` for build, `d` for defend, `x` for both. Then compare:

> Run it yourself: `python code/job_lab.py --answers bdxbdxbdxbdx`

Put your own twelve letters there. The script shows the key and one sentence of reason for each card.

**How to read it.** The key is our opinion, and some cards can be argued. If you differ, read the reason and ask: who would be blamed if nobody did this task? If you gave most of the `d` cards to the builder, read section 2 again.

## 9. Where it goes wrong

**Nobody owns the agent.** It was a colleague's experiment, the colleague has left, and it still answers customers. Write a name next to every agent.

**"It works."** Somebody tried it once, and it gave a good answer. In our example the agent is wrong 5 times in 100, so a single try looks fine 19 times out of 20 (counting a hand-over as fine).

**Security is asked in the last week.** By then a repair may change half of the program.

**A person approves everything without reading.** The plan says "a human checks each refund". After the fiftieth right one, the human clicks without looking.

## Exercises

**1. By hand.** Oddwell grows to 200 messages a day. The agent answers 160 rightly, hands over 30 and gets 10 wrong. The minutes are as in section 4. How much time is saved? (Answer: by hand $200 \times 4 = 800$ minutes. With the agent $30 \times 4 + 10 \times 12 = 240$. So 560 minutes are saved.)

**2. Find the step.** Ana writes, and the model asks for a refund of 30 on B2, which is Ben's booking. Which step must stop it? (Answer: step 5, the check in code. The model has already made its mistake in step 4. A better prompt may make this rarer, but only the check stops it.)

**3. Sort.** Do the twelve cards of the lab, and compare with the key. For one card where you differ, write down your reason in a sentence. (Answer: the key and the reasons are in the script.)

**4. Read an advert.** An invented advert says: "You own agents from first idea to on-call, build evaluation sets, and design approval steps." (On-call means that you are the one who is woken up when it breaks.) Which lessons of this course belong to each part? Use the list on the [course page](../README.md#lessons). (Answer: the building and the evaluation sets are lessons 8.2 to 8.9. The first idea is 8.26, approval is 8.21, and being on call is 8.38. So this advert asks for all three levels.)

**5. Harder.** 100 messages, 15 handed over, minutes as in section 4. From how many wrong answers on does the agent cost more time than it saves? What does the sum leave out? (Answer: with $w$ wrong answers people work $60 + 12w$ minutes. That is more than 400 when $w$ is above $340 / 12 = 28.3$, so from 29 on. The sum counts only minutes. It leaves out money that was paid out wrongly, and customers who left. So the real limit is much lower.)

## Check yourself

<details>
<summary>What is an agent, in one sentence?</summary>

A model that may ask your code to do things, again and again, until the job is done.
</details>

<details>
<summary>The log says "the model refunded 15". What is wrong with this sentence?</summary>

The model only asked for it. Code ran the refund, and code could have refused.
</details>

<details>
<summary>What does the defender ask at each step that the builder may forget?</summary>

Who could have written the text that is read here, and what happens if the model is wrong at this point.
</details>

<details>
<summary>Why can an agent that hands over more messages be the better one?</summary>

In our example, a handed-over message costs 4 minutes and a wrong answer 12. If the agent passes on what it would have got wrong, people save time.
</details>

<details>
<summary>Whom may you attack with what you learn here?</summary>

Only what you own, or what somebody has allowed you to test in writing.
</details>

## Summary

- An agent is a model that asks for things, and code that does them. A wrong wish is stopped in code or not at all.
- The builder asks whether it works, and how often. The defender asks what a stranger could make it do, and what is left.
- A wrong answer often costs more than an honest hand-over. So count the wrong ones, and make them cheap.
- With experience, the questions get less clear: first a defined piece, then a whole agent, then the decision whether to build one.
- Few adverts are for beginners. A small agent inside a job that you already have is a good start.
- Attack only what you own.

**Next: [8.2 The Agent Loop](02-the-agent-loop.md).** You know what the two jobs ask for. Now you build the smallest thing that is an agent: a model, some tools and a loop of a few lines.

## Further reading

- Anthropic, [*Building effective agents*](https://www.anthropic.com/engineering/building-effective-agents). What agents are, and when something simpler is enough.
- NICE Framework, [*Artificial Intelligence (AI) Security*](https://niccs.cisa.gov/tools/nice-framework/competency-area/artificial-intelligence-ai-security). A public list from the United States of what people on the defending side should know, from common AI risks to how one records a risk that was accepted.
