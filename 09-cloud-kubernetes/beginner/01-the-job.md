# 9.1 The Job: From a Laptop to a Service People Use

A small model turns 30 numbers from a medical scan into a probability. It runs on your laptop, and it works. A clinic asks whether it may use the model from tomorrow. You start the program, send the clinic the address of your laptop, close the lid at six and go home. The next morning, nothing answers.

The model is still good. Everything around it is missing, and that is the subject of this course. (The clinic is an invented example.)

By the end you will be able to:

- say what the job is, and how it grows with experience
- name the eight places that a request passes on its way to the model
- find one broken place among eight with three questions
- turn a promise such as 99.9% into minutes
- choose one cloud, and set the rules for money before the first lab

**You need:** Python up to lesson [1.8](../../01-python-software-engineering/beginner/08-files-and-iterators.md), and [the shell](../../01-python-software-engineering/beginner/13-the-shell.md) from lesson 1.13. **Time:** about 2 hours.

The script is [`code/path_lab.py`](../code/path_lab.py). It needs only Python.

## 1. What the clinic really asks for

"May we use your model?" hides four wishes.

1. **It is on.** Also at night, and when you are on holiday.
2. **It can be reached.** From the computers of the clinic, not only from your own.
3. **It is the same tomorrow.** The same 30 numbers give the same probability.
4. **Somebody else can repair it.** You will not always be there.

Suppose the laptop is on for 9 hours a day, 5 days a week. A week has $7 \times 24 = 168$ hours:

$$
\frac{9 \times 5}{168} = \frac{45}{168} = 26.8\%
$$

The laptop fails the other wishes too. At home it has another address, an update can change what the program does, and nobody else has your password.

So the program has to move to a **server**: a computer that stays on, and whose only task is to answer others. A program that answers requests from others there is a **service**.

## 2. The job

**People in this job keep the machines and networks under a service working, and make it safe to change them.**

The job has many titles, and companies use them loosely:

- **Cloud engineer:** builds with machines, networks and storage rented from a **cloud**, a company that rents them out.
- **Platform engineer:** builds the tools with which other teams run their own services.
- **DevOps engineer:** shortens the way from a change in the code to a running service.
- **Site reliability engineer (SRE):** makes sure that a service keeps its promises, and leads the repair when it does not.
- **ML platform engineer:** does this work for people who train and run models.

How does the work grow? Two public descriptions: the UK government's page for [DevOps engineers](https://understand-digital-data-roles-skills.service.gov.uk/role/development-operations-devops-engineer/), and GitLab's for [site reliability engineers](https://handbook.gitlab.com/job-description-library/engineering/infrastructure/site-reliability-engineer/).

| Stage | What the work is | In their words |
|---|---|---|
| At first | You repair known faults with instructions from others, and improve them | UK, junior: "help fix service faults following agreed procedures". GitLab, associate: "Follow established processes and runbooks, and submit updates to improve them for others" |
| On your own | You find new faults, and are called when something breaks | UK: "identify, locate and fix service faults". GitLab: "Provides emergency response either by being on-call or by reacting to symptoms" |
| Senior | You decide how much is enough, what it may cost, and which rules others follow | UK, senior level, management role: "identify capacity issues and implement the required changes" |

**On-call** means that you are the one who is woken up. A **runbook** is a page of instructions for a repair (section 8).

The three levels of this course follow the rows. Beginner ends with one server, a runbook and a repair. Intermediate is about many machines, and faults that no page describes. Advanced is about cost, capacity and rules. But no level replaces years of work.

## 3. The path of a request

A **request** is a message that asks a service for something, here a probability for 30 numbers. It passes eight places before the clinic sees a good answer. Each place has one question, with yes or no as the answer.

| Place | Question | Lesson |
|---|---|---|
| 1 name | Does the name lead to the right address? | [9.4](04-networks.md) |
| 2 route | Is there a way to that address? | [9.4](04-networks.md), [9.13](../intermediate/13-private-networks.md) |
| 3 firewall | May this port be reached? | [9.4](04-networks.md) |
| 4 port | Does a program listen there? | [9.4](04-networks.md), [9.7](07-running-a-service.md) |
| 5 program | Does it still run? | [9.2](02-linux-on-a-server.md), [9.3](03-remote-work.md) |
| 6 model | Is the model loaded? | [9.7](07-running-a-service.md) |
| 7 data | May the program read what it needs? | [9.2](02-linux-on-a-server.md), [9.10](10-identity.md) |
| 8 answer | Is the answer the right one? | [9.8](08-project-model-image.md) |

![The eight places in a row, and the first question, which covers places 1 to 4](../images/request-path.svg)

For today, think of a letter to somebody in a large office building:

- The **name** is what people type, such as `model.example.com`. A directory translates it into a number, the **address**.
- The **route** is the way through the networks to that address, like the streets.
- The **firewall** is the guard at the entrance, with a list of who may come in.
- One address can hold many services. Each waits at its own **port**, a number such as 80 or 8080, like a room number.
- Behind the door the **program** must be at work. It can have stopped, or it is there and does nothing.
- The program needs the **model** in its memory. Loading a large one takes time.
- It may need **data**, such as a file or a table. The system decides whether this program may read it.
- The **answer** can still be wrong, for example because an old model is loaded. This is the most dangerous fault, because nothing looks broken.

Lesson [1.28](../../01-python-software-engineering/intermediate/28-how-a-request-travels.md) follows one request in detail. You need it before lesson 9.4, not now.

The laptop at six o'clock fails at place 2: it has left the network, so no way leads to it.

## 4. Find the broken place

The clinic calls: "It does not work." That fits all eight places.

Suppose that exactly one place is broken, and that each of the eight is equally likely. You can ask: **is everything all right from place 1 up to place $k$?** Real tests work like this. If your computer can open a connection to the port, then places 1 to 4 are fine.

**One place after the other.** You start with place 1 and go on until the answer is no. If place 1 is broken, that takes 1 question. Places 7 and 8 both take 7: after seven good answers, only the eighth is left. On average:

$$
\frac{1+2+3+4+5+6+7+7}{8} = \frac{35}{8} \approx 4.4 \text{ questions}
$$

**By halves.** You ask in the middle of what is left. Each answer removes half of the places: from 8 to 4, from 4 to 2, from 2 to 1. That is always **3 questions**.

**Work one case out on paper.** Place 6 is broken.

1. Up to place 4, all right? **Yes.** So it is 5, 6, 7 or 8.
2. Up to place 6? **No.** So it is 5 or 6.
3. Up to place 5? **Yes.** So it is 6.

Twice as many places would cost only one more question.

**The exception.** The places are not always equally likely. If somebody changed the firewall ten minutes ago, ask at place 3 first. **"What changed?"** is often the best question of all.

### Let the computer break something

> Run it yourself: `python code/path_lab.py`

All commands of this course start from the folder `09-cloud-kubernetes/`. If your computer does not know `python`, see [Set up once](../README.md#setup).

The script first checks the sums of this lesson, and stops with an `AssertionError` if one is wrong. Then it lists the questions that each way asks, for each place. Look for the places where one after the other is quicker. This is its heart:

```python
def halving(broken, last=len(PLACES)):
    low, high = 1, last
    asked = []
    while low < high:
        middle = (low + high) // 2
        asked.append(middle)
        if works_up_to(middle, broken):
            low = middle + 1
        else:
            high = middle
    return asked
```

`low` and `high` are the first and the last place that can still be broken. A no moves `high` only to the middle, because the middle itself may be broken.

Now you:

```bash
python code/path_lab.py fault --seed 3
python code/path_lab.py fault --seed 3 --ask 4
```

The first line breaks one place. The second asks about places 1 to 4. Go on with `--ask`, and at the end give the place with `--answer`. Each seed always breaks the same place, so take a new number for each try.

If you needed more than three questions, one of them did not cut the rest in half.

## 5. What a promise costs

No service is always on. A useful promise has a number, such as "it answers 99% of the time". Turn the rest into time. 30 days have $30 \times 24 = 720$ hours:

| Promise | Allowed time without service, in 30 days |
|---|---|
| 99% | $0.01 \times 720 = 7.2$ hours |
| 99.9% | $0.001 \times 720 = 0.72$ hours, which is 43.2 minutes |

Now suppose that something breaks once in these 30 days. You need 20 minutes to notice it and 30 to repair it, together 50. The promise of 99% is kept. The promise of 99.9% is broken by this one fault, because $50 > 43.2$.

You could buy better hardware, so that less breaks. But if an alarm tells you after 2 minutes, and good instructions make the repair take 15, the same fault costs 17 minutes. So **noticing** and **repairing** count as much as good machines. Lesson [9.29](../advanced/29-capacity-and-promises.md) goes on from here.

## 6. Choose one cloud

AWS, Azure and Google Cloud rent out much the same things under different names:

| What you need | AWS | Azure | Google Cloud |
|---|---|---|---|
| A machine | EC2 instance | Virtual machine | Compute Engine instance |
| Storage for files | S3 bucket | Blob Storage container | Cloud Storage bucket |
| An identity for a program | IAM role | managed identity | service account |
| Kubernetes, run for you | EKS | AKS | GKE |

(**Kubernetes** runs programs on many machines. You meet it in Intermediate.)

Learn **one** cloud well. The ideas carry over to the others.

1. Your employer uses one? Take that one.
2. If not, read ten adverts near you, and take the one that they name most.
3. No preference? Take AWS, because most full labs in this course use it.

With Azure or Google Cloud, read the AWS labs, and use the short commands or the table for your cloud in the same lesson. Advanced has a complete lesson for each ([9.34](../advanced/34-azure-for-ml.md) and [9.35](../advanced/35-google-cloud-for-ml.md)). The course page [lists all labs](../README.md#clouds).

You need no account for this level. Only lessons 9.9, 9.10 and 9.11 have a cloud lab, and each says what to do without one.

## 7. Money before machines

A cloud bills for a machine as long as it runs, also when you forgot it. So four rules come before the first lab:

1. **A budget alert before the first machine.** The cloud writes to you when the bill comes near an amount that you set.
2. **One tag on everything.** A **tag** is a small label on a rented thing, such as `course = 9`. With it you can find your things again. If a lab gives its own tag, use that.
3. **Write down what it costs to forget.** Multiply the price by 30 days before you create the thing.
4. **At the end, make a list of what is left.** "I deleted it" is a memory. An empty list is a proof.

**Rule 3 by hand.** The lab of lesson [9.9](09-renting-machines.md) rents a very small machine, an address and two small disks. Forgotten for 30 days (720 hours), they cost \$12.53. The same lesson lists a machine with one GPU for \$0.8048 an hour (price of 23 December 2026):

$$
720 \times 0.8048 \approx 579.46 \text{ dollars}
$$

**An alert is not a brake.** AWS works out the state of a budget [up to three times a day](https://docs.aws.amazon.com/cost-management/latest/userguide/budgets-managing-costs.html), and warns that your costs can rise further before the mail arrives. The mail switches nothing off.

## 8. Your first runbook

It is three in the morning, and the person on call has never seen your service. A **runbook** tells them what to do. Each page is about one thing that can be seen from outside, and has six fields:

| Field | What it says |
|---|---|
| What you see | the alarm or the complaint, in its own words |
| How to check | is it really this, and where? |
| What to do | the steps, each with one action |
| How you know that it worked | a test as the clinic would do it |
| Whom to ask | a role, and when to call: "after 20 minutes", not "if necessary" |
| Last tried | a date, and who followed the page |

Here is a first page for our service. The commands come later in this level, and Project 2 uses this form.

> **What you see.** The clinic reports: "The service does not answer." Or an alarm says so.
>
> **How to check.** Send one request yourself, from outside the server. If a right answer comes, ask the clinic what they see, and from where. If not, ask what changed in the last hour, and look there first. If nothing changed, ask by halves:
> 1. Can I open a connection to the port from outside? (places 1 to 4)
> 2. If yes: does the program say that the model is loaded? (places 5 and 6)
> 3. If no: does the name lead to the right address, and is there a way to it? (places 1 and 2)
> 4. Ask once more between the two places that are left.
>
> **What to do.** Write down the time and the broken place. If a change caused it, take the change back. If the program has stopped, save its last messages, then start it. For any other place, open its page, or call.
>
> **How you know that it worked.** Send the test request with known numbers from outside, and compare the answer with the one written here. Look again after 10 minutes.
>
> **Whom to ask.** The engineer who built the service, if there is no answer after 20 minutes.
>
> **Last tried.** Never.

The page checks before it acts, because a restart also destroys traces. It tests from **outside**, where the clinic is. And it admits that nobody has tried it yet.

Never write a password into a runbook, only its place (lesson [1.23](../../01-python-software-engineering/intermediate/23-settings-secrets-logs.md)). Lesson [10.28](../../10-mlops/intermediate/28-incidents.md) treats faults on which several people work at once.

## 9. Where this picture breaks

- **Two places can be broken at once.** Halving finds the first one. After a repair, test again, and if it fails, start again.
- **The place that says no is not always the cause.** When a program ends, its port closes too. The test finds place 4, and the cause is at place 5. Check the neighbour as well.
- **Questions do not cost the same.** A quick question that cuts badly can beat a slow one in the middle.
- **"It works on the server" and "it works for the clinic" are two different answers.** A request from the server itself skips most of the way. Always say from where you tested.

## Exercises

**1. By hand.** A service is on from 8 to 20 on five days a week. Which share of the week is that?

**2. By hand.** You promise 99.5%. How many hours may the service be away in 30 days?

**3. By hand.** A path has 16 places, and one is broken. How many questions do you need on average, one after the other and by halves?

**4. Decide.** The service has been silent since 14:05. At 14:00 a colleague changed the firewall. What do you ask first, and what next if all is right there?

**5. By hand.** A disk of 30 GB costs \$0.08 per GB and month (an example price). You delete the machine and forget the disk. What does a month cost, and why is this worse than it looks?

**6. Diagnose.** A runbook has one line: "Restart the service." What is missing?

<details>
<summary>Answers</summary>

**1.** $12 \times 5 = 60$ hours, and $60 / 168 = 35.7\%$.

**2.** $0.005 \times 720 = 3.6$ hours.

**3.** One after the other: $(1 + 2 + \dots + 15 + 15) / 16 = (120 + 15) / 16 = 135/16 \approx 8.4$. By halves: 16, 8, 4, 2, 1, so 4 questions.

**4.** Place 3: is everything all right up to the firewall? If yes, the change was not the cause, and places 4 to 8 are left. Go on by halves, for example with place 6.

**5.** $30 \times 0.08 = 2.40$ dollars. It is too small to notice, and it comes back every month until somebody finds the disk.

**6.** How to check that this is really the fault. What to save before the restart. How to see that it worked. What to do, and whom to ask, if it did not. And when somebody last tried it.
</details>

## Check yourself

<details>
<summary>Your computer can open a connection to the port of the service. Which places are fine?</summary>

Places 1 to 4, at least from where you are. The fault is in the program, the model, the data or the answer.
</details>

<details>
<summary>When is it better not to start in the middle?</summary>

When one place is much more likely than the others, above all when somebody has just changed something there.
</details>

<details>
<summary>You have a budget alert. Why do you still list what is left at the end of a lab?</summary>

The alert comes late, and it normally switches nothing off. Only the list shows that nothing bills any more.
</details>

<details>
<summary>A runbook page says "last tried: never". What is it worth?</summary>

It is a guess. Follow it once on purpose, before the night when somebody needs it.
</details>

## Summary

- A useful service is on, can be reached, stays the same, and can be repaired by somebody else.
- First you follow instructions, then you find new faults, then you decide how much is enough.
- A request passes eight places. Ask by halves, unless something has just changed.
- 99.9% allows 43.2 minutes in 30 days, for noticing and repairing.
- Before a machine: an alert, a tag, the price of forgetting. Afterwards: an empty list.

**Next: [9.2 Linux on a Server](02-linux-on-a-server.md).** The path starts on one Linux machine, and the first thing that goes wrong there is a file that somebody may not read.

## Further reading

- [UK government: infrastructure engineer](https://understand-digital-data-roles-skills.service.gov.uk/role/infrastructure-engineer/). A neighbour of the DevOps engineer, level by level.
- [AWS Budgets](https://docs.aws.amazon.com/cost-management/latest/userguide/budgets-managing-costs.html). The note on delays is worth reading before your first lab.

The linked pages were checked on 24 December 2026.
