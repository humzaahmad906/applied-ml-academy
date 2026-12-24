# 11.2 The Parts of a System

A city runs 12 swimming pools. People book a place in a lane on the web. The whole website is one small computer in an office. On Monday at 8:00 the new week opens for booking, and at 8:01 the page is gone.

A colleague draws a new design with eleven boxes: a load balancer, a cache, a content network, a second region, six small services, and in a corner a little mail program. Which of these boxes would have helped on Monday?

By the end you will be able to:

- follow one click through a system and say where the time goes
- find the step that fills a machine, with one multiplication
- name six common parts, and the number or failure that demands each
- say what "state" is, and why it decides what you can copy
- draw a system in two pictures that a stranger can read

**You need:** lesson [11.1](01-from-request-to-design.md), lesson [1.28](../../01-python-software-engineering/intermediate/28-how-a-request-travels.md) (How a Request Travels), and lesson [1.30](../../01-python-software-engineering/intermediate/30-fastapi-and-validation.md) (A Web API with FastAPI) or something like it. **Time:** about 2 hours with the lab.

The code is in [`code/parts_lab.py`](../code/parts_lab.py). It needs only plain Python. The city, its website and all its numbers are examples.

One rule leads through this lesson: **a part earns its place only if a number or a failure demands it.**

## 1. One click on one machine

The website has two pieces of software. The **program** is the code that somebody wrote for the pools. The **database** is a ready-made program that stores data on disk and answers questions about it. Both run on the same computer.

A visitor opens the page with the free places. Their browser is the **client**, the one who asks. Our program is the **server**, the one who answers. The question is the **request**, the answer is the **response**.

| Step | Time |
|---|---|
| Network, there and back | 20 ms |
| Our program's own work | 5 ms |
| Three questions to the database, 4 ms each | 12 ms |
| Total | **37 ms** |

The visitor waits 37 ms. The 20 ms on the network cost our program nothing. Its own work and the database hold it for $5 + 12 =$ **17 ms**.

The first number is what the visitor feels. The second decides how many visitors fit.

## 2. Why did Monday fail?

A **worker** is a part of the program that handles one request at a time, from its start to its end. While it waits for the database, it does nothing else. Our machine has 8 workers. A ninth request has to wait.

In the first ten minutes of Monday, 235 page views and 23.5 bookings arrive each second. Lesson [11.3](03-data-and-calls.md) works these two numbers out.

How many workers does that keep busy? Multiply how many arrive each second by how many seconds each one holds a worker:

$$
235 \times 0.017 = 4.0 \text{ workers for the page views}
$$

That is half of the machine. A booking also takes 17 ms for the page and the database, so all of them together add $23.5 \times 0.017 = 0.4$. Fine too.

But before a booking answers, it also sends a confirmation by mail, and the mail server needs 2 seconds to accept it:

$$
23.5 \times 2 = 47 \text{ workers, only to wait for mails}
$$

There are 8. In less than half a second, all of them are waiting for the mail server ($8 / 23.5 = 0.34$). After that, nobody can even look at a page.

The computer had almost nothing to calculate. One slow step, which no visitor needs to wait for, took every worker.

### Which boxes would have helped?

**The cache** keeps answers ready, so page views become cheaper. Even if they needed no workers at all, the mails would still ask for 47.

**The balancer** spreads requests over several machines. In all we need $4.0 + 0.4 + 47 = 51.4$ workers. If each machine should be only 60% busy (lesson [11.5](05-queues.md) says why), it gives us $8 \times 0.6 = 4.8$. That is $51.4 / 4.8 = 10.7$, so 11 machines, and one more as a spare. Twelve computers to wait for mails.

**The six services, the content network and the second region** do not touch the problem.

**The little mail program in the corner** solves it, if we use it well.

## 3. Take slow work out of the request

The visitor needs to know at once: "Is the place mine?" The mail may come later. So the program no longer sends the mail. It writes one line into a list, "send a confirmation for booking 17", and answers. A second small program takes lines from the list and sends the mails. The list is a **queue**. The second program, our mail program, is a **worker process**.

Does it keep up? Give it 10 workers. Each mail takes 2 seconds, so together they send 5 a second, or 300 a minute. About 1,400 bookings a minute come in ($23.5 \times 60 = 1{,}410$, rounded).

$$
\text{after ten minutes: } 14{,}000 - 3{,}000 = 11{,}000 \text{ mails wait}
$$

$$
11{,}000 / 300 \approx 37 \text{ minutes until the list is empty}
$$

Is that bad? The page has already said "booked", so a confirmation at 8:45 is fine. If the city disagrees, use more mail workers, if the mail server allows it.

**A queue does not make work faster. It lets work be late where late is fine.** If 1,400 a minute came all day, the list would grow all day, and no queue would help.

The website's workers now carry $4.0 + 0.4 = 4.4$, which is 55% of 8. The same small computer survives Monday.

## 4. State: what stops you from copying a machine

One computer holds the load. But one computer can also die. So we want two.

In front we put a **load balancer**, a program that passes each request to one of the machines behind it. If one machine stops answering, it sends everything to the other.

On the first morning, visitors complain that they are logged out again and again. The program kept the logins in its own memory. Machine 1 remembers a visitor, but the next click goes to machine 2, which does not know them.

What a program must remember between two clicks is called **state**. Say that the balancer picks a machine at random for each click. The chance that the next four clicks all reach the machine that knows the login is

$$
\left(\tfrac{1}{2}\right)^4 = \tfrac{1}{16} \text{ with two machines,} \qquad \left(\tfrac{1}{3}\right)^4 = \tfrac{1}{81} \text{ with three}
$$

Adding machines makes it worse. **A program without state can simply be copied. A program with state cannot.**

So move the state out of the program. There are two usual places:

- **In the database.** The browser sends a random text with each click, and any machine can look up who it belongs to.
- **In a signed token.** The browser carries the facts itself, "this is visitor 88, until 15:00", with a signature that nobody can fake. Lesson [1.31](../../01-python-software-engineering/intermediate/31-protecting-a-service.md) shows how it works.

The shortcut is a **sticky session**: the balancer always sends a visitor to the same machine. The login survives until that machine dies or restarts. The [Twelve-Factor App](https://12factor.net/processes), a list of rules for web programs, says that sticky sessions "should never be used or relied upon" (checked 24 December 2026).

And the database? It is all state. Two copies that both accept changes can disagree, so nobody copies it as lightly as a program.

## 5. Six parts, and what demands each

| Part | What it does | What demands it | The new trouble it brings | More in |
|---|---|---|---|---|
| Second program machine, and a load balancer | Shares the requests, and goes on if one machine dies | One machine must be allowed to die, or it is more than 60% busy | State must move out. The balancer itself can fail | [11.4](04-sums-on-paper.md), [11.7](07-when-parts-fail.md) |
| Database on its own machine, with backups | Gives the data its own memory and disk | Program and database fight for one machine. Or: the disk may die | Every question now crosses a network. A backup that nobody has restored may be useless | [3.32](../../03-data-engineering/intermediate/32-access-and-backups.md) |
| Queue and worker process | Does slow work after the answer | A slow step holds the workers | Work can wait unseen, get lost or be done twice | [9.16](../../09-cloud-kubernetes/intermediate/16-queues-and-functions.md) |
| Cache | Keeps answers that were already worked out | The same answer is worked out again and again, and that is most of the load | Old answers. And the day on which it is empty | [11.6](06-caches.md) |
| File storage, and a content network | Holds pictures and downloads. The network keeps copies close to visitors | Files fill our network line or our disk | One more place to delete from | [9.14](../../09-cloud-kubernetes/intermediate/14-storage.md) |
| A copy of the database, only for reading | Answers questions so that the main database does not have to | Large reports slow down the bookings | The copy is a little behind | [3.36](../../03-data-engineering/advanced/36-copies-and-choosing-a-database.md) |

If you cannot fill in the third column for your system, you do not need the part yet.

## 6. How to draw it

A drawing is only useful if two people read it in the same way. Six rules are enough:

1. A box is something that **runs** or **stores**. "Security" is not a box.
2. Give each box a name and its job in a few words: "mail program, sends confirmations".
3. An arrow starts at the one who **asks**. The mail program asks the database for new lines, so the arrow goes from the mail program to the database.
4. Every arrow carries a word: "books", "asks for free places", "copies every night".
5. Shade every box that holds state. Those need a backup. The picture in section 8 does it.
6. Draw with dashes what comes later, not now.

Draw two pictures. The **first** shows the system as one box, with the people and systems around it: the visitor, the person at the pool door, the mail server. The **second** opens that box and shows the parts inside. These are the first two levels of the [C4 model](https://c4model.com/diagrams), and its own page says that they are enough for most teams (checked 24 December 2026).

## 7. One program first

Six of the eleven boxes in the colleague's picture are small services: logins, slots, bookings, prices, customers, reports. Each would be a program of its own.

Inside one program, asking "what does this place cost?" is a function call. Between services it is a request that can be slow or fail. A change to prices and bookings needs two releases that fit together. And "take the place and store the booking, both or neither" is easy in one database and hard across two.

Martin Fowler's article [Monolith First](https://martinfowler.com/bliki/MonolithFirst.html) (2015, checked 24 December 2026) advises starting with one program (a **monolith**), even if you expect to split it later. At the start you do not know where the good borders are, and moving a border between services is hard. His evidence is a set of stories, he says, and others disagree.

Two reasons to split are good:

- **Two teams stand in each other's way.** One cannot release because the other is not ready.
- **One part needs very different machines,** such as a model that needs a GPU, or our mail program, which mostly waits.

## 8. Day one for the pools

![Before: browser, one program, one database. Day one: a balancer, two programs, the database with a backup, and a mail program. Shaded boxes hold state](../images/parts-grow.svg)

- **Two program machines behind a load balancer.** One is enough for the load, at 55%. The second is for the day on which the first one dies. With both, each is about 28% busy.
- **One database on its own machine, with a nightly backup** that somebody has restored once.
- **A table in this database as the mail queue.** We need no extra part for the list. The booking and the line "send a mail" are written together, so neither can exist without the other.
- **One small mail program** with 10 workers.

We leave out the rest, and write down what would bring it in:

| Not on day one | We add it when |
|---|---|
| Cache | the database is over 60% of what it managed in a test, and one repeated question causes most of that |
| Content network | pages carry pictures. At 500 KB a page, 235 views a second are 118 MB a second, which is 940 million bits and nearly fills a line of 1 gigabit |
| Small services | two teams wait for each other's releases |
| Kubernetes, a system that starts and replaces programs on many machines ([9.19](../../09-cloud-kubernetes/intermediate/19-kubernetes-is-a-loop.md)) | doing that by hand costs more hours a month than looking after Kubernetes would |
| Second region, a full copy in another part of the country | a day without booking costs the city more than the copy does |

## 9. What people call these parts at work

You will mostly rent or install them:

- **Load balancer:** nginx, or the balancer of a cloud provider. [nginx](https://nginx.org/en/docs/http/load_balancing.html) by default goes round in a circle: machine 1, machine 2, machine 1. It can also choose the machine with the fewest open connections (checked 24 December 2026).
- **Database:** often Postgres. **Cache:** often Redis. **Queue:** a table for the start, later RabbitMQ or a cloud service.

Cloud names are in course 9. In a design, write the job first and the product second: "queue (a table in Postgres)".

## 10. The lab

The core of the script is two short functions:

```python
def workers_busy(rate, seconds):
    return rate * seconds

def mail_line(per_minute, minutes, workers, seconds_each):
    sent_per_minute = workers * 60 / seconds_each
    waiting = max(0.0, (per_minute - sent_per_minute) * minutes)
    return waiting, waiting / sent_per_minute
```

> Run it yourself: `python code/parts_lab.py`

**First compare it with this lesson.** The script stops if one of our hand sums is wrong. It does not round 1,410 to 1,400, so the mail line differs a little.

**Then change `MAIL_SECONDS` from 2 to 0.2.** Work out the busy workers by hand before you run it. Is one machine enough for mails inside the request? Are two? If two are enough, the queue has lost its first reason. One is left: what if the mail server gets slow again?

**Then change `MACHINES` and `SHARED`.** The last line is the share of visitors who stay logged in over four clicks. Without a shared store it should be close to 1 in 16 for two machines, and lower for three. With `SHARED = True` it must be everybody.

**Last, put in a system that you know:** its rate, its steps, and its slowest call to somebody else.

The sums use averages. Real requests arrive unevenly, so trouble starts before a machine is 100% busy (lesson 11.5).

## 11. Where it breaks

**The balancer is the new single point.** If it dies, both machines are out of reach. Rent one that runs in several copies, or run two.

**State hides.** The logins are in the database, and still something is lost: photos that people uploaded lie on the disk of machine 1. Or a job that runs every night now runs on both machines, and every reminder goes out twice. Before you copy a machine, search for everything that it keeps in memory or on disk, and that starts by a clock.

**A queue hides a failure.** The mail server has been down since Friday. No page shows an error, because the pages only write into the list. So set an alarm on the age of the oldest waiting mail.

**The famous picture.** A large company shows a drawing with forty boxes. Each box answers a problem that this company had. Copy it, and you get the work without the problems.

## Exercises

**1. One click.** The network takes 30 ms, the program's own work 10 ms, and it asks the database five questions of 4 ms. How long does the click take? What do you change first if you cannot change the network? (Answer: $30 + 10 + 20 = 60$ ms. The questions are the largest part that is ours. Ask one question that brings everything instead of five.)

**2. The slow PDF.** 50 orders arrive a minute, and each creates a PDF for 6 seconds. How many workers does that hold? What if the PDFs go into a queue with 4 workers? (Answer: $50 / 60 \times 6 = 5$ workers. Each queue worker makes 10 a minute, so four make 40. The line grows by 10 a minute. That only works if the rush ends.)

**3. State or not?** The language that a visitor chose, the shopping basket, the time at which the program started, a photo that somebody uploaded. Where does each belong? (Answer: the language in a cookie, which is a small text that the browser keeps and sends along, or in the database. The basket in the database. The start time can stay in memory: nobody misses it. The photo in file storage.)

**4. "We need a cache."** A colleague says so because the page is slow. Ask two questions before you agree. (Answer: which step takes the time? And is the same answer asked for many times?)

**5. Harder: your own system.** Draw both pictures for a system at work or for a project of yours. Then cross out each box for which you find no number and no failure. (Answer: a good result keeps few boxes and has a reason next to each. Before you remove a box that runs, ask why it was put there.)

## Check yourself

<details>
<summary>The computer was nearly idle, and nobody could open the page. How is that possible?</summary>

All workers were waiting for the mail server. A waiting worker cannot take another request.
</details>

<details>
<summary>What does a queue give you, and when does it not help?</summary>

Slow work happens after the answer. It does not help if the visitor needs the result at once, or if the workers cannot catch up later.
</details>

<details>
<summary>Your drawing has a cache. A reviewer asks why. What is a good answer?</summary>

A number: which question is repeated, how often, and how much of the database's work that is. If you only have "it will be faster", take the box out.
</details>

## Summary

- Follow one request and write down how long each step takes. Requests a second, times the seconds that each holds a worker, gives the busy workers.
- Do slow work after the answer if nobody needs it at once. A queue makes work late, not fast.
- State decides what can be copied. Move it out of the program before you add a second machine.
- Each part has a number or a failure that demands it, and brings trouble of its own. Write down both.
- Start with one program and few parts.

**Next: [11.3 What It Stores and What It Answers](03-data-and-calls.md).** The boxes are drawn. The most important one holds the data, and two people are about to book the same last place in it.

## Further reading

All checked 24 December 2026.

- [The Twelve-Factor App: Processes](https://12factor.net/processes)
- [Diagrams in the C4 model](https://c4model.com/diagrams)
- [Monolith First](https://martinfowler.com/bliki/MonolithFirst.html), Martin Fowler
