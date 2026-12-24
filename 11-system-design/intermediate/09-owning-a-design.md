# 11.9 Owning a Design, from Draft to Launch

The team of a reading app plans a new feature: a list "read later" that is the same on phone and tablet. The one-page design is approved in March. In June the list goes live. In July the owner of the product asks: "Does it do what the page promised?"

Nobody can say. The page promised "fast and reliable". Two of its guesses were wrong. And one comment from the review, which would have saved people's articles, was answered with "good point" and forgotten.

By the end you will be able to:

- turn "reliable" into a promise that can be broken, and count how much failure it allows
- divide a time limit between parts without adding the wrong numbers
- answer each review comment with a change, a reason or a date
- plan a launch in steps, each with a rule to go on and a rule to go back
- put your guesses next to what happened, and learn from both

**Do you start the course here?** The method in one page, and the reading app that we use, are on [the page of this level](README.md#the-method).

**You need:** lessons [11.1](../beginner/01-from-request-to-design.md) and [11.4](../beginner/04-sums-on-paper.md). Lesson [11.7](../beginner/07-when-parts-fail.md) helps. **Time:** about 2 hours.

The code is in [`code/launch_lab.py`](../code/launch_lab.py). It needs only plain Python. The team and all its numbers, also the "measured" ones, are invented.

## 1. What changes when the design is yours

The approved page is now only the start. One company's public career framework says that at its fourth engineering level, you design the systems in your area and are responsible for "ensuring that they meet their design objectives" ([Dropbox](https://dropbox.github.io/dbx-career-framework/ic4_software_engineer.html), read 24 December 2026).

So there are five moments, and at each one you owe an answer:

| Moment | What you hand over | The question you answer |
|---|---|---|
| Draft | the page, with guesses marked | What do we want, and what do we not know? |
| Review | every comment with its answer | What did others see that I did not? |
| Build | the largest guesses, measured | Is the design still right? |
| Launch | steps, with rules to go on and back | How do we find out cheaply that it is wrong? |
| Four weeks later | version 2 of the page | Did it keep its promise? |

## 2. When one page is not enough

One page is right for most things. Write a longer document if several teams must agree, if the choice is hard to undo, or if private data moves. The list does two of these: three teams build it, and what a person reads is private.

The longer document keeps the eight parts of 11.1 and adds:

- **Goals and non-goals.** A **non-goal** is something a reader could reasonably expect and will not get. "We do not sync the reading position" is one. "It must not crash" is not, because nobody expects a crash.
- **A picture with the neighbours**, and the tables and calls (lesson [11.3](../beginner/03-data-and-calls.md)).
- **Concerns that cross all parts:** misuse (lesson [11.18](18-misuse.md)), watching, cost. And the launch.
- **Open questions**, each with a role and a date. "Who pays for the storage? Head of apps, 14 March."

The article [Design Docs at Google](https://www.industrialempathy.com/posts/design-docs-at-google/) describes this form, and also when not to write one: if there is no real choice to explain, you may as well build the thing.

## 3. What does the feature add?

The reading app has 2 million users with 20 requests a day each. That gave 13 machines and \$9,490 a month (lesson 11.4).

Now each app also asks for the list when it is opened. We guess four times a day:

$$
2{,}000{,}000 \times (20 + 4) = 48 \text{ million a day}, \qquad \frac{48{,}000{,}000}{86{,}400} \times 3 = 1{,}667 \text{ a second}
$$

One machine takes 120 a second at 60%. So $1{,}667 / 120 = 13.9$, which is 14 machines and a spare: **15**, for \$10,950 a month.

The feature costs \$1,460 a month in machines. Write that on the page.

## 4. A promise in numbers

"Reliable" cannot be broken, so nobody can keep it either. This can:

> 99.5% of all saves are on the person's other device within 10 seconds, if that device is online. Counted over 28 days.

"On the other device" is what the person cares about. "If that device is online" removes a failure that we cannot repair. "Over 28 days" gives every period the same number of Sundays.

In lesson 11.4, 2 million requests a day change something. Say that all of them are saves. Then:

$$
2{,}000{,}000 \times 28 = 56 \text{ million}, \qquad 56 \text{ million} \times 0.005 = 280{,}000
$$

So 280,000 saves may fail in four weeks, or 10,000 a day. This room for failure is called an **error budget**. It tells you when to worry and when to leave things alone.

Three more lines belong to it:

- **What is counted?** The time from the save's arrival at the server to the other device's confirmation. Both come from the server's clock, because clocks of two devices do not agree.
- **Who counts?** Not only the part that may fail. A server that is down counts no failures, and a save that never reached it is invisible. So a small program with two test accounts also saves one article a minute and looks for it on the other side.
- **What happens if the room is used up?** Our rule: no new features on the list until the cause is repaired. The owner of the product agrees to this *before* the launch.

Keep it to one or two promises. Google's [chapter on this](https://sre.google/sre-book/service-level-objectives/) says to have as few as possible. Lessons [9.25](../../09-cloud-kubernetes/intermediate/25-logs-metrics-traces.md) and [3.40](../../03-data-engineering/advanced/40-when-data-breaks.md) show how to measure promises and set alarms on them.

## 5. Sharing the time between the parts

Our second promise: a save answers within 200 ms in 95 of 100 cases. The time that 95 of 100 stay within is the **95% value**. A save passes two parts, the program and the database. How much time does each get?

The obvious way is to give each 100 ms at 95 of 100, and add. By hand: each part takes 10 ms in 90 of 100 cases and 100 ms in the other 10. So the 95% value of each part is 100 ms. Suppose they are slow independently:

| Program | Database | Chance | Total |
|---|---|---|---|
| fast | fast | $0.9 \times 0.9 = 81\%$ | 20 ms |
| one of them slow | | $2 \times 0.9 \times 0.1 = 18\%$ | 110 ms |
| slow | slow | $0.1 \times 0.1 = 1\%$ | 200 ms |

99 of 100 saves need at most 110 ms, so the 95% value of the whole is **110 ms, not 200**. Adding was far too careful.

Can it also go wrong in the other direction? Let each part be slow in only 4 of 100 cases. Now the 95% value of each part is 10 ms, and the sum says 20. But at least one part is slow in $1 - 0.96^2 = 7.8\%$ of the saves. That is more than 5%, so the 95% value of the whole is 110 ms. Adding was far too hopeful.

**Percentiles do not add. Averages do:** each part of the first example takes $0.9 \times 10 + 0.1 \times 100 = 19$ ms on average, and the whole takes 38.

One more trap: parts are often slow *together*, because they share a machine or a busy hour. Suppose that in a share $t$ of the cases one common cause sets the speed of both. In the first example, both are slow with chance $0.1 \times (t + (1 - t) \times 0.1)$. As soon as this passes 5%, at $t = 0.44$, the 95% value of the whole jumps to 200 ms.

So work like this:

1. Give each part a share of the time, so that its builder has a number to aim at.
2. **Measure the whole**, from the outside. Only that number is the promise.
3. If the whole is too slow and every part keeps its share, look for something that slows them together.

## 6. The review, from your side of the table

Lesson [11.23](23-reading-failures.md) gives ten questions for a person who reviews a design. Here you are the author. A comment ends in one of three ways: **change it**, **refuse with a reason**, or **find out by a date**.

| Comment | From | What I do |
|---|---|---|
| "Why not use a ready-made sync service?" | head of apps | Refuse, with the sum below |
| "How do you delete a user?" | privacy officer | Change: one job deletes the list and the events |
| "What if both devices are offline?" | app developer | Change: the design loses articles. See below |
| "Is a peak factor of 3 right?" | operations | Find out: read it from the log of the present app, by 20 March |

"Good point" is not an answer.

### A refusal with a sum

The service costs an example \$0.02 a month for each user, so \$40,000. Our own way costs \$1,460 a month in machines, and two people for six weeks. At \$5,217 a week that is \$62,604. It pays back after

$$
\frac{62{,}604}{40{,}000 - 1{,}460} = 1.6 \text{ months}
$$

Then say what would change your mind. At a tenth of that price, payback takes 25 months, and our own service also needs care. Then we would buy.

### The comment that finds a bug

The page says: "Each device sends its list when it comes online." Play it by hand. The list is A, B, and both devices are on a plane.

| Who | What happens offline | Its list |
|---|---|---|
| Phone | adds C | A, B, C |
| Tablet | removes A, adds D | B, D |

After landing, the phone sends A, B, C. Then the tablet sends B, D. The last list wins, so the server has **B, D**. Article C is gone, and no error appears.

The repair is to send **what happened**, not the state at the end. The server gets three events: add C, remove A, add D. Starting from A, B, this gives **B, C, D**. Nothing that somebody saved is lost, and nothing that somebody removed comes back.

```python
def merge_events(start, events):
    merged = dict.fromkeys(start)          # keeps the order, holds each article once
    for what, article in events:
        if what == "add":
            merged[article] = None
        elif what == "remove":
            merged.pop(article, None)
    return list(merged)
```

Two questions are left, and the design must answer both:

- **The phone removes A, and the tablet adds A again. Who wins?** We say: the order in which the *server received* them, because the devices' clocks may differ by minutes. So an old removal from a tablet in a drawer can beat a newer save. We accept this, and the app shows "removed on your tablet" with an undo button.
- **What if an event arrives twice?** A device that gets no answer sends again. If the second "add C" comes *after* "remove C", the article is back. So each event carries a request key (lesson 11.3), and the server ignores a key that it already knows.

## 7. A register of guesses

Put all guesses in one table, so that they cannot hide in the text.

| Guess | Low | Middle | High | How we measure it | By | If it is wrong |
|---|---|---|---|---|---|---|
| Users a day | 1.5 million | 2 million | 3 million | count, each week | always | add or remove machines |
| Requests for each user | 22 | 24 | 30 | a test version for staff | 10 April | ask for the list less often |
| Peak factor | 2 | 3 | 5 | log of the present app | 20 March | new sum before we order |
| One machine takes | 180 | 200 | 220 | load test with the list | 1 May | new sum before we order |

Which one first? Use `swings` from lesson 11.4: move one guess, keep the others in the middle, and look at the bill.

- **Peak factor.** At 2 the peak is 1,111 a second, $1{,}111 / 120 = 9.3$, so 11 machines and \$8,030. At 5 it is 2,778, so 25 machines and \$18,250. The swing is **\$10,220**.
- **The others:** users \$7,300, requests for each user \$3,650, one machine \$2,190.

The peak factor wins, and reading a log takes an afternoon. **The guess at the top gets measured before anybody builds.**

A swing trusts your low and your high. If a range is too narrow, its guess looks harmless and sinks to the bottom of the list. Our team left the log for "later", and was sure about its 22 to 30.

## 8. Launch in steps

If you switch the list on for everybody at once, your first real test has 2 million people in it. Steps are cheaper. A **bad save** is one that breaks the promise, mostly by being late. A **lost article** never arrives, and we accept none.

| Who | How long | Go on if | Go back if | Who decides | How to go back |
|---|---|---|---|---|---|
| Staff, 200 people | 1 week | every failed save is explained, and going back has been tried once | one saved article is lost | owner of the design | switch in the settings; the app keeps its own list |
| 1%, 20,000 people | 1 week | at most 100 bad saves a day on average | 200 on any day, or one lost article | owner of the design | the same |
| 10%, 200,000 people | 1 week | at most 1,000 a day | 2,000 on any day, or one lost article | owner, with operations | the same |
| All, 2 million | 4 weeks of watching | at most 280,000 in 28 days | 20,000 on any day, or one lost article | owner of the product | the same, and we keep the events |

**Where do the numbers come from?** From the promise. One save for each person a day makes 20,000 saves in the 1% step, and 0.5% of them is 100. If the true rate is right at the limit, the daily count jumps by about $\sqrt{100} = 10$ through luck alone. So 110 means nothing, and 200 is not bad luck. Write this down before you start: later, 180 looks "nearly fine" to people who have promised a date.

**What can the first step tell you?** 200 people save about 200 articles a day, and the promise allows one bad one. One or two failures say nothing about 99.5%. So this step cannot test the promise. It can show that the list and the way back work at all, and count how often each app asks for the list.

**Choose people, not requests.** Otherwise a person may have the list on the phone and not on the tablet. Lesson [10.22](../../10-mlops/intermediate/22-canary.md) shows how, and how many cases a small step needs. If tables change, add the new column first and remove the old one last (lesson [3.33](../../03-data-engineering/intermediate/33-shipping-a-pipeline.md)). Lesson [11.22](22-migrations.md) is about replacing an old system.

### Eight questions before the first real user

1. Who is called when it breaks, and has the alarm rung once as a test?
2. What does a person see when the new store is gone?
3. How do we go back, how long does it take, and who has tried it?
4. What grows every day, and when is it full?
5. Where can everyone see whether the promise is kept?
6. Who can read the data, and how is it deleted?
7. Which other teams will feel this launch, and do they know the date?
8. What do we switch off first when there is too much load?

Large companies keep such lists. See Google's [chapter on launches](https://sre.google/sre-book/reliable-product-launches/) and the AWS paper on [readiness reviews](https://docs.aws.amazon.com/wellarchitected/latest/operational-readiness-reviews/wa-operational-readiness-reviews.html).

## 9. Four weeks later

Take the register and write what happened next to it. In our example:

| | We thought | We saw |
|---|---|---|
| Requests for each user | 24 | 34 |
| Peak factor | 3 | 2.4 |
| Peak | 1,667 a second | 1,889 a second |
| Machines | 15 | 17 |
| Dollars a month | \$10,950 | \$12,410 |

(The new peak is $68 \text{ million} / 86{,}400 \times 2.4$.) The bill is only 13% above the plan, so it is tempting to stop here.

Look at the guesses one by one. With 34 requests and the planned factor of 3, we would need 21 machines and pay \$15,330. With a factor of 2.4 and the planned 24 requests, 13 machines and \$9,490. **Both guesses were far off, in opposite directions, and hid each other.** Next time they may point the same way.

And 34 lies outside our range of 22 to 30. The app asks for the list each time a screen opens, not each time the app is opened: 14 times a day, not 4. The staff step could have shown this. The peak factor was in a log.

So write version 2 of the page. It needs three lines for each surprise:

> **We thought** that the app asks for the list 4 times a day. **We saw** 14, because every screen asks. **We change:** the app sends the version of the list that it has, and gets a full answer only if it changed. We check the machines again on 1 September.

The calls still arrive, but most become small. Whether one machine then takes more than 200 a second is a new guess for the register.

Then look at the promise itself: how many of the 280,000 were used? If all, the rule from section 4 applies. If almost none, it may be too loose.

## 10. The lab

> Run it yourself: `python code/launch_lab.py`

The script checks the hand sums first, then runs four parts.

1. **The register.** The swings of section 7. Below `GUESSES`, set `GUESSES["requests_per_user"] = (22, 24, 40)`, and see how the order moves.
2. **Two parts.** Compare "sum of the two" with "whole". In the first block the whole should move up to the sum somewhere between 0.4 and 0.5. In the second block, look for rows in which the whole is *larger* than the sum.
3. **Offline edits.** The script makes random changes and counts articles that vanish although nobody removed them. The number for events must be zero for every seed. If not, the merge is wrong. The number for whole lists belongs to this made-up world, not to yours.
4. **Four weeks later.** Put a design of your own into `PLANNED` and `MEASURED`. Read the rows that begin with "only", not the total.

The lab does not test repeated events. Send "add C", "remove C" and "add C" again, look at the result, and then build the request key.

## 11. Where it breaks

**The document is written after the code.** Send the draft while a "no" is still cheap.

**Forty people comment, and nobody decides.** Name one person who decides, and a day.

**The promise is measured by the system that fails.** The counter is down too, so all is quiet. Alarm on *missing* numbers as well.

**The date was announced.** Then the steps shrink to "all at once". Announce the feature after the 10% step.

**The last 5% of the old way stay forever.** Old app versions still send whole lists, with the bug of section 6. Give the end of the old path a date and a name too.

## Exercises

**1. The room for failure.** A service promises 99.9% over 28 days, with 500,000 saves a day. How many may fail? (Answer: 14 million saves, so 14,000.)

**2. Three parts.** Three independent parts are each fast in 95 of 100 cases. In how many cases are all three fast? What does this say about "each part keeps its 95%"? (Answer: $0.95^3 = 85.7\%$. Every part keeps its promise, and the whole does not.)

**3. Merge by hand.** The list is A. Offline, the phone removes A, and the tablet adds B. The tablet sends last. Give the result with whole lists and with events. (Answer: whole lists give A, B, so the removed article is back. Events give B.)

**4. Answer a comment.** A reviewer writes: "I am worried about scale." Turn it into a line of the table in section 6. (Answer: ask back "which number worries you?" Then either point to a sum in the design, or put a guess in the register with a date.)

**5. Harder: the middle.** The 1% step shows 150 bad saves on day one. The plan allows 100 on average and stops at 200. What do you do? (Answer: stay at 1%, do not go on, and read the 150. The rule to go on is not met, and neither is the rule to go back. If they have one cause, repair it and start the week again. Write this middle into the plan too.)

## Check yourself

<details>
<summary>Every part keeps its 95% value, and their sum is below the limit. Is the promise safe?</summary>

No. Percentiles do not add. If each part is slow in 4 of 100 cases, the whole is slow in almost 8. Measure the whole.
</details>

<details>
<summary>The bill is within 13% of the plan. Why still compare the guesses?</summary>

Two large errors can cancel. The total looks right by luck, and the next design uses the same wrong guesses.
</details>

<details>
<summary>Why can 200 members of staff not prove a promise of 99.5%?</summary>

With one save each, the promise allows one bad save a day. One or two could be luck.
</details>

## Summary

- An approved page is the start. You also owe the review, the launch, and the look back.
- Write a promise that can be broken: what is counted, over which time, by whom, and what happens when the room is used up.
- Percentiles do not add. Give each part a share, and measure the whole.
- Give every guess a range, a way to measure it and a date. Measure the one with the widest swing before you build.
- Launch in steps. Take the rules to go on and to go back from the promise, and write them before you start.
- Four weeks later, compare guess by guess, not only the total, and write version 2.

**Next: [11.10 Two-Stage Ranking](10-two-stage-ranking.md).** The reading app has a list that people can trust. Now it wants a front page that fits each reader, and the good model is far too slow to look at every item.

## Further reading

All read on 24 December 2026.

- [Design Docs at Google](https://www.industrialempathy.com/posts/design-docs-at-google/), Malte Ubl.
- [Service Level Objectives](https://sre.google/sre-book/service-level-objectives/), Google.
- [Reliable Product Launches at Scale](https://sre.google/sre-book/reliable-product-launches/), Google.
