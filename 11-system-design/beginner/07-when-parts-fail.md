# 11.7 When Parts Fail

A shop's page shows a product, its price, and a row called "you may also like". One evening, the small service behind that row becomes slow. It is the least important part of the page. Ten minutes later nobody can buy anything.

Then somebody repairs the small service. The shop stays down.

The evening is made up, but both halves of it can be shown with sums. The first half is about waiting for a slow part. The second is about what everyone does when they get no answer.

By the end you will be able to:

- work out how often a system of several parts is up
- keep one slow part from taking down the rest
- show with a sum why retries can hold a system down, and limit them
- pass a deadline along, and stop calling a service that fails
- design a fallback that works when it is needed

**You need:** lessons [11.5](05-queues.md) and [11.6](06-caches.md). Lesson 1.29 (Calling an API that fails) teaches timeouts and random waits for one client. Here we look at the whole system. **Time:** about 2 hours with the lab.

The code is in [`code/failure_lab.py`](../code/failure_lab.py). It needs only plain Python.

## 1. Slow is worse than down

The shop has 50 workers. Each handles one page at a time. At 100 pages a second and 0.1 seconds each, Little's law gives $100 \times 0.1 = 10$ busy workers. There is plenty of room.

Now the helper answers after 30 seconds and not after a few milliseconds. One page in five needs it. Those 20 pages a second each hold a worker for 30 seconds, so they would need

$$
20 \times 30 = 600 \text{ workers}
$$

There are 50. The 40 free ones are gone after about $40 / 20 = 2$ seconds. After that, every worker waits for the helper, and pages that never needed it wait in line.

If the helper had been *down*, each call would have failed at once, and the page would have appeared without the row. **A dead service costs you one feature. A slow one costs you everything that waits for it.**

Two repairs:

**A timeout.** With a limit of 0.5 seconds, the slow pages need at most $20 \times 0.5 = 10$ more workers. We are at 20 of 50, and alive.

**A limit for each helper.** Allow at most 15 workers to wait for this helper at the same time. Number 16 gets "not available" at once. Then the worst helper can take 15 workers, whatever happens. This is called a **bulkhead**, after the walls that keep a hole in a ship from flooding all of it.

How long should the timeout be? Start from the helper's own times. Amazon's engineers choose how many good answers they accept to lose, such as 0.1%, and take the time that 99.9% of the answers meet ([Timeouts, retries and backoff with jitter](https://aws.amazon.com/builders-library/timeouts-retries-and-backoff-with-jitter/), read 23 December 2026). Then check that number with the sum above.

## 2. How often is it up?

**Availability** is the share of time, or of requests, in which a part works. 99.9% of a month of 730 hours leaves 0.73 hours, or 44 minutes, of failure.

### Parts in a row

A page needs five services, and each is up 99.9% of the time. If they fail independently, all five are up with chance

$$
0.999^5 = 0.995
$$

That is 99.5%, or 3.6 hours a month. Each team kept its promise, and the page fails five times as often as any of them. For small failure rates you can simply add: $5 \times 0.1\% = 0.5\%$.

This also shows the value of a page that can do *without* a part. If two of the five are optional, the page needs only three, and the sum falls to 0.3%.

### Copies

Now two copies of one service, each up 99%. One is enough. Both are down with chance $0.01 \times 0.01 = 0.0001$, so the pair is up 99.99%.

This sum is true **only if the copies fail independently**. They seldom do. They run the same code, read the same settings, use the same network, and get the same bad update. Say each copy is down 1% of the time, and a tenth of that comes from a cause that hits both: 0.1% of the time. Then the pair is down at least 0.1%, plus the rare case that both have their own fault at once, about $0.009 \times 0.009 = 0.008\%$. That makes 99.89%, not 99.99%. The shared cause is more than nine tenths of what is left.

So a third copy hardly helps here. What helps is to remove shared causes: change one copy at a time, keep them in different buildings, and do not let both depend on the same single database.

### Many calls for one page

A search page asks 100 machines at the same time, and must wait for the last one. Each call is slow 1% of the time. The page is quick only if all are quick:

$$
1 - 0.99^{100} = 63\%
$$

A slow case that is rare for one machine is normal for the user. The example is from *The Tail at Scale* by two Google engineers. Their repairs:

- **Do not wait for everyone.** Show the results of 97 machines, if a slightly worse list is acceptable.
- **Ask twice, late.** If an answer has not come after a short time, send the same call to a second copy, and use whichever is first. In a benchmark of theirs, doing this after 10 ms took the slowest 1 in 1,000 from 1,800 to 74 ms, for 2% more calls ([paper](https://www.barroso.org/publications/TheTailAtScale.pdf), 2013). It only works for calls that are harmless to repeat, and only when there is room for the extra calls. In an overload it makes things worse.

## 3. Why the shop stayed down

The helper is fixed, and the shop still fails. To see why, look at one service with these numbers:

- it can do 100 calls a second
- it gets 80 new requests a second
- callers wait 1 second, then give up and try again, three tries in total

On a normal day it is 80% busy. Then it freezes for ten seconds. The callers give up and try again, and $80 \times 10 = 800$ requests, plus their repeats, pile up. The freeze ends, and the service works at full speed again.

It starts at the front of the line. That call is many seconds old, and its caller has left. The service does the work anyway, because nobody told it. When it reaches newer calls, they are too old as well. So every call fails, so every request is sent three times:

$$
80 \times 3 = 240 \text{ calls a second, for a service that can do } 100
$$

![Calls a second: normal, with three tries, and with a retry budget](../images/retry-load.svg)

The line grows by 140 every second. The service is healthy, busy, and useless, and nothing in this picture gets better with time. The freeze *started* the failure. The retries *keep* it going. Researchers call this a **metastable failure**: the cause is gone, and the system stays down until somebody cuts the load ([Bronson et al.](https://sigops.org/s/conferences/hotos/2021/papers/hotos21-s11-bronson.pdf), 2021).

When can it happen? When everything fails, the load is tries × rate. The service can only work its way out if that stays below its limit:

$$
\text{tries} \times \text{rate} < \text{limit}
$$

With three tries, this service is safe only below $100 / 3 = 33$ new requests a second. At 80 it runs well every day, and one bad moment is enough.

**Random waits do not solve this.** They are right for a short problem, because the callers do not come back all together. But a retry that comes later is still a retry. If all calls keep failing, each request still costs three.

**Layers multiply.** The browser tries three times, the web server tries three times for each of those, and the service tries three times at the database. One click can become $3 \times 3 \times 3 = 27$ database calls. So retry in one layer only.

## 4. Four repairs

### A retry budget

Limit retries as a share of the traffic, not only per request. Each new request puts 0.1 of a coin in a jar. Each retry takes one whole coin. If the jar is empty, there is no retry, and the error goes up.

When few calls fail, there are always enough coins, and retries do their job. When everything fails, retries stop at 10% of the traffic: $80 + 8 = 88$ calls a second. That is below 100, so the service gets out by itself. Google's site reliability book describes such a limit of 10% for each client ([Handling overload](https://sre.google/sre-book/handling-overload/), read 23 December 2026).

### Deadlines that travel

The service wasted its time because it did not know that the callers had left. So tell it. The first server decides how long the whole answer may take. Each call carries the time that is **left**.

By hand: the page has 1,000 ms. The web server uses 100 and calls service A with "900 left". A works for 300 ms. It keeps 50 ms to put its own answer together, and calls B with "550 left". If B sees that its work needs 600 ms, it refuses at once, and A still has time for something else.

Without this, B would use its own limit of, say, 2 seconds, and work for more than a second for a page that is long gone.

Send the time left, not a time of day. Clocks on two machines never agree exactly. And check it **before the work starts**, because a call may have used up its time in the line.

### A switch

If the last calls to a service all failed, the next one will probably fail too. Each attempt costs you a worker for the length of the timeout, and costs the service some of the room it needs to recover. A **circuit breaker** counts failures and stops calling for a while:

- **Closed:** calls go through. After 5 failures in a row, it opens.
- **Open:** calls are refused at once, without using the network. After 10 seconds, it tests.
- **Test:** exactly one call goes through. If it works, the breaker closes. If not, it stays open for another 10 seconds.

```python
def allows(self):
    if self.opened_at is None:
        return True
    if not self.testing and self.clock() - self.opened_at >= self.rest:
        self.testing = True                    # exactly one test call
        return True
    return False
```

The word "one" matters. If everybody tests at the same moment, the service that just stood up is knocked down again.

A breaker has costs. It is a second way for your system to behave, it is rarely used, and so it is rarely tested. If one of ten copies is broken, a single breaker for all ten may cut off the nine good ones. Amazon's article prefers the retry limit for such reasons. So use timeouts and budgets everywhere, and a breaker where a slow helper holds something scarce.

### A limit on the line

This is the repair from lesson 11.5. A service that refuses what it cannot finish in time spends its work on calls that still count. Google's book on [cascading failures](https://sre.google/sre-book/addressing-cascading-failures/) treats all of these together.

If you are already in the bad state, none of this helps quickly. Then cut the load by hand: turn away most of the traffic, let the line empty, and let users back in steps. Write down how to do this before you need it.

## 5. What users see instead

After a timeout, a refusal or an open breaker, your code holds an error. What now? A **fallback** is a second, simpler way to give a useful answer.

| Part that fails | Fallback | What the user notices |
|---|---|---|
| "you may also like" | leave the row out, or a fixed list of popular items | almost nothing |
| ranking model for search | order from the keyword search | a worse order |
| language model that writes the answer | show the documents that were found | must read for themselves |
| fraud check | simple rules, and a limit on the amount | large payments must wait |
| permission check | none. Refuse | "try again later" |

The last two rows differ from the others. When in doubt, should the system allow or refuse? For a fraud check, allowing costs stolen money and refusing costs customers. This is not a question for an engineer at three in the morning. Ask the owner of the product while all is quiet, and write the answer down.

### A fallback that does not depend on the failed part

The classic mistake: the ranking service is down, so we show the popular items. The list of popular items comes from the same database that took down the ranking service. Now both fail together.

For every fallback, ask three questions:

1. **What does it need?** List its database, network, login service and settings. If one of them is also needed by the main path, it is not a fallback for that failure. The safest one needs nothing: a file that is already on the machine.
2. **Can it carry the full load?** It runs for 1% of requests on a normal day and for 100% on the bad day. The empty cache in lesson 11.6 was exactly this problem.
3. **When did it last run?** Code that never runs is probably broken. Send a small share of real traffic through it every day, or switch over on purpose once a month.

Amazon's engineers go further and [mostly avoid fallbacks](https://aws.amazon.com/builders-library/avoiding-fallback-in-distributed-systems/) in their systems, for these reasons. They prefer to make the main path stronger, for example with several copies in use all the time. The simplest fallback has few of these problems: do less, and leave out the row.

### A second region (optional)

> Optional, go deeper. You can skip this now and come back in Intermediate.

A cloud region is a group of sites in one area. The largest fallback is a copy of the whole service in another one. How long a switch takes, and how data gets there, is the subject of [lesson 9.39](../../09-cloud-kubernetes/advanced/39-losing-a-region.md). Here is the design question: is it worth it, and what should stand there?

An example. At peak the service needs 6 GPU machines at \$2 an hour. Being down costs \$20,000 an hour, and we fear 4 hours a year without our region, so \$80,000.

| In the second region | Costs a year | On the bad day |
|---|---|---|
| Files only, no machines | almost nothing | start 6 machines, if there are any to rent |
| 2 of 6 machines, running | $2 \times 2 \times 8{,}760 = \$35{,}040$ | a third of the traffic at once |
| All 6, both regions in use | $6 \times 2 \times 8{,}760 = \$105{,}120$ | everything |

The full copy costs more than it can save. Two machines pay for themselves if they save at least $35{,}040/80{,}000 = 44\%$ of the loss. A third of the traffic is 33%, so that alone is not enough. The rest must come from simple answers, and from machines that start during the four hours.

But look at the moment of the switch. Six machines' worth of traffic arrives at two. That is the overload of section 3, and the healthy region falls too. So the small copy needs a rule written in advance: take a third of the requests, give the rest the simple answer from the table above, and let more in as machines start. A GPU machine is slow to start, because it must load the model first.

Now ask the three questions from above. A model service often shares more than it seems:

- **The same release.** A bad model sent to both regions at once takes down both. Release to one, wait, then to the other.
- **The same outside provider.** If both regions call one hosted language model, you have two front doors to one house.
- **Different versions.** New model here, old search index there: the answers are wrong and no alarm rings. Move the model, its index and its settings as one package.

Send a little real traffic to the second region every day. Otherwise you will learn on the bad day that it lacks a password.

### Count it as a failure

A page with a fallback returns status 200. Every chart is green. The model could be gone for a week, and nobody would know. So record **which path** each answer took, show its share, and raise an alarm on it.

Models have a quiet version of this. A feature service does not answer, the code fills in 0 or the average, and the model returns a normal-looking score from made-up inputs. That is a fallback nobody designed. Either train and test the model with missing values, or switch to rules. And count it.

## 6. The simulation

The lab plays the story of section 3. `simulate` keeps a list of future events in order of time: a call is sent, a call is finished, a caller gives up. It takes the next event, changes the state, and may add new events. This is called a discrete-event simulation.

The heart is what happens when a caller gives up:

```python
elif kind == "give up" and not answered[request] and attempt + 1 < rules.tries:
    if rules.budget is None or tokens >= 1:
        if rules.budget is not None:
            tokens -= 1
        pause = rng.uniform(0, rules.wait * 2 ** attempt)
        heapq.heappush(events, (now + pause, next(order), "send", (request, attempt + 1)))
```

What is *not* there is the point: the old call stays in the line. Only `skip_late` lets the service drop calls that it cannot finish in time.

> Run it yourself: `python code/failure_lab.py`

**1. Six rules, one trouble.** The service has room for 100 calls a second and gets 80 requests. From second 60 to 70 its work takes ten times as long. We compare: never retry, three tries at once, random waits, random waits with a budget, dropping late calls, and all repairs. Every rule gets the same arrivals, with five seeds. "Never retry" is the honest baseline.

Read the columns from left to right. In the first, before the trouble, all rules should look alike. If one does not, its settings are wrong. The last column of answers is the important one: the final minute, long after the trouble ended. A rule with a low share there is stuck. If random waits do no better than retrying at once, you see the sum of section 3 at work. If "never retry" does as well as the best rule, retries bought nothing in this kind of failure.

**2. Other loads.** The same trouble at 30 to 90 requests a second, with three tries at once. Our sum says that the line is safe below 33. Look for the place where the final minute changes. The sum assumes that *every* call fails, so do not expect a sharp edge.

**3. Many calls for one page.** The formula of section 2 beside a simulation, and what a second copy of each slow call does. The simulated copies are independent, which is the kind case.

The lab has one service and callers with identical patience. It shows which rules can get stuck, not which settings your system needs.

## 7. The failure plan

Every design case in this course has a failure plan. Here is the form, filled in for the shop.

| What fails | How we notice | What users see | What happens by itself | Who acts |
|---|---|---|---|---|
| helper is slow | share of timeouts above 5% for 5 minutes | page without the row | timeout 0.5 s, at most 15 workers, breaker | its team, next morning |
| price database is slow | slowest 1% above 1 s | "busy" for some | line limit, retry budget 10% | on call, now |
| cache is empty | misses above 30% | slower pages, some refused | limit of 300 a second at the database | on call, restarts in steps |
| bad update everywhere | errors rise within minutes of a release | errors | release stops at the first machines | on call, goes back |

The numbers are examples. Three rules make such a table useful. Each row has a sign that a machine can measure. Each row says what *users* see, not what servers do. And each row is tried once, on purpose, on a quiet day with everyone at their desk: slow the helper down by hand, and watch. How to run a real incident is in lesson 10.28 (The bad Monday).

## Exercises

**1. By hand.** A page needs a login service (99.95%), a database (99.9%) and a payment service (99.5%). How often is it up, and how many hours a month is it down? Which one do you improve first?

**2. Workers.** A service has 40 workers and gets 60 requests a second at 0.2 seconds each. Half of the requests call a helper, which now hangs. What is the longest timeout that keeps the service alive? (Count the helper's wait on top of the 0.2 seconds.)

**3. Stuck or not?** A service can do 500 calls a second and gets 150 new requests. Callers make 4 tries. Can it get stuck? What is the most tries you would allow? What does a budget of 20% give?

**4. Find the fault.** "If the language model does not answer within 10 seconds, we ask a second model from the same provider, also with 10 seconds. The web page gives up after 12 seconds."

**5. Write one.** Take a system you know. Write three rows of the failure plan for it, and mark each fallback that shares something with the part it replaces.

<details>
<summary>Answers</summary>

**1.** Add the failures: $0.05 + 0.1 + 0.5 = 0.65\%$, so about 99.35%, and $0.0065 \times 730 = 4.7$ hours. The payment service causes most of it. If payments can be taken later, it does not need to be in the row at all.

**2.** Normal work holds $60 \times 0.2 = 12$ workers. That leaves 28. With 30 calls a second to the helper, $30 \times T < 28$, so $T$ must be below 0.93 seconds. That would be 100% busy. Choose about half of it.

**3.** $4 \times 150 = 600$, more than 500, so yes. Three tries give 450. That is below the limit, but 90% busy, so two is better. A budget of 20% gives at most $150 \times 1.2 = 180$ calls.

**4.** The second try can never help. After 10 seconds only 2 are left before the page gives up, but the call may use 10. The two models also share a provider, a network and an account, so they may fail together. Give the first call about 6 seconds, pass on the time left, and use a fallback that does not need the provider.

**5.** Check that each row names something a machine can measure.
</details>

## Check yourself

<details>
<summary>Why can a slow helper do more damage than a dead one?</summary>

A dead one fails at once and frees the worker. A slow one holds the worker until the timeout, and soon no workers are left for anything else.
</details>

<details>
<summary>The cause of an outage was fixed an hour ago, and the system is still down. What do you suspect?</summary>

Load that the failure itself creates: retries, or work on calls whose callers have left. Compare the calls that arrive with the new requests. Then cut the load until the line is empty.
</details>

<details>
<summary>Two copies at 99% each. When is 99.99% wrong?</summary>

When something can take down both: the same update, the same database, the same building. Then the shared cause sets the limit.
</details>

## Summary

- Little's law shows how a slow part eats all workers. Use a timeout, and a limit on workers for each helper.
- Needed parts add up their failures. Copies help only against causes they do not share.
- With many calls for one page, rare slowness becomes normal.
- If tries × rate is above the limit, one bad moment can keep a system down. Use a retry budget, and retry in one layer.
- Pass on the time left, and refuse work that cannot be finished.
- A fallback must not need the failed part, must carry the full load, and must run regularly. Count each use as a failure.

**Next: [11.8 Project 1: Design a Website for a Ferry Company](08-project-ferry.md).** You have the page, the parts, the sums and the failure plan. Now a ferry company needs all four, and a storm is coming.

## Further reading

- Dean and Barroso, [*The Tail at Scale*](https://research.google/pubs/the-tail-at-scale/) (2013).
- Bronson et al., [*Metastable Failures in Distributed Systems*](https://sigops.org/s/conferences/hotos/2021/papers/hotos21-s11-bronson.pdf) (2021).
- Google, [*Addressing Cascading Failures*](https://sre.google/sre-book/addressing-cascading-failures/).
