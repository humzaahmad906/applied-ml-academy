# 11.5 Why Busy Systems Get Slow

A service runs at 95% of its limit. The finance report calls that efficient. The support inbox calls it broken: pages that took a moment last month now take seconds. Nobody changed the code, and no machine is down.

Both reports are right. A machine that is almost always busy is cheap per request, and it makes people wait.

By the end you will be able to:

- work out an average wait, and say when the formula does not apply
- use Little's law to turn a rate and a time into a number of requests in progress
- decide how long a line may get, and what to do when it is full
- run a load test that does not hide the waiting

**You need:** lesson [11.4](04-sums-on-paper.md) for peak rates and machine counts. **Time:** about 2 hours with the lab.

The code is in [`code/queue_lab.py`](../code/queue_lab.py). It needs only plain Python.

## 1. The sum that says all is well

A server needs 100 ms of work for each request, and does one at a time. So it can finish 10 a second. At the busiest hour, 9.5 a second arrive.

In lesson 11.4 we would divide: $9.5 / 10 = 95\%$. The machine is big enough, with 5% to spare. If work takes 100 ms, users should wait 100 ms.

That last step is wrong. It assumes that each request finds the server free. But some requests arrive together, and then all but one must stand in line.

### See it with five requests

Take one server and work of 2 seconds. Five requests arrive in 12 seconds, in two different ways.

**Evenly spaced**, at 0, 3, 6, 9 and 12. Each finds the server free. Every wait is 0.

**Bunched**, at 0, 1, 2, 3 and 12. The server starts them at 0, 2, 4, 6 and 12. So the waits are 0, 1, 2, 3 and 0.

![The same five requests, evenly spaced and bunched](../images/same-load-two-waits.svg)

The load is the same. The average wait went from 0 to $6/5 = 1.2$ seconds. **Waiting comes from uneven arrivals, not only from too much work.**

Look at the gap from 8 to 12. The server was idle for 4 seconds, and that helped nobody. A server cannot save up free time for later.

## 2. Little's law

Before we can work out waits, we need a rule that John Little proved in 1961:

$$
L = \lambda \, W
$$

- $\lambda$ (lambda) is how many requests arrive a second
- $W$ is how long each one stays, on average
- $L$ is how many are inside at the same time, on average

**Why it holds.** Say every request inside pays one cent for each second it stays. Count the money in two ways. By the second: there are $L$ inside on average, so we earn $L$ cents a second. By the request: $\lambda$ arrive each second, and each pays $W$ cents in the end, so we earn $\lambda W$. It is the same money.

It does not matter in which order requests are served, how arrivals are spread, or how many servers there are. The system must only be stable over a long time, so that what goes in also comes out.

**An example.** A chat service gets 174 requests a second at its peak, and each answer takes 10 seconds to write. Then $174 \times 10 = 1{,}740$ answers are being written at the same time. This number, and not 174, decides how much memory you need ([lesson 11.16](../intermediate/16-design-chat-service.md)).

**A second use.** The law holds for any part of a system. Take the server alone, without the line. Each request stays there for its work time $S$, so with one server the share of time it is busy is

$$
\rho = \lambda S \qquad 9.5 \times 0.1 = 0.95
$$

We call $\rho$ (rho) "busy" in the rest of the lesson.

## 3. How long is the wait?

Now a service with random traffic. We assume four things:

1. One server, and one line, first come first served.
2. Arrivals are random and independent. This is called **Poisson** arrivals.
3. Work times are random too, with average $S$. They follow a shape called **exponential**: many short, a few long. Its special property: however long a job has been running, what is left still averages $S$.
4. The average load stays the same for a long time, and $\rho$ is below 1.

> Optional, go deeper: where the formula comes from. The result is $W_q = \frac{\rho}{1 - \rho} \, S$. $W_q$ is the wait before the work starts, $\rho$ is how busy the server is, and $S$ is the average work. You can go straight to the table.

A new request arrives. How many are already inside, waiting or in service? With Poisson arrivals it sees the same as an observer at a random moment: $L$ requests, on average. Each of them needs $S$ more on average. That is true for the one in service too, by the special property. So our request waits

$$
W_q = L \, S
$$

($W_q$ is the wait before the work starts. The $q$ stands for queue.) The total stay is $W_q + S$, so Little's law gives $L = \lambda (W_q + S)$. Put that in:

$$
W_q = \lambda S \,(W_q + S) = \rho \,(W_q + S)
$$

Bring $W_q$ to one side: $W_q (1 - \rho) = \rho S$, and therefore

$$
W_q = \frac{\rho}{1 - \rho} \, S
$$

With $S = 100$ ms:

| Busy | $\rho / (1 - \rho)$ | Average wait | Wait plus work |
|---|---|---|---|
| 50% | 1 | 100 ms | 200 ms |
| 80% | 4 | 400 ms | 500 ms |
| 90% | 9 | 900 ms | 1,000 ms |
| 95% | 19 | 1,900 ms | 2,000 ms |

Read the table from the bottom. The wait depends on what is **left**, the $1 - \rho$ under the line. From 90% to 95%, the free share halves from 10% to 5%, and the wait roughly doubles. From 50% to 55% the same five points hardly matter.

At $\rho = 1$ the formula divides by zero. That is honest: with random arrivals, a server with exactly enough capacity gets a line that grows without limit.

### The slowest users

> Optional, go deeper: the two formulas. Read the paragraph after them in any case. It says why you give limits as "99 of 100".

Under the same four assumptions, there is a known result for the chance to wait longer than $t$:

$$
P(\text{wait} > t) = \rho \, e^{-(1 - \rho)\,t / S}
$$

For the slowest 1 in 100 at 90% busy, set this to 0.01 and solve for $t$:

$$
t = \frac{S}{1 - \rho} \ln\frac{\rho}{0.01} = 1000 \text{ ms} \times \ln 90 = 4{,}500 \text{ ms}
$$

So the average is 900 ms, and one in a hundred waits 4.5 seconds or more, for 100 ms of work. That is what the support inbox sees and the average hides. Give your limits as a percentile, such as "99 of 100 start within one second". Lesson 10.23 (What to write down) explains percentiles.

## 4. Which assumption is wrong for you?

### Work is not always random in that way

Suppose every request needs exactly 100 ms. Or suppose 90% need 50 ms and 10% need 550 ms, which gives the same average: $0.9 \times 50 + 0.1 \times 550 = 45 + 55 = 100$ ms. Is the wait the same?

> Optional, go deeper: how to work out the three waits. Read on at the table.

Repeat the argument, but treat the job in service separately from the line. Let $R$ be what is left, on average, of the job that is running when you arrive. The server is busy with chance $\rho$, so that costs $\rho R$. The line holds $\lambda W_q$ requests by Little's law, and each needs $S$. That costs $\lambda W_q S = \rho W_q$. So $W_q = \rho W_q + \rho R$, and

$$
W_q = \frac{\rho}{1 - \rho} \, R
$$

Only $R$ changes with the kind of work:

- **All equal.** You arrive somewhere in the middle of a job, so half of it is left: $R = 50$ ms.
- **Random (exponential).** $R = 100$ ms, as before.
- **Mixed.** You are more likely to arrive during a long job, because long jobs fill more of the time. Of the 100 ms average, the long ones supply 55. So with chance 0.55 you meet a long job with 275 ms left, and with chance 0.45 a short one with 25 ms left: $0.55 \times 275 + 0.45 \times 25 = 151.25 + 11.25 = 162.5$ ms.

At 80% busy we multiply by 4:

| Work | Average work | Average wait at 80% busy |
|---|---|---|
| all equal | 100 ms | 200 ms |
| random | 100 ms | 400 ms |
| 90% short, 10% long | 100 ms | 650 ms |

A person with a 50 ms request waits 650 ms because of strangers with long ones. So there are two ways to cut waiting without buying anything: limit the longest jobs, or give long jobs a line of their own.

### You have more than one server

Two servers with **one shared line** beat two servers with a line each. With separate lines, a request can wait at one server while the other is idle. Under the same assumptions, the known formula for two servers and one line is

$$
W_q = \frac{\rho^2}{1 - \rho^2} \, S
$$

At 90% busy: $0.81 / 0.19 = 4.26$, so 426 ms. Two separate lines are two single servers at 90%, so 900 ms each.

With more servers the effect grows, because they seldom all happen to be busy at once. So a large service can run at a higher busy share than a small one.

A load balancer in front of machines often has one line **per machine**. Sending each request to the machine with the fewest in progress gets you closer to a shared line than sending them around in a circle.

**A model server is a special case (optional).** It handles many requests in one batch, and the time for each grows with the batch ([lesson 7.18](../../07-llm-applications/intermediate/18-serving-and-cost.md)). So $S$ is not fixed, and our formulas do not hold. The shape does. Find the rate where waiting takes over with a load test.

### Arrivals are not always independent

People arrive on their own, so Poisson is often a fair start. Machines do not. A job that fires at every full hour, a message sent to all users, or clients that all retry together ([lesson 11.7](07-when-parts-fail.md)) make bunches. Then the wait is worse than the formula says.

## 5. How busy should you plan to be?

Lesson 11.4 used 60% and gave no reason. Now we have two.

**Waiting.** Say your limit is 500 ms in total, for 100 ms of work with one server. If it is a limit for the average, the wait may be 400 ms, so you may be 80% busy. If it is for 99 of 100 requests, even 50% is too much. By the formula of the optional part, the slowest 1% then wait $200 \times \ln 50 = 782$ ms or more.

**Losing a machine.** Three machines at 60% carry $3 \times 0.6 = 1.8$ machines of work. If one dies, two must carry it: $1.8 / 2 = 90\%$. That is slow but alive. Start at 70%, and it is $2.1 / 2 = 105\%$. Now the line grows until something breaks. Ten machines at 80% can lose one: $8 / 9 = 89\%$.

So there is no single right number. Work that nobody waits for, such as a nightly job, can run close to 100%.

## 6. When there is too much

So far $\rho$ was below 1. Now 12 requests a second arrive at a server that can do 10.

The line grows by 2 every second. After ten minutes it holds $2 \times 600 = 1{,}200$ requests, and a new one waits $1{,}200 / 10 = 120$ seconds. Nobody waits two minutes for a page. They leave, and the server does not know. **It works at full speed on answers that nobody will read.**

It also does not end when the rush ends. Suppose traffic falls to 8 a second. The line now shrinks by 2 a second, so it needs another 600 seconds. Ten minutes of overload cost twenty minutes of bad service.

### Put a limit on the line

If a user will wait 2 seconds and the server does 10 a second, place 21 in the line is worthless:

$$
\text{longest useful line} = \text{patience} \times \text{rate} = 2 \times 10 = 20
$$

When the line is full, **refuse** new requests at once, with a clear "busy, try later". In HTTP this is status 503, or 429 if this one client sends too much. In the overload above:

- Without a limit, the line passes 20 after about 10 seconds. From then on, new users wait too long, and nearly all get nothing.
- With a limit, 2 of every 12 are refused, which is 17%. The other 83% wait about 2 seconds. Some wait a little longer, because the work in front of them happens to be long. If 2 seconds is a hard limit, make the line shorter than 20.

This is called **load shedding**. It feels like failing, and it fails fewer people.

The limit is a trade. A very short line refuses requests that it could have served a moment later. Google's site reliability book advises short lines for steady traffic, longer ones when load comes in bursts ([Queue management](https://sre.google/sre-book/addressing-cascading-failures/), read 23 December 2026).

Often you can do better than a flat refusal. Refuse the least important work first. Or do less for each request: a shorter answer, a smaller model, fewer items to rank.

Adding machines automatically helps, but not at once. If a new server needs 5 minutes to load its model, and 2 requests too many arrive each second, 600 are waiting when it opens.

## 7. Build it

For each request we need one fact: when is the first server free?

```python
def simulate_queue(arrivals, service, servers):
    free_at = [0.0] * servers                      # a heap: the server that is free first is on top
    waits = []
    for arrived, work in zip(arrivals, service):
        start = max(arrived, free_at[0])
        waits.append(start - arrived)
        heapq.heapreplace(free_at, start + work)
    return waits
```

A **heap** is a list that always keeps its smallest item in front. `free_at` holds, for each server, the moment it becomes free. A request starts at the later of two times: its arrival, or that first free moment.

Try the function on the two cases of section 1, and compare the result with the figure.

`poisson_arrivals` draws random gaps with `rng.expovariate(rate)`. Independent gaps of this kind give Poisson arrivals. `simulate_limited` adds the limit from section 6. It returns `None` for a refused request, so that you cannot average it in by accident.

Two traps. A simulation begins with no line, so its first waits are too short: the lab throws away the first 2,000 seconds. And at 95% busy, waits come in long waves, so one run may show mostly luck. That is why each setting runs with five seeds, and you see the lowest and the highest result.

## 8. The experiments

> Run it yourself: `python code/queue_lab.py`

**1. How busy.** One server with random work, at 50, 80, 90 and 95%. The average should lie near the formula. If it does not at 50%, look for a mistake. If the five runs lie far apart at 95%, that is what a nearly full system is like. One test of a real one is just as unreliable.

**2. How many servers.** 1, 2 and 10 servers with a shared line, and the same load for each server. Compare the slowest 1% as well as the average. If 10 servers wait far less, then sharing pays.

**3. Even or uneven work.** Same average, same load, three kinds of work. The formula gives 200, 400 and 650 ms. Look at the middle wait too. If it moves less than the average, the difference is mostly in the tail.

**4. A limit on the line.** Ten minutes with 12 requests a second and room for 10. It compares no limit, a limit of 20 and a limit of 5. A limit helps if the share that started within 2 seconds goes up. If a limit of 5 refuses more and does not start more in time, it is too strict.

In this simulation, servers never get slower under load, and users never retry. Real ones do both.

## 9. Test the real thing

To find your own numbers, send traffic and measure. Most mistakes come from *how* the traffic is sent.

Many simple tools work like this: 50 pretend users each send a request, wait for the answer, and send the next. This is a **closed** test. If the server gets slow, the pretend users slow down with it. Real users do not wait for each other. For them you need an **open** test, which sends at a fixed rate, whatever the server does.

**The difference by hand.** We test a server for 100 seconds. Normally it answers in 10 ms. In the middle it freezes for 10 seconds.

- *Closed, one user, ten requests a second.* About 900 requests are fast, and **one** is slow, because the user was stuck behind it. One in 900 is 0.1%. The slowest 1% looks perfect.
- *Open, one request every 100 ms.* 1,000 requests are sent, and 100 of them arrive during the freeze. The first waits 10 seconds, the next 9.9, and so on. The slowest 5% wait 5 seconds or more.

The closed test missed 99 of the 100 people who suffered. This mistake is called **coordinated omission**.

[k6](https://grafana.com/docs/k6/latest/using-k6/scenarios/executors/constant-arrival-rate/) is a common tool that can send at a fixed rate (page read 23 December 2026):

```javascript
import http from 'k6/http';

export const options = {
  scenarios: {
    peak: {
      executor: 'constant-arrival-rate',
      rate: 50,                 // start 50 requests every timeUnit
      timeUnit: '1s',
      duration: '10m',
      preAllocatedVUs: 100,
      maxVUs: 1000,
    },
  },
};

export default function () {
  http.get('http://localhost:8000/search?q=drill');
}
```

A VU is a virtual user. By Little's law you need about rate times answer time: 50 a second at 2 seconds each is 100 of them. If k6 runs out of users, it cannot keep the rate, and it reports `dropped_iterations`. Then the test is not open any more, so check that number first.

**How to run the test.** Write the limit down first, for example "99 of 100 within 800 ms, no errors". Hold each rate for several minutes, then raise it: 50, 60, 70. The last rate that passed is the tested limit of one machine, the `per_machine` of lesson 11.4. Use requests like your real ones. If they are all the same size, or all hit the cache, you measure the lucky case.

## 10. Where it breaks

**Averages over the wrong time.** "40% busy today" can be 100% busy at noon.

**The line you cannot see.** Requests wait in the load balancer, in the web server, in the pool of database connections. A server that measures only its own work reports 100 ms while users wait 2 seconds. Measure from the moment a request arrives, and record the wait separately.

## Exercises

**1. By hand.** Each request needs 3 seconds of work. Requests arrive at 0, 1, 5, 6 and 20. What are the waits, with one server and with two?

**2. Little's law.** A service gets 40 requests a second and holds 12 in progress on average. How long does a request stay? How many will be in progress if you add a check that takes 0.2 seconds?

**3. Use the formula.** Work takes 20 ms, and 40 requests a second arrive at one server. How busy is it, and what is the average wait? Traffic grows by 20%. What happens?

**4. Choose (optional, section 4).** One server handles 50 requests a second that take 5 ms, and one a second that takes 400 ms. Work out how busy it is and how long the average wait is. Then propose a change.

<details>
<summary>Answers</summary>

**1.** One server: work starts at 0, 3, 6, 9 and 20, so the waits are 0, 2, 1, 3 and 0. Two servers: starts at 0, 1, 5, 6 and 20, so nobody waits.

**2.** $W = L / \lambda = 12 / 40 = 0.3$ seconds. With the check, 0.5 seconds, so $40 \times 0.5 = 20$ in progress.

**3.** Busy: $40 \times 0.02 = 0.8$. Wait: $4 \times 20 = 80$ ms. With 48 a second it is 0.96 busy, and the wait is $24 \times 20 = 480$ ms. Six times as long, for 20% more traffic.

**4.** Busy: $50 \times 0.005 + 1 \times 0.4 = 0.25 + 0.4 = 0.65$. You meet a long job with chance 0.4 and a short one with chance 0.25. What is left is 200 ms or 2.5 ms: $\rho R = 0.4 \times 200 + 0.25 \times 2.5 = 80.6$ ms. The wait is $80.6 / 0.35 = 230$ ms, for work of 5 ms. Move the long requests to their own server. The short ones are then 25% busy and wait $0.625 / 0.75 = 0.8$ ms. The cost is a second server that is 60% idle.

</details>

## Check yourself

<details>
<summary>Why is refusing 17% of requests better than accepting all of them?</summary>

In an overload the line grows until everyone waits longer than they are willing to. Then the server spends its time on answers nobody reads. A short line keeps the accepted ones useful.
</details>

<details>
<summary>Your load test shows a perfect slowest 1%, and users complain. What do you check first?</summary>

Whether the tool sends at a fixed rate. If it waits for each answer before it sends the next request, it leaves out most of the requests that would have waited.
</details>

## Summary

- Waiting comes from uneven arrivals and uneven work, long before the machine is full.
- Little's law, $L = \lambda W$, turns a rate and a time into a number in progress. It holds for any stable system.
- With one server and random work, the average wait is $\rho / (1 - \rho)$ times the work: 1, 4, 9 and 19 times at 50, 80, 90 and 95% busy.
- Give every line a limit, and refuse the rest quickly. Load test at a fixed rate.

**Next: [11.6 Caches](06-caches.md).** The cheapest way to make a system less busy is not to do the work twice. It also creates a new way to fall over.

## Further reading

- John D. C. Little, [*Little's Law as Viewed on Its 50th Anniversary*](https://people.cs.umass.edu/~emery/classes/cmpsci691st/readings/OS/Littles-Law-50-Years-Later.pdf) (2011). The history and the uses of the law, by its author.
- Mor Harchol-Balter, [*Performance Modeling and Design of Computer Systems*](https://www.cs.cmu.edu/~harchol/PerformanceModeling/book.html). The full theory.
- Schroeder, Wierman and Harchol-Balter, [*Open Versus Closed: A Cautionary Tale*](https://www.usenix.org/conference/nsdi-06/open-versus-closed-cautionary-tale) (2006). Why the way you send test traffic changes the result.
