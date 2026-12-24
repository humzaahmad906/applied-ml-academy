# 9.29 Capacity and Promises

*Example:* the shop opens in a second country on Monday. The autoscaler may go up to 30 pods, so everybody is calm. On Monday at nine, 12 pods are Pending. The account may not start more machines, and the request for a higher limit takes days.

An autoscaler moves only inside limits that somebody chose months before. This lesson is about choosing them.

By the end you will be able to:

- work out what one pod and one node really carry
- plan for the loss of a zone, and say what that costs
- find the date on which you must order
- name the limit that stops you first
- use the error budget to decide what to work on

**You need:** Little's law and the load test ([9.7](../beginner/07-running-a-service.md)), nodes and requests ([9.20](../intermediate/20-scheduling-and-gpus.md)), the autoscaler ([9.21](../intermediate/21-autoscaling.md)), the error budget ([9.25](../intermediate/25-logs-metrics-traces.md)) and the bill ([9.28](28-cloud-bills.md)). **Time:** about 2.5 hours. **Cost:** none.

The code is in [`code/capacity_lab.py`](../code/capacity_lab.py). It was checked on the example of this lesson only. The load test has not been run. All loads, limits and prices are examples. Sources were read on 24 December 2026.

## 1. Three questions

A **capacity plan** answers three questions:

1. What does one pod carry?
2. How much is needed at the peak, and when will that be more than we have?
3. What stops us first?

Lesson [11.4](../../11-system-design/beginner/04-sums-on-paper.md) goes from users to a peak. Here the peak is given: **120 requests a second** for the service `shop`. The average over the month is 50.

## 2. One pod

A request burns 50 ms of processor time. A pod asks for half a core, and we want it to use 60% of that:

$$
\frac{0.5 \times 0.6}{0.05} = 6 \text{ requests a second}
$$

Why not 100%? Because waiting time climbs steeply when a machine is nearly full (lesson [11.5](../../11-system-design/beginner/05-queues.md)), and because a new pod comes late (lesson 9.21). The 60% is a choice. Choose less if traffic jumps, more if the work may wait in a queue.

Now **measure**, because the sum leaves things out. The web server needs processor time too, and real requests are not all alike. Raise the rate in steps until the slow requests get much slower. Plan with 60% of the highest rate that the pod could keep up. Section 9 does this for one copy.

If the sum and the test disagree, believe the test, and find out why.

## 3. One node

A node is not all yours. The kubelet, the system and a safety margin take a part. What is left is called **allocatable**, and only that can be booked. The Kubernetes page has an example in which a node with 16 CPUs and 32 GiB has [14.5 CPUs and 28.5 GiB left](https://kubernetes.io/docs/tasks/administer-cluster/reserve-compute-resources/).

Our example node has 4 cores, and 3.5 are free for us:

$$
\left\lfloor \frac{3.5}{0.5} \right\rfloor = 7 \text{ pods}
$$

The brackets mean "round down". Read the real numbers with `kubectl describe node NAME`, under `Allocatable` and `Allocated resources`.

## 4. The peak, and a lost zone

120 requests a second need $120 / 6 = 20$ pods. Three nodes have $3 \times 7 = 21$ places. So three nodes are enough, one in each zone.

Then a zone fails, at the peak. Two nodes are left, with 14 pods, and they carry $14 \times 6 = 84$. The other 36 requests a second are beyond the plan. Squeezed in, they push each pod to $120 / 14 = 8.6$ requests a second, 86% of its half core. The room for bunches and growth is gone, for as long as the zone is away.

You could hope to start a new node in another zone. But everybody else does the same in the same minute, and quota is not capacity (lesson [9.9](../beginner/09-renting-machines.md)). So plan with what already runs. **How many nodes on three zones still carry 120 after losing *any* zone?** Try it on paper first. The worst case is the loss of the fullest zone.

| Nodes | In each zone | Left in the worst case | Requests a second |
|---|---|---|---|
| 3 | 1, 1, 1 | 2 nodes, 14 pods | 84 |
| 4 | 2, 1, 1 | 2 nodes, 14 pods | 84 |
| 5 | 2, 2, 1 | 3 nodes, 21 pods | 126 |
| 6 | 2, 2, 2 | 4 nodes, 28 pods | 168 |

Four nodes cost more than three and are no safer. Five are enough today.

In code, with nodes spread as evenly as possible:

```python
def spread(nodes, zones):
    return [nodes // zones + (zone < nodes % zones) for zone in range(zones)]

def left_after_zone(nodes, zones):
    return nodes - max(spread(nodes, zones))
```

`nodes_needed` adds one node at a time until the ones that are left have room for all pods.

### What the promise costs

At an example price of \$0.10 an hour, one node costs \$73 a month. Two more nodes cost \$146, and three cost \$219. That is the price of surviving a lost zone.

Is it worth it? Suppose a zone is away for 4 hours in a year, at busy times. Five nodes cost $12 \times 146 = 1{,}752$ dollars more each year than three. So they pay if an hour of a half-working shop costs more than $1{,}752 / 4 = 438$ dollars. An internal tool that colleagues can miss for a morning may be below that. Then write down "we do not survive the loss of a zone", and let its owner sign it. That is a good plan too.

### Room is not the same as pods

Five or six nodes give *room* for 20 pods after the loss. They do not give the pods at once. Check two things:

- **Are the pods spread?** If you say nothing, the scheduler only [prefers to spread them over zones](https://kubernetes.io/docs/concepts/scheduling-eviction/topology-spread-constraints/). Most of them can still end up in one. Ask for it with `topologySpreadConstraints`, and look with `kubectl get pods -o wide`.
- **What happens in the first minutes?** When a node goes silent, Kubernetes by default leaves its pods bound to it for [5 minutes](https://kubernetes.io/docs/concepts/scheduling-eviction/taint-and-toleration/) before it replaces them. If 20 pods are spread 7, 7 and 6, then 13 are left. Each gets $120 / 13 = 9.2$ requests a second and needs $9.2 \times 0.05 = 0.46$ core, which is 92% of what it asked for. For some minutes that may do. If not, run 30 pods all the time, 10 in each zone.

## 5. Growth, and the day of the order

If the load grows by the share $g$ each month, then after $n$ months it is $\text{now} \times (1+g)^n$. Set that equal to the limit and solve for $n$:

$$
n = \frac{\ln(\text{limit} / \text{now})}{\ln(1 + g)}
$$

Say that the shop grows by 6% a month.

- Five nodes carry 126: $\ln(126/120) / \ln(1.06) = 0.8$ months.
- Six nodes carry 168: $\ln(168/120) / \ln(1.06) = 5.8$ months.

So five is right today and wrong next month. Take six.

**But 5.8 months is not your date.** Suppose the budget covers six nodes. More needs a new approval, perhaps a contract and a higher quota, and together that takes 2 months. Then the last day to decide is $5.8 - 2 = 3.8$ months from now.

How long does an order take? Ask for each part. AWS, for example, says that smaller quota increases are [usually approved automatically](https://docs.aws.amazon.com/servicequotas/latest/userguide/request-quota-increase.html), while larger ones go to its support team and take time.

### Growth is a guess

So work out three:

| Growth a month | Six nodes are full after | Decide by month |
|---|---|---|
| 3% | 11.4 | 9.4 |
| 6% | 5.8 | 3.8 |
| 10% | 3.5 | 1.5 |

Put the **early** date in the calendar, and compare the three lines with the real peak every month. Do not buy on the early date without looking: on that day you look and decide.

What should make you order earlier? A launch, a large new customer, a second country. These are steps, not growth, and no formula finds them. Ask the people who plan them.

### How much should you order?

Enough to last until the next order is comfortable. For one year at 6%:

$$
120 \times 1.06^{12} = 241 \text{ requests a second}, \qquad \lceil 241 / 6 \rceil = 41 \text{ pods}
$$

With a zone gone, that takes nine nodes: three in each zone, six left, 42 places. Keep the 9 in mind for the next section.

## 6. What stops you first?

So far we counted processors. A request also needs memory, an address, a connection. Turn **every limit into the same unit**, requests a second, and the smallest one is your real capacity.

The other example numbers: a node has memory for 10 of our pods. A tenth of the requests also needs a second model on a GPU. There are three GPU nodes with one GPU each, one per zone, and a GPU answers 15 requests a second. After that Monday the quota was raised to 32 cores. The database accepts 100 connections from this service, and each pod opens 5.

| Limit | What we have | All zones up | One zone gone |
|---|---|---|---|
| Processor | 6 nodes with 7 pods | 252 | 168 |
| Memory | 6 nodes with 10 pods | 360 | 240 |
| GPUs | 3, for a tenth of the requests | $3 \times 15 / 0.1 = 450$ | 300 |
| Most nodes the autoscaler may start | 8 nodes | 336 | 210 |
| Quota of the account | 32 cores, so 8 nodes | 336 | 210 |
| Addresses | 59 usable, so 7 nodes | 294 | 168 |
| Connections of the database | $100 / 5 = 20$ pods | **120** | **120** |

**One zone gone.** We use the same rule everywhere: the fullest zone fails and no new machine can be had. Eight nodes stand 3, 3 and 2, so five are left: $5 \times 7 \times 6 = 210$.

**Addresses.** As in lesson [9.13](../intermediate/13-private-networks.md), each pod takes an address of the network, so a node takes $1 + 7 = 8$, and $59 / 8$ gives 7 nodes. Here all nodes share one subnet, which is possible where a subnet spans all zones, as on Azure. On AWS each zone has its own subnet, so do the sum for each.

**The database.** 20 pods hold all 100 connections. That is 120 requests a second: exactly today's peak.

![Seven limits as bars, and the shortest one stops you](../images/first-limit.svg)

### Green charts, broken shop

At the next busy hour the autoscaler adds pod number 21. Its processor is free, its node has room, and every chart of the cluster is green. The database refuses its connections. Requests that land there fail.

During an update, Kubernetes may by default start [25% more pods](https://kubernetes.io/docs/concepts/workloads/controllers/deployment/) than you asked for. For 20 pods that is 5 more, and $25 \times 5 = 125$ connections. So a normal release at the peak breaks a service that was fine a minute before. And check what the 100 means. PostgreSQL's [default is typically 100](https://www.postgresql.org/docs/current/runtime-config-connection.html) for everybody, and 3 of them are kept for administrators. Then 97 are left: 19 pods, 114 requests a second.

Compare three repairs:

| Repair | Gives | Price |
|---|---|---|
| 2 connections for each pod, not 5 | 50 pods, 300 requests a second | a test that requests do not wait for a connection |
| a **pooler**, a program that shares few database connections among many pods | many more pods | one more part that can fail. Sharing for each transaction [breaks some features](https://www.pgbouncer.org/features.html) that belong to a session |
| a higher limit in the database | what its memory allows | in PostgreSQL a restart, and more load on the one part that is hardest to copy |

Start with the first. Little's law tells you whether 2 are enough. If a request holds a connection for an example 20 ms, a pod with 6 requests a second uses $6 \times 0.02 = 0.12$ connections on average.

### Then ask again

With 2 connections for each pod, the first limit is 168: the processor **and** the addresses. Now look at the nine nodes from section 5. The subnet holds seven. The quota and the autoscaler stop at eight. If you order only machines, two of the nine never start. With seven nodes, 3, 2 and 2, four are left after a lost zone, and four nodes carry 168. You would pay more and gain nothing.

So the order has four lines: nodes, a larger subnet, a quota of at least 36 cores, and a higher maximum of the autoscaler. The subnet is the slow one, since a running cluster may have to move. Begin with that.

The table shows **which limits must move together**, not only the first one.

## 7. The promise as a tool

Lesson 9.25 used the error budget to ring a phone. Now it decides how you spend your month.

The promise: 99.9% of requests succeed, counted over 30 days. At 50 requests a second on average that is 129.6 million requests, so **129,600 may fail**. Say that last month looked like this:

| What happened | Failed requests | Share of the budget |
|---|---|---|
| One outage of 20 minutes | $50 \times 1{,}200 = 60{,}000$ | 46.3% |
| Twelve releases, 300 failures each | 3,600 | 2.8% |

Two pieces of work are proposed. Perfectly smooth releases win back 3,600 requests a month at best. Half the time to repair, with better alarms and a tried runbook, would have won 30,000. **Work on the outage.**

One month is a small sample, though. Look at three, and at kinds of fault, not at single events.

### The hour matters

An outage at the average rate costs 50 requests a second. The same 20 minutes at the peak cost $120 \times 1{,}200 = 144{,}000$, more than the whole budget.

Now go back to the three nodes of section 4. A zone is gone, and 36 of 120 requests a second are beyond the plan. Suppose the shop protects the rest and refuses those 36. One hour at the peak then costs

$$
36 \times 3{,}600 = 129{,}600
$$

**That is the budget of a whole month.** If it lets them all in and the pods cannot keep up, everybody waits and more are lost (lesson [11.7](../../11-system-design/beginner/07-when-parts-fail.md)). So the \$146 for two more nodes and the promise of 99.9% are one decision. If somebody strikes out the nodes, the promise must change on the same day.

### When nothing is left

Decide **before** it happens, with the people who want the new features. Google's workbook prints [an example policy](https://sre.google/workbook/error-budget-policy/). When the budget is used up, all changes stop except urgent repairs and security fixes, until the service keeps its promise again. A single incident that uses more than 20% of the budget over four weeks must be reviewed. Our outage, with 46%, would be.

Look at the promise itself too. If you break it every month and nobody complains, it may be too strict. If a lot of budget is always left, you may take more risk: release more often, or test the loss of a zone on a quiet morning.

## 8. One page

Put the plan on one page:

| Line | Our example |
|---|---|
| Now | peak 120 requests a second, average 50 |
| One pod | 6 requests a second. State if it is measured or worked out |
| Nodes | 6, two in each zone. Survives the loss of one zone |
| Price | \$438 a month, of which \$219 is for the zone and for growth |
| Growth | 3%, 6%, 10%: full after 11.4, 5.8 or 3.5 months |
| First limit | connections of the database, **reached today** |
| Next limits | processor and addresses at 168, quota and autoscaler at 210 |
| Do now | 2 connections for each pod, with a test |
| Decide by | month 1.5, with the real growth on the table |
| Order | nodes, subnet, quota and maximum, together |
| Owner | one name |
| Next look | in one month |

Do not leave out the last two lines. An order date without a name is a wish.

## 9. The lab

### Part 1. The page, for your numbers

> Run it yourself: `python code/capacity_lab.py`

It first checks the hand sums of this lesson, then prints the page for the example. All limits are listed with one zone gone.

Change one thing at a time: `--nodes 5`, `--growth 0.03`, `--lead 3`. How to read it:

- **The first limit does not move when you add nodes.** Then nodes are the wrong purchase.
- **"Late by" appears.** The order date has passed. You need a way around: a smaller promise, less work for each request, or work that can wait in a queue.

Then open the file. `MINE` is an empty dictionary, and what you write there replaces the example. Start with `MINE = {"connections_per_pod": 2}`. The first limit should become 168, for two reasons at once. Then put in your own numbers.

### Part 2. The limit of one copy

You need Docker and at least two free cores. The folder `model_service` is a workplace of its own, so go there first:

```bash
cd code/model_service
docker build -t model-service:dev .
docker compose run --rm train
WORK_MS=50 WEB_CONCURRENCY=1 docker compose up -d --wait one
```

One worker that burns 50 ms for each request cannot do more than $1 / 0.05 = 20$ a second. Send 5, 10, 14, 17 and 19 requests a second, then 22, which is too many:

```bash
for rate in 5 10 14 17 19 22; do
  echo "rate $rate"
  python load_test.py --rate $rate --seconds 60 --targets one=8081
done
```

Write down p95 for each rate, the time that 95% of the answers stay at or under. Mark the rate where it reaches twice the value at 5 a second. How to read it:

- **p95 doubles before 19.** The real cost of a request is higher than 50 ms. The highest rate that still holds is your maximum.
- **p95 is flat up to 19 and explodes at 22.** The script sends requests at equal distances, so they hardly ever meet. Real users come in bunches, and they will wait much earlier. This is one more reason for the 60%.

Plan with 60% of the highest rate that held. If that rate is 20, you get 12 a second. This copy may use a whole core, and our pod asks for half of one, so it matches the 6 of section 2. If you find less, put `"seconds"` with $1 / \text{maximum}$ into `MINE` and see what happens to the nodes.

Clean up:

```bash
docker compose down -v
```

### Part 3. A page for Project 4

Fill in the page of section 8 for the cluster of lesson [9.27](../intermediate/27-project-train-and-serve.md), or for a service at work. The stated load there is 20 requests a second. Find at least five limits, and look for one that no chart shows. For each line write *measured*, *looked up* or *guessed*.

## 10. Where it breaks

**The load test measures itself.** One laptop sends the load, and its own processor or network is full first. If two senders reach more together than one alone, you had found the limit of the sender.

**Everybody keeps a reserve.** The team adds 30%, the platform adds 30%, and finance adds 30%: $1.3^3 = 2.2$ times the need. Agree on one place for the reserve, and write it down there.

**The quota is there and the machine is not.** A quota is a permission. For GPUs above all, the region may have none left.

## Exercises

**1. By hand.** A pod has one core and should use 50% of it. A request takes 40 ms of processor time. How many requests a second?

**2. Two zones.** 20 pods must be left after losing one of two zones, and a node holds 7. How many nodes? Compare with three zones.

**3. The date.** The peak is 100 now, the limit is 200, growth is 8% a month, and an order takes 3 months. When must you decide?

**4. Budget.** You promise 99.5% over 30 days at 10 requests a second. How much of the budget does an outage of one hour use?

**5. Think.** The first limit is the database. A colleague raises the maximum of the autoscaler. What happens at the next peak?

**6. Harder.** One day in the year has ten times the traffic. Do you buy machines for it?

<details>
<summary>Answers</summary>

1. $1 \times 0.5 / 0.04 = 12.5$.
2. 20 pods need three nodes. One zone must hold them alone, so three in each: 6. Three zones need only 5, because a lost zone takes a smaller part.
3. $\ln(2) / \ln(1.08) = 9.0$ months until it is full, so decide after 6.
4. 25.92 million requests, so 129,600 may fail. The hour costs 36,000, which is 28%.
5. More pods start and open more connections. The database refuses them for everybody, also for pods that worked and must connect again. The change makes the outage larger.
6. No. Ask for the quota and book the machines early. Raise the lower limit of the autoscaler on the day before, because new nodes come late. Test that load weeks before, all the way to the database. Let a queue hold what may wait. Then give the machines back.
</details>

## Check yourself

<details>
<summary>All charts of the cluster are green, and requests fail as soon as pods are added. Where do you look?</summary>

At what the pods share outside the cluster: connections of the database, a limit of another service, addresses.
</details>

<details>
<summary>Finance strikes out the nodes that cover a lost zone. What else must change?</summary>

The promise. In our example one hour at the peak without them uses the budget of a month.
</details>

## Summary

- Work out what a pod carries, then measure it, and plan with about 60% of the maximum.
- Plan for the loss of the fullest zone. The spare nodes and the promise are one decision.
- The date that matters is the day the limit is reached minus the time of the order. Use three guesses for growth and check every month.
- Turn every limit into requests a second. The smallest is your capacity, and several often have to move together.
- The error budget shows where next month's work belongs. Agree on the rule for an empty budget before it is empty.

**Next: [9.30 Managed Training](30-managed-training.md).** You know how much you need. Somebody else could own the machines, so we look at what you give up and what you gain.

## Further reading

- Google, [Embracing Risk](https://sre.google/sre-book/embracing-risk/). Why 100% is the wrong promise, and how a budget ends the quarrel between speed and safety.
- Google, [Example Error Budget Policy](https://sre.google/workbook/error-budget-policy/). Two pages that you can adapt and sign.
