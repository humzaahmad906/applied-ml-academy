# 9.28 Reading a Cloud Bill

A team tests a small model service for a few days. They remember to switch off the GPU machine, because everybody knows that GPUs are expensive. At the end of the month the bill says \$444.64. The GPU is \$48.29 of it.

Where did the rest go? Not to one big mistake. It went to small things that keep billing when nobody uses them, and to data that took an expensive road. You can find each of them on paper, before you build.

By the end you will be able to:

- turn a design into lines of price times units, and name the largest line
- split a bill into what you pay for work and what you pay for nothing
- say when your own machine beats a price per request, and when it never will
- choose the size of a commitment, and explain why the average is the wrong answer
- catch a forgotten machine in a day or two instead of two weeks

**You need:** simple sums, and lessons 9.9 (machines), 9.13 (networks) and 9.14 (storage). **Time:** about 2 hours with the lab.

The code is in [`code/cost_lab.py`](../code/cost_lab.py). Prices were read on 23 December 2026 for AWS in Virginia. Other prices are examples. Learn the sums and look the numbers up again.

## 1. The bill, line by line

The amounts used are invented for this example. The prices are from the official pages for [machines](https://aws.amazon.com/ec2/pricing/on-demand/), [networks](https://aws.amazon.com/vpc/pricing/), [disks](https://aws.amazon.com/ebs/pricing/), [logs](https://aws.amazon.com/cloudwatch/pricing/) and [object storage](https://aws.amazon.com/s3/pricing/).

| Line | Units | Price | Cost |
|---|---|---|---|
| GPU machine, `g6.xlarge` | 60 hours | \$0.8048 | \$48.29 |
| Two NAT gateways, time | 2 x 730 hours | \$0.045 | \$65.70 |
| NAT gateways, data | 900 GB | \$0.045 | \$40.50 |
| Three forgotten disks | 1,500 GB-months | \$0.08 | \$120.00 |
| Five public addresses | 5 x 730 hours | \$0.005 | \$18.25 |
| Logs taken in | 240 GB | \$0.50 | \$120.00 |
| Object storage | 800 GB-months | \$0.023 | \$18.40 |
| Traffic to the internet | 250 GB, the first 100 free | \$0.09 | \$13.50 |
| **Total** | | | **\$444.64** |

(A **NAT gateway** lets private machines reach the internet. Lesson 9.13 explains it.) Do you start the course here? Then keep the [page](README.md) of this level open. It has the running example and the words that we use without explaining them.

There is only one kind of sum in this table:

$$
\text{cost} = \text{price per unit} \times \text{units}
$$

## 2. Four kinds of units

**Time.** Machines, gateways, load balancers, addresses. You pay while the thing exists, busy or not. A month counts as 730 hours, which is $365 \times 24 / 12$. So \$1.20 per hour is $1.20 \times 730 = 876$ dollars a month.

**Space over time.** Disks and object storage, in **GB-months**. One GB-month is one GB kept for a month, or 30 GB kept for a day. A disk bills for the size you *asked for*, not for what you wrote. The three disks above could be empty.

**Amount moved or taken in.** Traffic out to the internet (**egress**), gateway data, logs. Traffic into the cloud from the internet is usually free. The same byte can be billed twice. A file that a private machine sends out through the gateway pays \$0.045 for the gateway and \$0.09 for the way out.

**Requests.** Function calls, storage reads, queue messages. Each costs a tiny amount, but a million small files are a million requests (lesson 9.14).

Put these into code. This is the function that the projects in this course use for their predictions:

```python
def monthly_cost(items):
    costs = {}
    for item in items:
        name = item["name"]
        if name == "total" or name in costs:
            raise ValueError(f"every item needs its own name, and not 'total': {name!r}")
        costs[name] = item["unit_price"] * item["units"]
    costs["total"] = sum(costs.values())
    return costs
```

Prices are always inputs, because a price list inside code goes out of date. Two lines with the same name are an error: a dictionary would silently keep only the last one, and your estimate would be too low. The function knows no free amounts, so subtract those first, as we did with the 100 GB.

## 3. What do you pay for nothing?

Suppose nobody uses the service for a whole month, but nothing is deleted. Which lines stay?

| Stays when idle | Cost |
|---|---|
| Gateways, time | \$65.70 |
| Disks | \$120.00 |
| Addresses | \$18.25 |
| Object storage | \$18.40 |
| **Idle cost** | **\$222.35** |

Half of the bill, $222.35 / 444.64 = 50\%$, buys nothing. This is the **idle cost**, and it is the first number to work out for a test system or a service with little traffic.

Now repair the bill, largest line first:

1. **Delete the three disks:** \$120.00 less. They belonged to machines that are gone (lesson 9.9).
2. **Log less.** Somebody left debug logging on, and each request writes its whole input. Going from 240 GB to 40 GB saves $200 \times 0.50 = 100$ dollars.
3. **Take the free road to storage.** If the 900 GB were reads from object storage in the same region, a [gateway endpoint](https://aws.amazon.com/vpc/pricing/) carries them with no charge: \$40.50 less.

That is \$260.50 less, and the bill falls to \$184.14. The model, the GPU and the code did not change.

Notice what was *not* on the list. Making the GPU part 20% faster would have saved \$9.66. Start from the largest line.

### Which guess matters?

Before you build, the units are guesses. Check the ones that can hurt. The function `sensitivity` doubles the units of one line at a time and reports how much the total grows.

By hand: twice the logs adds \$120.00, which is 27% of the total. Twice the public addresses adds \$18.25, which is 4%. So spend your time on a better guess for the logs, and accept a rough one for the addresses.

## 4. A machine, or a price per request?

You can rent a machine by the hour, or use a service that charges for each request.

Take a machine at \$1.20 per hour and a service at \$0.0004 per request, both example prices. The machine costs \$876 a month. The two are equal at

$$
\frac{1.20 \times 730}{0.0004} = 2{,}190{,}000 \text{ requests a month}
$$

A month has $730 \times 3600 = 2{,}628{,}000$ seconds, so this is about 0.83 requests per second. Below it the service is cheaper. Above it the machine is. In code this is `break_even_requests(1.2, 0.0004)`.

### The average hides the peak

Can the machine do the work? Say a load test shows that one machine handles 2 requests per second before users wait too long. Traffic is not flat. Suppose the busiest hour has 4 times the average. At break-even that is $4 \times 0.83 = 3.3$ requests per second. One machine is not enough. Two machines cost \$1,752, and the service still costs \$876.

And when traffic doubles, the peak doubles too, and you need more machines again. So ask a better question: **how busy must a machine be, on average, to pay for itself?** At full speed it does 2 requests per second, or 7,200 an hour. The service would charge $7{,}200 \times 0.0004 = 2.88$ dollars for them. The machine costs \$1.20. So it must be busy

$$
\frac{1.20}{2.88} = 0.417
$$

or about **42% of the time, on average**. If you keep enough machines for a peak of 4 times the average, they are busy at most $1 / 4 = 25\%$ of the time. That is below 42%. With this traffic, a fixed group of machines never wins, however large the traffic gets.

With a peak of only twice the average, the machines can reach 50%, and then they do win, once there is enough traffic to fill them. The other way out is to change the number of machines during the day (lesson 9.21), and pay in cold starts instead.

The machine's side also needs somebody to look after it. Lesson 9.32 adds the people, and lesson 11.21 (What does one more customer cost?) does the full sum.

## 5. Commitments: a discount with a condition

All three clouds give a lower price if you promise to pay for one or three years. AWS says its Savings Plans save [up to 66% or 72%](https://docs.aws.amazon.com/savingsplans/latest/userguide/plan-types.html), depending on the plan.

The condition is that you pay for every hour, used or not. AWS states that [the commitment of one hour cannot be carried over](https://docs.aws.amazon.com/savingsplans/latest/userguide/sp-applying.html) to the next.

**When does it pay?** Say the discount is 40%. For one machine at price $p$ per hour, the commitment costs $0.6\,p$ for every hour. On demand, you pay $p$ for the share $u$ of hours that you use it. The commitment is cheaper when

$$
0.6\,p < u\,p \quad\Rightarrow\quad u > 0.6
$$

In general, with a discount $d$, you must use the machine more than $1 - d$ of the time. At 40%, that is 60% of the hours. A machine used only in office hours, 8 hours on 5 of 7 days, is on for $40 / 168 = 24\%$ of the time. Switch it off instead.

### How much should you commit to?

Now you have a group that grows and shrinks. For 16 hours a day you need 2 machines, and for 8 hours you need 10. On demand, each costs \$1 per hour. The average is $(16 \times 2 + 8 \times 10) / 24 = 4.7$ machines. It is tempting to commit to 5. Work out one day:

| Commit to | Committed cost | On-demand cost | Total |
|---|---|---|---|
| 0 | \$0.00 | $16 \times 2 + 8 \times 10 = 112$ | \$112.00 |
| 2 | $2 \times 24 \times 0.6 = 28.80$ | $8 \times 8 = 64$ | **\$92.80** |
| 5 | $5 \times 24 \times 0.6 = 72$ | $8 \times 5 = 40$ | \$112.00 |
| 10 | $10 \times 24 \times 0.6 = 144$ | \$0 | \$144.00 |

Committing to the average saves **nothing at all**. Committing to the peak costs more than no commitment.

The reason is the rule from above, used for each machine separately. Machines 1 and 2 run all day, 100%, so commit to them. Machines 3 to 10 run 8 of 24 hours, 33%. That is below 60%, so do not. The right amount is the number of machines that you need for more than $1 - d$ of the hours.

The function `best_commitment` tries every level on a list of hourly counts. Give it your real hours, for a few normal weeks.

Three warnings:

- **Clean up first.** If you commit and then delete half of your machines, you still pay. First remove what is idle, then choose the right size, then commit to what is left.
- **It is hard to undo.** Google Cloud says that [you cannot cancel a commitment](https://docs.cloud.google.com/compute/docs/instances/committed-use-discounts-overview) after buying it. AWS says the terms cannot be changed.
- **It is not a reservation.** You pay less for a machine, if you can get one (lesson 9.9).

## 6. Who sees it first?

### A budget warns. It usually does not stop anything.

A **budget** is an amount and a list of people to mail.

**It is late.** AWS updates its budgets [up to three times a day](https://docs.aws.amazon.com/cost-management/latest/userguide/budgets-managing-costs.html) and warns that costs can go on rising before you hear of it. On Azure, cost data arrives [within 8 to 24 hours, and budgets are checked every 24 hours](https://learn.microsoft.com/en-us/azure/cost-management-billing/costs/tutorial-acm-create-budgets).

**It lets the spending go on.** Azure says this in plain words on the same page: resources are not affected. There are exceptions. AWS budgets can run an action, such as attaching a policy that blocks new resources. Google Cloud offers [spend cap budgets](https://docs.cloud.google.com/billing/docs/how-to/budgets) for the services that support them, which pause those services. Before you rely on a cap, read what it covers.

### A daily rule is faster

Suppose the normal cost is \$20 per day, and the budget is \$1,000 with a mail at 80%, so at \$800. On day 10 somebody starts a machine for \$1.20 per hour and forgets it. That adds $24 \times 1.20 = 28.80$ dollars each day.

When does the mail come? After day 9 the total is \$180. Then each day adds \$48.80. The missing \$620 take $620 / 48.80 = 12.7$ days. The total passes \$800 on day 22. The machine has then run for 13 days, and has cost \$374.40.

Now compare each day with the days before it:

```python
def anomalies(daily, window=7, ratio=1.5, floor=5.0):
    found = []
    for day in range(window, len(daily)):
        usual = statistics.median(daily[day - window:day])
        if daily[day] > ratio * usual and daily[day] - usual > floor:
            found.append((day, daily[day], usual))
    return found
```

The usual cost is \$20, so the limit is $1.5 \times 20 = 30$. Day 10 costs \$48.80 and is reported as soon as its data arrives.

- The **median** is the middle value of the last 7 days. One strange day in the past does not move it, as it would move an average.
- The **floor** stops alarms about nothing. Going from \$0.10 to \$0.30 is three times as much, and not worth a mail.

The rule has two blind spots. A cost that grows 2% a day never triggers it, because the middle of the window is only about 4 days old, and $1.02^4 = 1.08$. And after four expensive days, those days are the majority of the window. The median jumps, and the alarm goes silent while the machine still runs. So use both: the daily rule for jumps, the budget for slow growth. And do not read silence after an alarm as "fixed".

AWS has a ready tool for this, [Cost Anomaly Detection](https://docs.aws.amazon.com/cost-management/latest/userguide/getting-started-ad.html). It learns what is normal for you.

### Tags: whose cost is it?

A **tag** (Google Cloud says label) is a name and a value on a resource, such as `project=search`. Without tags you know that disks cost \$120. With tags you know whose disks they are.

On AWS, putting the tag on the resource is only half of the work. You must also [activate the tag key](https://docs.aws.amazon.com/awsaccountbilling/latest/aboutv2/activating-tags.html) for billing. If you forgot, a [backfill](https://docs.aws.amazon.com/awsaccountbilling/latest/aboutv2/cost-allocation-backfill.html) can switch the key on for up to 12 past months. It cannot help with the time when the resource had no tag. So let your Terraform code tag everything from the first day (lesson 9.11).

## 7. Cost for each useful thing

A bill that doubles can be good news, if the work has tripled. So divide by something that matters to the user: an answered question, a scored document. Count only what was *useful*. Say a service costs \$876 and handles 2,400,000 requests a month. That is \$0.000365 per request. But 10% of them are retries and errors. Only 2,160,000 were useful, so the real cost is \$0.000406 for each, 11% more.

This number finds waste that the bill hides. If the bill is flat and the cost per useful answer goes up, something is failing and being paid for. Lesson [7.18](../../07-llm-applications/intermediate/18-serving-and-cost.md) does this for tokens.

## 8. Same idea, three names

| Idea | AWS | Azure | Google Cloud |
|---|---|---|---|
| Look at past cost | Cost Explorer | Cost analysis | Billing reports |
| Warning | AWS Budgets | Budgets in Cost Management | Cloud Billing budgets |
| Commit to spend per hour | Savings Plans | Savings plan | Flexible committed use discounts |
| Commit to certain machines | Reserved Instances | Reservations | Resource-based committed use discounts |
| Name on a resource | Tag | Tag | Label |
| Estimate before building | [Calculator](https://calculator.aws/) | [Calculator](https://azure.microsoft.com/en-us/pricing/calculator/) | [Calculator](https://cloud.google.com/products/calculator) |

### Where they truly differ

The same word on two price lists can mean different units. Three examples:

- **Disks.** Azure [rounds many managed disks up](https://learn.microsoft.com/en-us/azure/virtual-machines/disks-types) to the next size it offers. AWS bills a `gp3` disk for the size you asked for.
- **NAT.** AWS charges a fixed price per gateway and hour. Google Cloud's [price per hour](https://cloud.google.com/nat/pricing) depends on the number of machines behind the gateway: \$0.0014 for each, up to 32 machines, then a fixed \$0.044. With two machines that is \$0.0028 per hour, against \$0.045.
- **A stopped machine's address.** AWS takes back an automatic public address when the machine stops. On Google Cloud, a *static* address on a stopped machine [still counts as in use](https://cloud.google.com/vpc/network-pricing), and bills.

So ask for each line: what exactly is counted?

## 9. Lab: one design, three price lists

**What this can cost.** Nothing, if you do only parts 1 and 2. You read public pages and create nothing. Part 3 needs an AWS account and costs \$0.01 for each request to the Cost Explorer API.

### Part 1. Predict

The design is a small service: one machine with 2 vCPUs and 8 GB, running all month, and what it needs around it. Before you look up any price, write down which line you expect to be the largest in each cloud.

```bash
python code/cost_lab.py --template design.json
```

The form holds the same units for all three clouds. Fill in `unit_price`, `source` and `date` for each line.

- **AWS:** the pages linked in section 1.
- **Azure:** the [price API](https://learn.microsoft.com/en-us/rest/api/cost-management/retail-prices/azure-retail-prices) needs no account. Pick the row for Linux, without "Spot" or "Low Priority":

```bash
curl -sG "https://prices.azure.com/api/retail/prices" --data-urlencode \
  "\$filter=armRegionName eq 'eastus' and armSkuName eq 'Standard_D2s_v5' and priceType eq 'Consumption'"
```

- **Google Cloud:** the pages for [machines](https://cloud.google.com/products/compute/pricing/general-purpose), [networks](https://cloud.google.com/vpc/network-pricing), [NAT](https://cloud.google.com/nat/pricing), [storage](https://cloud.google.com/storage/pricing) and [logs](https://cloud.google.com/products/observability/pricing).

Keep it fair: the same part of the world, on-demand prices, machines of the same shape, all read on the same day. Change `units` where a cloud counts differently, and subtract free amounts.

### Part 2. Compare

> Run it yourself: `python code/cost_lab.py design.json`

For each cloud it prints the total, then each line, and how much the total grows if that line doubles. A cloud with a missing price is skipped, so a gap cannot look like a bargain.

How to read it:

- **The largest line is the one you predicted.** Good. Check the second one too.
- **The largest line is not the machine.** Then a smaller machine will not help much. Change the design: fewer gateways, fewer logs.
- **The totals are close.** Then price does not choose the cloud. Where your data is and what the team knows will (lesson 9.32).
- **One cloud is far cheaper.** Do not believe it yet. Find the line that makes the difference and read its unit again. A wrong unit is more likely than a gift.

Then double the traffic to the internet in all three forms and run it again. If the order of the clouds changes, your answer depends on a guess about traffic. Say so when you present it.

### Part 3. Your own bill (optional)

If you did the lab in lesson 9.9, look at what it cost. The end date is not included:

```bash
aws ce get-cost-and-usage --time-period Start=2026-12-01,End=2027-01-01 \
  --granularity MONTHLY --metrics UnblendedCost \
  --group-by Type=DIMENSION,Key=USAGE_TYPE
```

Change the dates to your month. Grouping by `USAGE_TYPE` shows what was counted, which `SERVICE` hides: disks and NAT gateways both appear under EC2 there. For each line above zero, name the resource behind it. If you cannot, it may still be running.

**The same in the other two.** Use Cost analysis on Azure, grouped by meter, and Billing reports on Google Cloud, grouped by SKU. Both are web pages. The trap is the same: a new resource may not appear until the next day.

**Delete everything.** This lab created nothing in a cloud. Delete `design.json` if you do not want it.

## 10. Where it breaks

**The estimate has no line for what you forgot.** The sums are easy, and the missing line is the risk. Draw the path of one request and one byte through the design, and ask at each step what is counted.

**Cheap on the bill, expensive in time.** A weekend of work to save \$30 a month is a loss for years. Put the hours of people into the sum.

## Exercises

**1. By hand.** Two load balancers cost an example \$0.03 per hour each, and stand unused for a month. What do they cost? (Answer: $2 \times 730 \times 0.03 = 43.80$ dollars.)

**2. Break-even.** A machine costs \$2.00 per hour and the service \$0.001 per request. How many requests a month? If the machine can do 1 request per second, how busy must it be? (Answer: 1,460,000. Full speed is worth $3600 \times 0.001 = 3.60$ dollars per hour, so $2.00 / 3.60 = 56\%$.)

**3. Commit.** The discount is 30%. You need 3 machines all day and 6 machines for 18 of 24 hours. How many do you commit to? (Answer: the limit is 70% of the hours. Machines 4 to 6 run 75% of the time, so commit to all 6.)

**4. Fix the blind spot.** Change `anomalies` so that a reported day does not enter the window of later days. What happens now when a new, higher cost is normal, for example after a launch? (Answer: the alarm never stops. You need a way to say "this is expected".)

**5. Harder.** Add free amounts and price steps to `monthly_cost`, for example the first 100 GB free, then \$0.09. Keep old calls working, and write three tests. (One way: an optional `steps` list in each item, such as `[(100, 0), (None, 0.09)]`, each with a size and a price. Take units from the first step until it is full, then go on. Test 80 GB for \$0, 250 GB for \$13.50, and an old item without `steps`.)

## Check yourself

<details>
<summary>Your machine is used 20% of the time. A plan gives 50% off for one year. Do you take it?</summary>

No. You need more than 50% use. Switch the machine off when it is idle, or pay per request.
</details>

<details>
<summary>You set a budget of 50 dollars. Can the bill be 400?</summary>

Yes. A normal budget sends mail, hours late, and stops nothing.
</details>

<details>
<summary>Why is it wrong to commit to the average number of machines?</summary>

The average mixes machines that always run with machines that run a few hours. Each machine must pay for its own commitment, so count only those that run long enough.
</details>

<details>
<summary>The bill is the same as last month, but the cost per useful answer went up. What happened?</summary>

There were fewer useful answers for the same money: less traffic on fixed machines, or more errors and retries.
</details>

## Summary

- Every line is price times units. The work is to find all lines and read what the unit counts.
- Work out the idle cost first. In our example it was half of the bill.
- A machine beats a price per request only if it is busy enough *on average*, and peaks keep that average low.
- Commit to the machines you need for more than $1 - d$ of the hours, not to the average.
- A budget is late and usually stops nothing. Add a daily rule, tags and an owner.

**Next: [9.29 Capacity and Promises](29-capacity-and-promises.md).** You can read what the system costs today. Next you decide how much of it there should be next year, and what you promise the people who use it.

## Further reading

- AWS, [How Savings Plans apply to your usage](https://docs.aws.amazon.com/savingsplans/latest/userguide/sp-applying.html). Worked examples of a commitment, hour by hour.
- Microsoft, [Decide between a savings plan and a reservation](https://learn.microsoft.com/en-us/azure/cost-management-billing/savings-plan/decide-between-savings-plan-reservation). It also gives a sensible order: right-size first, commit last.
- Google Cloud, [Create budgets and alerts](https://docs.cloud.google.com/billing/docs/how-to/budgets). Alerts and spend caps side by side.
