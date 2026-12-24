# 9.39 Losing a Region

In the night of 19 October 2025, one part of AWS in Virginia failed. Machines that were already running stayed healthy. But for about 14 hours, customers had trouble starting *new* ones: the requests ended with errors such as "insufficient capacity" ([AWS's report](https://aws.amazon.com/message/101925/)). The plan "if something breaks, we start fresh machines" was useless that night.

In spring 2026 it was worse. War [disrupted the AWS region in Bahrain](https://aboutamazon.com/news/aws-bahrain-region-middle-east-conflict) and damaged several of its zones. In September AWS told its customers that it cannot restore access to data that was only there. We know this from two press reports of its status page, by [Reuters](https://www.khaleejtimes.com/business/tech/amazon-aws-unable-restore-access-bahrain-one-uae-cloud-data-zone) and [Help Net Security](https://www.helpnetsecurity.com/?p=385035).

So a region can be **sick**, for hours, or **gone**. Against the first you need machines elsewhere. Against the second you need copies elsewhere. This lesson works out how much of each you should pay for.

By the end you will be able to:

- compute how much you lose and how long you are away, step by step
- list what a model service needs in its second region, and find what is missing
- choose between four standby patterns with a sum
- say what DNS adds to an outage, and test it
- plan a practice day, and read its result

**You need:** [9.4](../beginner/04-networks.md) for DNS, [9.9](../beginner/09-renting-machines.md) for quota and capacity, [9.14](../intermediate/14-storage.md) for buckets, [9.11](../beginner/11-infrastructure-as-code.md) and [9.31](31-managed-endpoints.md). Lesson [10.28](../../10-mlops/intermediate/28-incidents.md) (The bad Monday) restores one lost model, and [11.7](../../11-system-design/beginner/07-when-parts-fail.md) (When parts fail) treats smaller faults. **Time:** about 2.5 hours.

The code is in [`code/failover_lab.py`](../code/failover_lab.py). It was tried on toy settings, without a cloud. Facts and prices were read on 23 December 2026.

## 1. First, do you need this?

A region has several zones (lesson 9.9). Machines in two or three zones survive the loss of one building, with one address, one bucket and no second copy of anything. **Do that first.**

You need the second region if one of these is true:

- a day without the service does harm that you can name in money or in safety
- a contract or a regulator asks for it
- losing the data would end the product

The third needs only copies, and many teams can stop there.

## 2. Two numbers

Our example for the whole lesson: a service reads documents with a 40 GB model. Four GPU machines carry the load. Users correct mistakes, and the corrections go into a table, from which we train the next model.

- **Recovery point:** how much work may be lost, in time. "At most one hour of corrections."
- **Recovery time:** how long the service may be away. "At most four hours."

The common names are RPO and RTO, with an O for *objective*. The owner of the product decides these wishes. You compute what your setup really gives.

### What you lose

The table is copied to the other region each night at 02:00. The copy takes 40 minutes. The region fails at 17:00. The last copy holds the state of 02:00, so 15 hours are lost.

Now let it fail at 02:30. Today's copy is not finished and cannot be used. The last good one is from 02:00 *yesterday*: 24.5 hours are lost. So

$$
\text{worst loss} = \text{time between copies} + \text{time for one copy}
$$

Here that is $24 + 0.67 = 24.7$ hours. If the wish is one hour, a nightly copy fails by a factor of 25, whatever the tool.

Do this for each kind of data. Weights change once a week and can be trained again. Corrections come all day, and nobody can make them again.

### How long you are away

Recovery time is a chain. Every link takes its time, one after the other. All numbers are examples:

| Link | Minutes |
|---|---|
| notice that it is the region, and not us | 10 |
| decide to switch | 20 |
| build network, roles and services from code | 25 |
| get four GPU machines | 240 |
| load 40 GB and start | 15 |
| test with known documents | 10 |
| move the traffic | 2.5 |
| **Total** | **322.5**, or 5.4 hours |

The GPUs are three quarters of it. And 30 minutes pass before anybody types a command.

## 3. What must be over there

"We copy the bucket" is not enough. Go through the list, and look at what each copy leaves out:

| Thing | How it gets there | What is easily missed |
|---|---|---|
| Weights | bucket replication | objects from *before* you turned it on [are not copied](https://docs.aws.amazon.com/AmazonS3/latest/userguide/replication-what-is-isnot-replicated.html) |
| Images | registry replication | the same: [older images stay behind](https://docs.aws.amazon.com/AmazonECR/latest/userguide/replication.html) until you start a backfill |
| Tables | copies on a clock, or a live replica | the time of the last *finished* copy |
| Secrets and keys | replicated secrets | data encrypted with a key that exists only in region A |
| Infrastructure | code from 9.14 | the state file, if it lies in a bucket of region A |
| Quota for GPUs | a request, weeks before | it is per region, and often 0 |
| Work in queues | usually nothing | say so in the plan |
| The plan itself, logins | paper, or another provider | a wiki that runs in region A |

**The order is not kept.** Bucket replication copies each object by itself. A new model is three objects: weights, settings, and a small pointer file `current.json`. The pointer has 100 bytes and the weights have 40 GB. In region B the pointer may arrive first and name weights that are not there. So before region B uses a version, check a list of all its files, with sizes and hashes. Keep the previous version there too.

**How late are the copies?** Normal S3 replication gives no promise. With *Replication Time Control*, AWS aims at [99.9% of objects within 15 minutes](https://docs.aws.amazon.com/AmazonS3/latest/userguide/replication-time-control.html) and tells you about late ones. Watch the oldest object that has not arrived. That age is your true recovery point.

**A replica is not a backup.** Somebody overwrites the weights with a broken file. Minutes later the broken file is in both regions. Replication protects against a lost place, and old versions protect against a mistake (lesson 9.14). You need both.

### Copies are cheap

A new 40 GB model each week, and 2 GB of corrections a day, are $4 \times 40 + 30 \times 2 = 220$ GB a month. Sending them from Oregon to Virginia costs [\$0.02 per GB](https://aws.amazon.com/s3/pricing/), and keeping 500 GB there costs \$0.023 per GB:

$$
220 \times 0.02 + 500 \times 0.023 = 4.40 + 11.50 = 15.90 \text{ dollars a month}
$$

There is hardly a reason not to do this. The money is in the machines.

## 4. Four ways to stand by

AWS describes [four patterns](https://docs.aws.amazon.com/whitepapers/latest/disaster-recovery-workloads-on-aws/disaster-recovery-options-in-the-cloud.html), and other clouds use much the same. They differ in what already exists in region B:

![What exists in region B for each of the four patterns](../images/standby.svg)

Our machine is a `g6.xlarge` at \$0.8048 an hour (lesson 9.9), so $730 \times 0.8048 = 587.50$ dollars a month. With the chain of section 2:

| Pattern | First answer after | Full capacity after | Extra machines per month |
|---|---|---|---|
| **Backup and restore**: only copies | 322.5 min | 322.5 min | \$0 |
| **Pilot light**: everything but the GPU machines | 297.5 min | 297.5 min | \$0 |
| **Warm standby**: one of four machines runs | 32.5 min | 297.5 min | \$588 |
| **Active in both**: each region can carry all | 2.5 min | 2.5 min | \$2,350 |

(Copies and small waiting services come on top.)

Look at the pilot light. For a GPU service it saves 25 minutes of 322, because it does not shorten the long link.

**Three active regions are cheaper than two.** With two, each must carry everything alone: $2 \times 4 = 8$ machines, 4 more than you need. With three, the two that remain must carry it, so each has 2: $3 \times 2 = 6$ machines, only 2 more. In general, each of $n$ regions needs the load divided by $n-1$. The price is work: three places to keep equal.

### Is it worth it?

Nobody can tell you how often a region fails. So turn the question around: how expensive must an hour be?

Active in both costs $12 \times 2{,}350 = 28{,}200$ dollars a year. Compared with backup and restore, it saves $322.5 - 2.5 = 320$ minutes, or 5.33 hours, per event. If you expect one event in five years, it pays when an hour of outage costs more than

$$
\frac{5 \times 28{,}200}{5.33} \approx 26{,}450 \text{ dollars}
$$

For the warm standby, count 290 minutes saved, 4.83 hours, and 7,050 dollars a year: about 7,300 dollars an hour, *if a quarter of the capacity is enough* for the requests that matter.

For a tool that 30 colleagues use, both answers are no. Take the copies, write down the 5.4 hours, and let the owner sign it.

## 5. GPUs you may not get

The 240 minutes are the weakest number in the table. On a bad day, everyone from region A asks for machines in the neighbour region at the same moment. And in October 2025, the starting itself was broken. Nobody can promise you a time.

The principle against this is called [static stability](https://docs.aws.amazon.com/whitepapers/latest/aws-fault-isolation-boundaries/static-stability.html): during a failure, use only what already runs, and create nothing.

That leaves four honest options:

1. **Pay for idle machines**, or for a [capacity reservation](https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/ec2-capacity-reservations.html), which costs the same while unused. This is the only one that gives certainty.
2. **Fill the spare machines with work that can wait.** Training and nightly scoring run in region B every day. When A fails, they stop and serving takes the GPUs. The machines are paid for anyway. It needs jobs that save their state (9.22) and priorities (9.20).
3. **Have a smaller answer.** A smaller model on a common machine type, or on CPUs, is easier to get than four large GPUs. Test its quality before the bad day, and tell users.
4. **Serve only what matters.** With one machine of four, decide now which quarter of the requests gets it. If nobody decides, luck does, and retries make it worse (11.7).

Ask for the quota in region B today. It can take days.

## 6. Moving the traffic

Users call one name, such as `read.example.com`. DNS turns it into an address in region A. To switch, the name must give the address of region B. A health check can do that by itself.

**By hand.** Amazon's Route 53 checks an endpoint [every 30 or every 10 seconds](https://docs.aws.amazon.com/Route53/latest/DeveloperGuide/dns-failover-determining-health-of-endpoints.html), and you choose how many failures in a row count. Take 30 seconds and 3 failures. The name has a TTL of 60 seconds (lesson 9.4):

$$
3 \times 30 + 60 = 150 \text{ s}
$$

This is where the 2.5 minutes come from. With 10-second checks it is $30 + 60 = 90$ s. Do not go much lower, or a short network fault moves all your users.

Some clients ignore the TTL and keep an address for as long as they run. Others hold an open connection. For them you need a new connection, or a front with a fixed address in all regions, so that DNS never changes. AWS sells this as Global Accelerator and Google Cloud as a global load balancer.

### What should the check ask?

If it asks only "does the machine answer?", a service with a broken model stays in place. If it asks for everything, a slow side service moves your users across the world. Ask what a user needs: one small prediction, from the outside.

Check region B as well, all the time.

### By itself, or by a person?

**A service that only reads** (a request comes, a prediction goes) can switch by itself. A false alarm costs some latency.

**Anything that writes** needs a person. Suppose the corrections table is switched, but region A was only cut off from the checker. Now both regions accept corrections, and the two tables drift apart. This is called **split brain**. Before B may write, make sure that A cannot: take away its right to write. Lesson [3.36](../../03-data-engineering/advanced/36-copies-and-choosing-a-database.md) explains copies of a database.

In our chain, the 20 minutes for "decide" are the price of this care. To shrink them, write down one sentence: "If two outside checks fail for 10 minutes and the provider's status page or our own test confirms it, the person on call switches, and asks nobody."

### The button must work

Do not switch by editing DNS records in a hurry. The part of Route 53 that *changes* records normally runs from one region, Virginia, with [a console in Oregon for emergencies](https://docs.aws.amazon.com/Route53/latest/DeveloperGuide/route-53-concepts.html). The part that *answers* and checks health is spread over the world. You can turn on [accelerated recovery](https://docs.aws.amazon.com/Route53/latest/DeveloperGuide/accelerated-recovery.html) for a public zone, but then changes work again only after about 60 minutes. So create both records and the health check long before, and let the check, or something that the check looks at, do the switch.

**And back?** Region A returns, with old data. Copy the new corrections from B to A first, check, then move a small share of the traffic. Choose a quiet day.

## 7. Data that may not leave

A copy in another region is also a copy in another country, perhaps. Ask before you turn on replication, not after.

In the EU, for example, personal data may go to a country outside the European Economic Area only [under conditions](https://commission.europa.eu/law/law-topic/data-protection/international-dimension-data-protection/rules-international-data-transfers_en). Other countries and some contracts are stricter: the data must stay inside the country. This lesson is not legal advice. Your part is to bring the lawyer a complete list of where data goes:

- the bucket and the table, and their replicas and backups
- logs with parts of documents in them
- the traffic after a switch: users of region A send new documents to region B
- a hosted model. Amazon Bedrock, for example, has inference profiles that stay in a geography such as the EU, and [global ones](https://docs.aws.amazon.com/bedrock/latest/userguide/cross-region-inference.html) that may use other regions

So choose the second region inside the same legal area. If the country has only one region of your provider, you have three choices: several zones and an accepted risk, a second provider in the country, or a copy in your own building. Weights usually may travel when documents may not, but ask: a model can repeat parts of its training data.

Then let a machine hold the line. A policy can [refuse all regions](https://docs.aws.amazon.com/IAM/latest/UserGuide/reference_policies_examples_aws_deny-requested-region.html) except the allowed ones.

## 8. Same idea, three names

| Idea | AWS | Azure | Google Cloud |
|---|---|---|---|
| Copy a bucket | Cross-Region Replication | [geo-redundant storage](https://learn.microsoft.com/en-us/azure/storage/common/storage-redundancy) (GRS, GZRS) | [dual-region bucket](https://docs.cloud.google.com/storage/docs/availability-durability) |
| Copy images | ECR replication | [geo-replication](https://learn.microsoft.com/en-us/azure/container-registry/container-registry-geo-replication) | [multi-region repository](https://docs.cloud.google.com/artifact-registry/docs/repositories/repo-locations) |
| Move traffic | Route 53, Global Accelerator | [Traffic Manager](https://learn.microsoft.com/en-us/azure/traffic-manager/traffic-manager-monitoring), Front Door | global load balancer |

### Where they truly differ

**Who switches the storage.** On AWS you have two buckets with two names, and your code must know the second. On Azure you have one account. You start a failover, which [typically takes less than one hour](https://learn.microsoft.com/en-us/azure/storage/common/storage-disaster-recovery-guidance), and writes that had not arrived are lost. A dual-region bucket of Google Cloud has one name and no switch at all. But a new object can be in one place only for a while. The target is one hour for 99.9% of objects and 12 hours for the rest, or 15 minutes for all with the paid *turbo replication*.

**The training platform.** Azure Machine Learning [does not fail over by itself](https://learn.microsoft.com/en-us/azure/machine-learning/how-to-high-availability-machine-learning), and the history of your runs cannot be backed up. Write what you need, such as the record of the released model, to your own storage.

**What counts as failed.** Traffic Manager lets you set how many failures it *tolerates*. With 3, the fourth one switches. Route 53 asks for the number that is enough. The same "3" gives different times.

## 9. The code

`failover_lab.py` has three parts. The first plays the chain of section 2 for many lost regions. The wait for GPUs is random, and all plans meet the same waits.

> Run it yourself: `python code/failover_lab.py plans`, then with `--gpu-wait 30`

Compare two columns: the first answer and full capacity. For a promise to users, read "9 of 10", not the median. With short waits, look at how much the expensive plans still save. If it is little, do not buy them. If "backup and restore" is already good enough at 9 of 10, stop there.

> Run it yourself: `python code/failover_lab.py copies`

It draws random moments of failure and applies the rule of section 2:

```python
last = int((moment - takes) // every) * every      # start of the last copy that was finished
return moment - last
```

Predict the average first: half the time between copies, plus the time for one copy. The worst should come close to the last column and never pass it. Then compare the first two rows. A copy that takes six hours is a worse copy, even if it starts equally often.

> Run it yourself: `python code/failover_lab.py drill`

This one is real, only small. It starts two servers on your computer, a health check, and a client that remembers the address. Then it stops the first server at a random moment, and a clock measures the seconds without answers. The sum is `failures x interval + TTL`. Most rounds should be shorter, because the failure falls somewhere *between* two checks. A round may pass the sum by a moment, since each question takes time too. Try `--interval 0.2 --failures 1`. It is fast, but what would it do with a bad network?

## 10. Practice days

Nobody knows whether a plan works before it has run. AWS writes from its own experience that [the only error recovery that works is the path you test frequently](https://docs.aws.amazon.com/wellarchitected/latest/reliability-pillar/rel_planning_for_recovery_dr_tested.html). Go up in four steps:

1. **At the table, one hour.** Somebody reads: "It is 14:10, region A does not answer." Each person says what they would type, and with which login. Most plans fail here, at a password or a person on holiday.
2. **Only the copies.** Build the service in region B from code and copies. **No access to region A is allowed**: take it away with a policy, or you will not notice the one file that still comes from there. Stop the clock when known documents give the known answers.
3. **A share of real traffic.** Send 5% to region B for a day.
4. **The full switch**, on an announced morning, and back.

**Cost:** four of our GPU machines for a day are $4 \times 24 \times 0.8048 = 77$ dollars. Set the budget alert first (9.15). At the end, delete machines, endpoints and addresses, and check *both* regions.

Write the measured minutes next to each link of the chain.

- **The total is below the wish:** good. Repeat in three to six months, since everything changes.
- **The total is above it:** look at the longest link only.
- **The GPUs came in two minutes:** that was a quiet Tuesday. It says nothing about the day when everybody asks.
- **It failed:** good that it was today. Repair one thing and repeat.

## Exercises

**1. By hand.** A copy starts every 6 hours and takes 90 minutes. What is the worst loss, and what is the average?

**2. By hand.** You need 12 machines. How many run in total if you serve from 2, 3 or 4 regions, and any one may fail?

**3. By hand.** Checks every 10 seconds, 5 failures, TTL 300. How long is a client away at most? Which number do you change?

**4. Find the faults.** "Weights are replicated. The Terraform state is in our main bucket. In an emergency we ask for GPU quota in the second region and edit the DNS record."

**5. Decide.** A clinic uses your model at night too. Documents must stay in the country, which has one region with three zones. What do you propose?

<details>
<summary>Answers</summary>

1. Worst: $6 + 1.5 = 7.5$ hours. Average: $3 + 1.5 = 4.5$ hours.

2. Two: $2 \times 12 = 24$. Three: $3 \times 6 = 18$. Four: $4 \times 4 = 16$.

3. $50 + 300 = 350$ s. The TTL: with 60 it is 110 s.

4. The state file is lost with region A, so the code does not know what exists. Quota takes days. Editing records depends on a service that may be hit too, so prepare the health check before. Also ask about old weights from before the replication, and about images and keys.

5. Three zones, each with room for the load of the lost one, and a tested backup inside the country with another provider or in a building of the clinic. Agree on what staff do without the model: a way of working on paper is part of the plan. Let the clinic sign the remaining risk.
</details>

## Check yourself

<details>
<summary>Why does a pilot light help a GPU service so little?</summary>

It prepares everything except the machines, and the wait for machines is the longest link.
</details>

<details>
<summary>Replication is on, with a delay of seconds. Which loss does it not protect against?</summary>

A mistake. A wrong or broken file is copied just as fast. You need old versions or a backup.
</details>

<details>
<summary>A switch of the prediction service may be automatic. Why not that of the corrections table?</summary>

A false alarm could leave two regions that both accept writes. First make sure that the old one cannot write.
</details>

## Summary

- A region can be sick or gone. Machines elsewhere help with the first, copies with the second.
- Worst loss is the time between copies plus the time for one copy.
- Time away is a chain. For a GPU service, getting machines is the longest link, so only what already runs counts.
- Copies cost a few dollars. Standing machines cost the money: compute what an hour must be worth.
- Checks and TTL add up to minutes. Prepare the switch before, and let a person decide about anything that writes.
- A plan that has not been practised, with region A forbidden, is a guess.

**Next: [9.40 Final Project: One Model, Two Ways](40-final-project.md).** The last project uses the whole course: you design first, build the same model in two ways, live through a bad hour and defend your choice.

## Further reading

- [Disaster recovery options in the cloud](https://docs.aws.amazon.com/whitepapers/latest/disaster-recovery-workloads-on-aws/disaster-recovery-options-in-the-cloud.html). The four patterns with the services behind them.
- [Summary of the event of 19 and 20 October 2025](https://aws.amazon.com/message/101925/). One missing DNS record, and how far it reached.
