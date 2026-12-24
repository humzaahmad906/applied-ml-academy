# 9.9 Renting Machines

You open a new cloud account, ask for one machine with one GPU, and the cloud says no. You try again an hour later. No again, but with a different message.

There are three possible reasons. **Quota** is what your account is allowed to have. **Capacity** is what is free in the building right now. **Price** is what you are ready to pay. Waiting does not raise a quota, and a quota form does not fill an empty shelf.

By the end you will be able to:

- read a refusal and say which of the three walls you hit
- read a machine's name, and check its GPU memory and network before you pay
- choose between on-demand, spot, a reservation and scheduled capacity
- work out how often a job on a spot machine should save its state (optional)
- rent one small machine safely, delete it, and find what still bills

**You need:** lessons 9.2 to 9.4. The lab uses the AWS command line. **Time:** about 2 hours with the lab.

The code is in [`code/spot_lab.py`](../code/spot_lab.py), in plain Python. All prices and limits below were read on 23 December 2026. They change, so check them again before you pay.

## 1. What you rent, and where

A **virtual machine** (VM) is a slice of a big physical server that behaves like a computer of your own.

- A **region** is a place, such as Virginia or Frankfurt.
- A **zone** (AWS says Availability Zone) is a separately run part of a region. [Each AWS region has at least three](https://docs.aws.amazon.com/global-infrastructure/latest/regions/aws-availability-zones.html). A disk or a machine lives in one zone.
- An **account** is the box that holds your resources, your limits and your bill. Azure calls it a subscription and Google Cloud calls it a project.

Choose the region by law (where the data must be), by GPU offer and by distance to the users.

A machine type may exist in only some zones of a region, and a disk in zone A cannot be attached to the GPU you found in zone B. So keep training data in object storage, which belongs to the region (lesson 9.14).

## 2. Read the name, then check the sheet

Machine names follow a pattern. Take [AWS's scheme](https://docs.aws.amazon.com/ec2/latest/instancetypes/instance-type-names.html) and the type `c7gn.xlarge`:

| Part | Here | Meaning |
|---|---|---|
| Series | `c` | Compute optimised. Others: `m` general, `r` more memory, `t` burstable, `g` and `p` with GPUs |
| Generation | `7` | Higher is newer |
| Options | `gn` | `g` for AWS's own Arm processor, `n` for a faster network |
| Size | `xlarge` | How big a slice of the server you get |

Note the two meanings of `g`: in first place a GPU series, after the number an Arm processor, where an image built for x86 does not run (lesson 9.6).

The name does not say which GPU is inside. The [specification page](https://docs.aws.amazon.com/ec2/latest/instancetypes/ac.html) does. Three types, with the on-demand price for Linux in Virginia from the [price page](https://aws.amazon.com/ec2/pricing/on-demand/):

| Type | vCPUs | Memory | GPU | GPU memory | Network | Per hour |
|---|---|---|---|---|---|---|
| `g6.xlarge` | 4 | 16 GiB | 1 x L4 | 22 GiB | up to 10 Gbit/s | \$0.8048 |
| `p5.4xlarge` | 16 | 256 GiB | 1 x H100 | 80 GiB | 100 Gbit/s | \$6.88 |
| `p5.48xlarge` | 192 | 2,048 GiB | 8 x H100 | 640 GiB | 3,200 Gbit/s | \$55.04 |

(A **vCPU** is a virtual processor. Here, two of them share one physical core.)

Ask in this order:

1. **Does the model fit?** GPU memory is a hard limit. Lesson [7.18](../../07-llm-applications/intermediate/18-serving-and-cost.md) does the sum.
2. **Does the data fit in normal memory?** The `g6.xlarge` has less normal memory than GPU memory. A loader that keeps a large dataset in memory dies there.
3. **Can the network feed it?** "Up to" means a burst. The page lists a baseline of 2.5 Gbit/s for the `g6.xlarge`, about 0.31 GB per second. At that speed, 500 GB takes 1,600 seconds, or 27 minutes.

**Price per hour is not price per job.** Suppose a job takes 40 hours on the L4 and 5 hours on the single H100 (invented times). The costs are $40 \times 0.8048 = 32.19$ and $5 \times 6.88 = 34.40$ dollars. The machine that is 8.5 times dearer per hour costs 7% more per job. Measure a few hundred steps on both before you choose.

### Chips that are not GPUs (optional)

> Optional, go deeper. You can skip this now and come back in Intermediate.

Two clouds also rent their own chips for models: **TPUs** on Google Cloud, **Trainium** and **Inferentia** on AWS. The memory and price questions stay the same, but one comes first: **does my code run there?** A program written for NVIDIA's CUDA does not start on them.

A TPU program is compiled by [XLA](https://docs.cloud.google.com/tpu/docs/intro-to-tpu). Google advises TPUs for large models made mostly of matrix multiplications, and against them if the main training loop has custom operations. AWS chips use the [Neuron](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/) software. It covers PyTorch, JAX and vLLM, but parts of it are still marked as beta.

Moving is work, so count it. Say a GPU bill is \$2,000 a month, the other chip does the same jobs for 30% less, and porting and testing cost \$6,000 (example values). You save \$600 a month, so the move pays back after $6{,}000 / 600 = 10$ months. For one training run, stay on the GPU. Lessons [9.33](../advanced/33-aws-for-ml.md) and [9.35](../advanced/35-google-cloud-for-ml.md) show the chips in their clouds.

## 3. The three walls

### Wall 1: quota

A **quota** is a limit on your account. On AWS, the [default for both GPU series, G and P, is 0](https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/ec2-on-demand-instances.html). With that value you cannot start a single GPU machine, however many are free.

AWS counts **vCPUs, not machines and not GPUs**. The limit is per region and per group of series. Say you get a P quota of 96. One `p5.48xlarge` has 192 vCPUs, so it is refused. The same 96 would allow $96 / 16 = 6$ machines of type `p5.4xlarge`.

Spot machines have [their own quotas](https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/using-spot-limits.html), also 0 for G and P by default. The fix is a request, made days before you need the machine.

### Wall 2: capacity

Quota is permission, not a promise. With it you can still get `InsufficientInstanceCapacity`, which means that [AWS does not have enough free machines of that type](https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/troubleshooting-launch.html) at the moment. The page advises: wait a few minutes, ask for fewer machines at a time, do not name a zone, or take another type. For a fixed date, reserve (section 4).

### Wall 3: price

You could have the machine, but not for what you want to pay. On spot, a price limit that you set can block you too. Take another type, region or way of paying, or make the job smaller.

### Which wall is it?

| What you see | Wall | What to do |
|---|---|---|
| `VcpuLimitExceeded`, "quota exceeded" | Quota | Request more, for this region and this series |
| `MaxSpotInstanceCountExceeded` | Spot quota | The same, on the separate spot quota |
| `InsufficientInstanceCapacity`, "stockout" | Capacity | Other zone, other type, wait, or reserve |
| "Unsupported" | None of them | This type is not offered in that zone. Pick another |
| "not authorized" | None of them | Your identity lacks the right (lesson 9.10) |

## 4. Four ways to pay

| Way | You get | You give up | Fits |
|---|---|---|---|
| **On-demand** | Start and stop when you like | The highest price, and no promise that a machine is free | Short work, first tests |
| **Spot** | A large discount on spare machines | The provider can take the machine back at any moment | Work that saves its state |
| **Reservation** | Machines held for you in one zone | You pay for them, used or not | Serving that must be able to grow |
| **Scheduled** | A block of GPUs from one date to another | You pay for the whole block, used or not | A training run with a date |

A **commitment** looks like a reservation and is not one. It is a promise to spend for one or three years, for a lower price: a Savings Plan or a committed use discount. AWS's [own comparison](https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/ec2-capacity-reservations.html) is clear: Savings Plans reserve no capacity, and Capacity Reservations give no discount. Lesson 9.28 has the sums.

A reservation bills while idle. Eight H100s held for a week and not used cost $55.04 \times 168 = 9{,}246.72$ dollars.

## 5. Spot: how it ends

A spot machine is a normal machine with one extra rule: the owner may want it back. So the job must save its state from time to time, to storage that outlives the machine. Such a saved state is a **checkpoint**: weights, optimiser state, position in the data, random state. How to write one in PyTorch is in lesson 5.6 (Modules, data and the training loop). Here we only ask **how often**.

![One interruption: useful work, saves, lost work and the restart](../images/spot-timeline.svg)

The drawing shows three kinds of waste: saves, lost work, and the restart. Saving more often makes the first bigger and the second smaller.

### Work it out by hand

Take a job with these example values:

- 10 hours of real work, so 600 minutes
- 2 minutes for each checkpoint
- 5 interruptions
- 6 minutes to get a new machine, load everything and continue

On average, a stop comes halfway between two saves, so it costs half an interval.

**Save every 30 minutes.** There are $600 / 30 = 20$ saves, which take 40 minutes. Each stop costs $6 + 15 = 21$ minutes, so five cost 105.

$$
600 + 40 + 105 = 745 \text{ minutes} = 12.4 \text{ hours}
$$

The same sum for other intervals:

| Save every | Saves | Stops | Total |
|---|---|---|---|
| 10 min | $60 \times 2 = 120$ min | $5 \times (6 + 5) = 55$ min | 775 min, 12.9 h |
| 30 min | $20 \times 2 = 40$ min | $5 \times (6 + 15) = 105$ min | 745 min, 12.4 h |
| 120 min | $5 \times 2 = 10$ min | $5 \times (6 + 60) = 330$ min | 940 min, 15.7 h |

Now the money. At an example price of \$4.00 per hour on demand and \$1.20 on spot, the on-demand job costs $10 \times 4 = 40$ dollars. The spot job with 30-minute saves costs $745 / 60 \times 1.20 = 14.90$ dollars. That is 2.4 hours more and 63% less.

### The best interval (optional)

> Optional, go deeper. You can skip this now and come back in Intermediate.

Let $C$ be the time for one save, $T$ the time between saves, and $M$ the average time between interruptions. For every minute of work:

- saves cost $C / T$
- lost work costs $T / (2M)$, because a stop comes once every $M$ minutes and loses $T / 2$

The total waste is $C/T + T/(2M)$. It is lowest where its slope is zero:

$$
-\frac{C}{T^2} + \frac{1}{2M} = 0
\quad\Rightarrow\quad
T = \sqrt{2\,C\,M}
$$

This is **Young's rule**, from 1974. In our example $M = 600 / 5 = 120$ minutes, so $T = \sqrt{2 \times 2 \times 120} = 21.9$, about **22 minutes**.

The bottom is flat: at 22 minutes our sum gives 739.5 minutes, against 745 at 30. Do not tune this for days.

The restart time is missing because it does not change the best $T$. It still costs you. If a huge image makes each restart slow, fix the image (lesson 9.6).

### And without any checkpoints? (optional)

> Optional, go deeper. You can skip this now and come back in Intermediate.

Now a stop throws away everything. The job ends only if one stretch of 10 hours passes without a stop. If stops arrive at random, on average every 2 hours, the chance of that is

$$
e^{-600/120} = e^{-5} = 0.0067
$$

That is one attempt in 148. The average computing time until it works is $M(e^{600/M} - 1) = 120 \times 147.4 \approx 17{,}700$ minutes, or 295 hours, before we even count restarts. At \$1.20 that is \$354, for a job that costs \$40 on demand.

### The warning

Do not plan to save only when the warning comes. It is short, and a best effort:

- **AWS:** [two minutes](https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/spot-instance-termination-notices.html), and none in advance if you chose hibernation.
- **Azure:** [up to 30 seconds](https://learn.microsoft.com/en-us/azure/virtual-machines/spot-vms).
- **Google Cloud:** by default [no delay before the shutdown begins, and then up to 30 seconds](https://docs.cloud.google.com/compute/docs/instances/spot) of best-effort shutdown. You can ask for a notice of 120 seconds when you create the machine.

A 20 GB checkpoint at 0.5 GB per second needs 40 seconds. That fits into two minutes and not into 30 seconds. So save on a clock, and treat the warning as a bonus.

Also, write the checkpoint under a temporary name and rename it when it is complete. Otherwise a stop during a save leaves a broken file for the restart to load.

### Who starts the next machine?

Our 6 minutes of restart assume that somebody asks for a new machine at once. At 3 in the morning, nobody does.

A **group of equal machines** does it for you. You give the cloud a template (type, image, disks, role, start script) and a number. If a machine fails its health check or is taken back, the group [starts another](https://docs.aws.amazon.com/autoscaling/ec2/userguide/auto-scaling-groups.html). It can also change the number with the load or by the clock.

Say you want 20 spot workers for a queue of files. Each runs 120 minutes on average, then is away for 6. It works for this share of the time:

$$
\frac{120}{120 + 6} = 0.952, \qquad 20 \times 0.952 = 19.0, \qquad 21 \times 0.952 = 20.0
$$

So ask for 21. Without the group you would lose a worker for good at every stop.

Let the group use several machine types and zones, so that one empty shelf does not stop you. AWS then recommends the [`price-capacity-optimized`](https://docs.aws.amazon.com/autoscaling/ec2/userguide/allocation-strategies.html) strategy, and advises against `lowest-price`, which has the highest risk of interruption.

Know three limits:

- **A healthy machine can have a dead program.** The basic check looks at the machine only. Add a check that asks your program.
- **It replaces, it does not resume.** The new worker must find its checkpoint or the next message in the queue ([9.16](../intermediate/16-queues-and-functions.md)). For one training run over many machines, see [9.22](../intermediate/22-batch-and-training.md).
- **It also "repairs" your clean-up.** Terminate one machine by hand, and the group starts a new one that bills. Delete the group itself: `aws autoscaling delete-auto-scaling-group --auto-scaling-group-name NAME --force-delete` removes its machines too.

## 6. The code (optional)

> Optional, go deeper. You can skip this now and come back in Intermediate.

The hand sum assumes exactly 5 stops. Real stops are random, and a longer run meets more of them. This is the core of the simulation:

```python
clock = done = 0.0
next_stop = rng.expovariate(1 / mean_gap)
starting = 0.0                              # minutes of restart still to do
while done < work:
    if clock > limit:
        return None
    piece = min(interval, work - done)
    end = clock + starting + piece + save
    if end <= next_stop:                    # the save finished in time
        clock, done, starting = end, done + piece, 0.0
    else:                                   # stopped: lose the piece, start again
        clock = next_stop
        next_stop = clock + rng.expovariate(1 / mean_gap)
        starting = restart
return clock
```

- `rng.expovariate(1 / mean_gap)` draws the time until the next stop. These stops have no memory: a machine that has run for an hour is not "due".
- A piece counts only if its save has finished. A stop during a save loses the whole piece.

**Is it correct?** Check it against a formula. For random stops, the average time to finish one segment of length $s$ (work plus save) with restart time $R$ is

$$
M \, e^{R/M} \left(e^{s/M} - 1\right)
$$

For 30-minute pieces, $s = 32$, so this is $120 \times 1.0513 \times 0.3056 = 38.6$ minutes. Twenty pieces take 771 minutes. That is more than the 745 of the hand sum, because extra time brings extra stops. The script has this as `expected_segment`.

### The experiment

> Run it yourself: `python code/spot_lab.py`

It compares nine intervals, with 2,000 simulated runs each. The test is fair: run number 17 meets the same moments of interruption for every interval.

How to read the table:

- **The lowest average is near Young's 22 minutes.** Then the rule is good enough for these values.
- **The lowest average is elsewhere.** Try `--save 20`. The rule assumes that a save is short compared with the time between stops. When this is not true, trust the simulation.
- **The p90 column is far above the average.** Nine of ten runs stay under this value, so use it for a deadline.
- **Some runs are unfinished.** The script then shows no average, because an average over only the lucky runs would mislead.

Then try a case where spot does **not** help: `--mean-gap 20 --spot 3.00`. If every interval costs more than the on-demand line at the top, rent on demand.

The weak point is `--mean-gap`. Nobody can promise it. Azure shows [eviction rates per hour](https://learn.microsoft.com/en-us/azure/virtual-machines/spot-vms), based on the past. A rate of 10% per hour means about one stop in 10 hours. Real stops come in groups: when a zone runs short, all your machines may go at once.

## 7. Same idea, three names

| Idea | AWS | Azure | Google Cloud |
|---|---|---|---|
| Virtual machine | EC2 instance | Virtual machine | Compute Engine instance |
| Spare capacity | Spot Instances | Spot Virtual Machines | Spot VMs |
| Group of equal machines | [Auto Scaling group](https://docs.aws.amazon.com/autoscaling/ec2/userguide/auto-scaling-groups.html) | [Virtual Machine Scale Set](https://learn.microsoft.com/en-us/azure/virtual-machine-scale-sets/overview) | [Managed instance group](https://docs.cloud.google.com/compute/docs/instance-groups) |
| Hold machines now | On-Demand Capacity Reservation | On-demand capacity reservation | Reservation |
| Block of GPUs with a date | Capacity Blocks for ML | See below | Future reservation in calendar mode |

### Where they truly differ

**How quota is counted.** AWS counts vCPUs per series group and region, and a stopped machine does not count. Azure has [two tiers](https://learn.microsoft.com/en-us/azure/virtual-machines/quotas): a total for the region and one per VM family, and you need room in both. Machines that are switched off still count there. Google Cloud counts [GPUs per region, plus a global GPU limit](https://docs.cloud.google.com/compute/resource-usage) for new projects.

**GPUs with a date.** AWS [Capacity Blocks](https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/ec2-capacity-blocks.html) can start up to eight weeks ahead, hold up to 64 machines each, are paid in advance and cannot be cancelled. AWS begins to stop the machines at 11:00 UTC on the last day. Google Cloud's Dynamic Workload Scheduler has two forms. [Flex-start](https://docs.cloud.google.com/compute/docs/instances/provisioning-models) waits until the machines are there and then runs for at most seven days. Calendar mode reserves up to 90 days. Azure's on-demand capacity reservations do not help with the largest GPUs: the [documentation](https://learn.microsoft.com/en-us/azure/virtual-machines/capacity-reservation-overview) lists the ND series and the NCads H100 v5 series as not supported.

**What "stopped" means.** On AWS, a stopped machine costs nothing for computing. On Azure, a machine that was shut down from inside is [*Stopped* and still billed](https://learn.microsoft.com/en-us/azure/virtual-machines/states-billing). Only *Deallocated* ends the charge.

## 8. Lab: one small machine, with nothing left behind

> **No cloud account?** Read steps 1 to 4. After each step, write down what still bills, and compare with the table below. In Project 2 you run a server on your own computer, for free. Nothing later needs this machine.

### What this can cost

Prices for Virginia: [machine](https://aws.amazon.com/ec2/pricing/on-demand/), [disk](https://aws.amazon.com/ebs/pricing/), [address](https://aws.amazon.com/vpc/pricing/). If you forget everything for 30 days (720 hours):

| Item | Sum | 30 days |
|---|---|---|
| `t3.micro` | 720 x \$0.0104 | \$7.49 |
| Public IPv4 address | 720 x \$0.005 | \$3.60 |
| Boot disk, 8 GB | 8 x \$0.08 | \$0.64 |
| Extra disk, 10 GB | 10 x \$0.08 | \$0.80 |
| **Total** | | **\$12.53** |

The two disks bill even when the machine is stopped. A T3 machine that is busy for a long time can cost more.

**First, a budget.** Replace the account number and the address:

```bash
export AWS_REGION=us-east-1
aws budgets create-budget --account-id 111122223333 \
  --budget '{"BudgetName":"lab-08","BudgetLimit":{"Amount":"10","Unit":"USD"},"TimeUnit":"MONTHLY","BudgetType":"COST"}' \
  --notifications-with-subscribers '[{"Notification":{"NotificationType":"ACTUAL","ComparisonOperator":"GREATER_THAN","Threshold":50,"ThresholdType":"PERCENTAGE"},"Subscribers":[{"SubscriptionType":"EMAIL","Address":"you@example.com"}]}]'
```

It sends a mail. It does not stop anything, and it is hours late (lesson 9.28).

### Step 1. Look at your walls

```bash
# Quota in vCPUs: standard series, then G series
aws service-quotas get-service-quota --service-code ec2 --quota-code L-1216C47A
aws service-quotas get-service-quota --service-code ec2 --quota-code L-DB2E81BA
# Which zones offer the GPU type at all?
aws ec2 describe-instance-type-offerings --location-type availability-zone \
  --filters Name=instance-type,Values=g6.xlarge
```

Could this account start one `g6.xlarge` today? If the G value is 0, you have found wall 1 without being refused. If it is 4 or more, wall 1 is open, but this says nothing about wall 2.

### Step 2. A way in without an open port

We open no port to the internet. Instead an agent on the machine calls out to AWS, and we connect through that ([Session Manager](https://docs.aws.amazon.com/systems-manager/latest/userguide/session-manager-prerequisites.html)). The machine needs a role for it (lesson 9.10), and your laptop needs the Session Manager plugin.

```bash
aws iam create-role --role-name lab-08 --assume-role-policy-document \
  '{"Version":"2012-10-17","Statement":[{"Effect":"Allow","Principal":{"Service":"ec2.amazonaws.com"},"Action":"sts:AssumeRole"}]}'
aws iam attach-role-policy --role-name lab-08 \
  --policy-arn arn:aws:iam::aws:policy/AmazonSSMManagedInstanceCore
aws iam create-instance-profile --instance-profile-name lab-08
aws iam add-role-to-instance-profile --instance-profile-name lab-08 --role-name lab-08

SG=$(aws ec2 create-security-group --group-name lab-08 \
  --description "no inbound" --query GroupId --output text)
```

A new security group lets nothing in and everything out.

### Step 3. Start it, with a trap

This uses your default network. The trap is the second disk, with `DeleteOnTermination` set to `false`.

```bash
ID=$(aws ec2 run-instances --instance-type t3.micro \
  --image-id resolve:ssm:/aws/service/ami-amazon-linux-latest/al2023-ami-kernel-default-x86_64 \
  --iam-instance-profile Name=lab-08 --security-group-ids "$SG" \
  --metadata-options HttpTokens=required \
  --block-device-mappings '[{"DeviceName":"/dev/sdf","Ebs":{"VolumeSize":10,"VolumeType":"gp3","DeleteOnTermination":false}}]' \
  --tag-specifications 'ResourceType=instance,Tags=[{Key=lab,Value=08}]' 'ResourceType=volume,Tags=[{Key=lab,Value=08}]' \
  --query 'Instances[0].InstanceId' --output text)
aws ec2 wait instance-running --instance-ids "$ID"
aws ssm start-session --target "$ID"
```

If the profile is called invalid or the session is refused, wait a minute and try again: roles and the agent need time. Inside, run `lsblk` and find both disks. Then type `exit`.

### Step 4. Stop it, then terminate it

```bash
aws ec2 stop-instances --instance-ids "$ID"
aws ec2 wait instance-stopped --instance-ids "$ID"
```

Say what still bills. (Both disks. The machine does not, and its automatic public address was given back.) Now terminate:

```bash
aws ec2 terminate-instances --instance-ids "$ID"
aws ec2 wait instance-terminated --instance-ids "$ID"
aws ec2 describe-volumes --filters Name=tag:lab,Values=08 --query 'Volumes[].[VolumeId,Size,State]'
```

A volume in state `available` belongs to no machine and bills every month until you delete it.

### Delete everything

```bash
for V in $(aws ec2 describe-volumes --filters Name=tag:lab,Values=08 --query 'Volumes[].VolumeId' --output text | tr '\t' '\n'); do
  aws ec2 delete-volume --volume-id "$V"
done
aws ec2 delete-security-group --group-id "$SG"
aws iam remove-role-from-instance-profile --instance-profile-name lab-08 --role-name lab-08
aws iam delete-instance-profile --instance-profile-name lab-08
aws iam detach-role-policy --role-name lab-08 --policy-arn arn:aws:iam::aws:policy/AmazonSSMManagedInstanceCore
aws iam delete-role --role-name lab-08

# All three lists must be empty
aws ec2 describe-instances --filters Name=tag:lab,Values=08 Name=instance-state-name,Values=pending,running,stopping,stopped --query 'Reservations[].Instances[].InstanceId'
aws ec2 describe-volumes --filters Name=tag:lab,Values=08 --query 'Volumes[].VolumeId'
aws ec2 describe-security-groups --filters Name=group-name,Values=lab-08 --query 'SecurityGroups[].GroupId'
```

The commands look at one region. The budget is free to keep. To remove it: `aws budgets delete-budget --account-id 111122223333 --budget-name lab-08`.

### The same in the other two

The same things bill here: machine, disk and address. Look up their prices and set a budget first.

**Azure.** Put everything in one resource group, and the end is one command:

```bash
az group create --name lab-08 --location eastus
az vm list-usage --location eastus -o table          # your quotas
az vm create --resource-group lab-08 --name lab --image Ubuntu2204 --size Standard_B1s \
  --nsg-rule NONE --generate-ssh-keys
az vm deallocate --resource-group lab-08 --name lab  # not "az vm stop"
az group delete --name lab-08
```

The trap: with the command line, [the system disk stays when you delete only the machine](https://learn.microsoft.com/en-us/azure/virtual-machines/delete), and it keeps billing. Delete the group.

**Google Cloud.** Use a fresh project, so that deleting the project removes everything:

```bash
gcloud compute regions describe us-central1          # your quotas
gcloud compute instances create lab-08 --zone=us-central1-a --machine-type=e2-micro
gcloud compute instances delete lab-08 --zone=us-central1-a
```

The trap: the default network of a project may already have a rule that opens SSH to the internet. Look at `gcloud compute firewall-rules list` before you start the machine.

## 9. Where it breaks

**The checkpoint is on the machine's own disk.** It survives a restart of the program and vanishes with the machine. Test it: kill the machine on purpose in the first hour.

**Spot for something that must answer.** One spot machine behind an API means an outage at a random moment. Use spot only for extra machines.

**The job ends and the machine does not.** A job that finished at 2 in the morning bills until someone wakes up. Let it shut the machine down as its last step (on Azure: deallocate).

## Exercises

**1. Quota.** Your G quota is 64 vCPUs. A `g6.xlarge` has 4 vCPUs and one GPU. A `g6.48xlarge` has 192 and eight. How many GPUs can you get? (Answer: 16, from sixteen `g6.xlarge`. The large type does not fit at all.)

**2. A slower save (optional, section 5).** A save takes 8 minutes, and a stop comes every 4 hours on average. What does Young's rule say? (Answer: $\sqrt{2 \times 8 \times 240} = 62$ minutes.)

**3. Harder (optional, section 6).** Add a two-minute warning to `simulate`: if the save fits into the warning, only the restart is lost. Compare it with saving on a clock alone. (Answer: put this first in the `else` branch. `begun = clock + starting; warned = next_stop - 2`, then `if save <= 2 and warned > begun: done += min(piece, warned - begun)`. With a 2-minute save, long intervals no longer hurt. With an 8-minute save, nothing changes.)

## Check yourself

<details>
<summary>A colleague bought a one-year Savings Plan to be sure of getting GPUs. What do you say?</summary>

It lowers the price and holds no machine. For certainty, reserve capacity.
</details>

## Summary

- A refusal has a cause: quota (you may not), capacity (there is none), or price (you will not pay it). 
- Check GPU memory, normal memory and network on the specification page. Compare cost per job, not per hour.
- On-demand buys freedom, spot buys a discount, reservations buy certainty. A commitment is a discount, not a machine.
- On spot, save from time to time, to storage that outlives the machine. (Optional part: the best interval is $\sqrt{2CM}$ minutes, and without checkpoints a long job may never finish.)
- A group of equal machines starts the replacement for you. To end it, delete the group and not its machines.
- Stopping is not deleting. Disks, snapshots, reserved addresses and reservations can outlive the machine. List them in every region you used.

**Next: [9.10 Who May Do What: Identity and Permissions](10-identity.md).** The machine runs, and its first request to storage is denied. We find out who the machine is.

## Further reading

- Young, *A First Order Approximation to the Optimum Checkpoint Interval* (Communications of the ACM, 1974). The source of the rule in section 5.
