# 9.40 Final Project: One Model, Two Ways

Two people argue about where a small model service should run. One says: "A container service. It costs nothing at night." The other says: "Kubernetes. At real traffic it is cheaper, and we know it." Neither has shown a number.

In this last project you settle such an argument properly. You put the same image and the same model on a service that is paid per request and on Kubernetes, either in Google Cloud (**Cloud Run** and **GKE Autopilot**) or for free on your own computer. You write the design, the cost and the number of copies *before* you build. Then you measure, live through a bad hour, defend your choice on a single page, and delete everything.

**You need:** lessons [9.10](../beginner/10-identity.md), [9.11](../beginner/11-infrastructure-as-code.md), [9.15](../intermediate/15-secrets-and-keys.md), [9.17](../intermediate/17-from-commit-to-production.md), [9.21](../intermediate/21-autoscaling.md), [9.26](../intermediate/26-find-the-fault.md), [9.27](../intermediate/27-project-train-and-serve.md), [9.28](28-cloud-bills.md), [9.29](29-capacity-and-promises.md), [9.36](36-sharing-a-cluster.md), [9.38](38-upgrading-a-cluster.md) and [9.39](39-losing-a-region.md). Also Docker with about 4 processors and 8 GB, `kind`, `kubectl`, and Python with NumPy. For the cloud path also: a Google Cloud project with billing, `gcloud`, Terraform or OpenTofu, and the [GKE plugin](https://docs.cloud.google.com/kubernetes-engine/docs/how-to/cluster-access-for-kubectl) (`gcloud components install gke-gcloud-auth-plugin`). **Time:** three to four days.

The code is in [`code/final_project/`](../code/final_project/). Run everything from there: `cd code/final_project`.

**What was tried, and what was not.** The cost sums were checked by hand. The gate and the traffic were tried with a toy server, the six faults on toy objects. **Nothing has touched a cloud, a cluster or a container,** and Terraform has not even parsed the Terraform files. Expect to fix something. The report is a blank form.

## What this can cost

**The free path costs nothing.** The table is for the cloud path, with prices for `us-central1`, read on 23 December 2026 on the pages for [Cloud Run](https://cloud.google.com/run/pricing) and [GKE](https://cloud.google.com/kubernetes-engine/pricing):

| What bills while nobody uses it | Per hour | Forgotten for 30 days (720 h) |
|---|---|---|
| Cloud Run with zero instances | \$0 | \$0 |
| GKE cluster fee | \$0.10 | \$72.00 |
| Two idle pods (section "Predict") | \$0.0601 | \$43.28 |

So a forgotten lab costs about \$115 a month, plus a little for the stored image and files. A monthly credit of \$74.40 covers the fee of one Autopilot cluster per billing account. Terraform creates a budget of \$20 with mails at 25% and 100%. It counts the cost *before* credits, so that a credit cannot hide a mistake. **A budget warns. It does not stop anything.**

## The task

| | Cloud Run | GKE Autopilot |
|---|---|---|
| Image | the same digest | the same digest |
| Model | the same private bucket, mounted read-only | the same |
| Identity | its own service account | its own Kubernetes service account |
| Way in | public address, but only for callers with a login | none: only from inside the cluster |
| Copies | 0 to 6 | 2 to 6 |

All of it is built by Terraform and one script. CI may push images without a stored key.

**Why not an Agent Platform endpoint?** It would be a fair second way too. But its containers must accept [`{"instances": ...}`](https://docs.cloud.google.com/gemini-enterprise-agent-platform/machine-learning/predictions/custom-container-requirements), and ours takes `{"rows": ...}`. It would also have to fetch the model from an address that the platform passes in. That is a small change, but then it is no longer the same image, and we would compare two things at once.

### The free path

| | Way 1: `gate.py` | Way 2: kind |
|---|---|---|
| What it is | a small front that starts and stops containers | the cluster of [Project 4](../intermediate/27-project-train-and-serve.md), with version 1 only |
| Copies | 0 to 6, by the same rule as Cloud Run | 2 to 6, by the autoscaler |
| Units | requests, and seconds in which a copy had work | seconds of pods |

You multiply these units by the published prices.

**Not tested here:** the start time of a real platform, the network between user and cloud, and the identity service. Say so in the report.

## The pass mark

| Check | Cloud path | Free path |
|---|---|---|
| Design | written before step 1, answered again at the end | the same |
| Same predictions | 50 rows: both services and your own computer agree within $10^{-9}$ | the same |
| Identity | each service reads the model (200), and gets 403 for another bucket | the pods' account may do nothing in the cluster, and the policy for the bucket gives the right four answers |
| Replaced copies | 0 failed requests of 6,000 while instances or pods are replaced | the same, while one container is stopped and two pods are deleted |
| Idle hour | Cloud Run reaches zero instances, GKE stays at 2 pods | zero containers after the idle time, 2 pods |
| Rebuild | `run.py down`, then `run.py up`, and all checks pass again | the same with `local.py` |
| Keyless CI | `main` can push an image, another branch cannot | the workflow of lesson 9.17: `main` reaches production, another branch is refused |
| Bad hour | users served before the cause is known, the cause proved, a review of one page | the same |
| Destroy | the lists at the end show nothing from this project | the same |
| Report | every cost has its formula, and the choice fits on one page | the same |

## Step 0: Write the design

*The request, an example:* a clinic sends scans during working hours, 20 a second. A doctor reads the probability for each. 99.9% of the requests must succeed.

Fill in [`design.md`](../code/final_project/design.md) and commit it. It asks for the promise and what an hour without the service costs the clinic, for capacity and the first limit (9.29), the cost of both ways (come back for this after step 1), who may do what and what each must be refused (9.36), the next upgrade (9.38), and a lost region (9.39).

Where the request says nothing, decide, and write "assumed". Then answer **five objections**, in two or three sentences each:

1. "Put everything on the service that is paid per request. Why own a cluster?"
2. "We will grow. Start with Kubernetes at once."
3. "Drop the second zone. It halves the bill."
4. "Next year ten times the traffic. What breaks first?"
5. "The support for our version ends in March. Who does it, and what can go wrong?"

You answer them again at the end, each with a number from your own run. Both answers stay in the file.

## Step 1: Predict

This step is the same for both paths. The load: 20 requests per second during 8 working hours on 22 days, so $8 \times 22 = 176$ busy hours a month. Each request uses 50 ms of processor time, which is $20 \times 0.05 = 1.0$ core.

### Copies

**GKE.** Each pod asks for 0.5 core, with a target of 60%. From 2 pods at 100%, `desired_replicas` gives $\lceil 2 \times 100/60 \rceil = 4$, as in project 9.27.

**Cloud Run.** Its [documentation](https://docs.cloud.google.com/run/docs/about-instance-autoscaling) gives a very similar rule: processor use, divided by the size of an instance, divided by a target of 60%. An instance has 1 core here:

$$
\left\lceil \frac{1.0 / 1}{0.6} \right\rceil = \lceil 1.67 \rceil = 2
$$

It applies a second rule to the requests inside and takes the larger result. With $20 \times 0.05 = 1$ request inside and room for 10 per instance, that one asks for only 1.

Two instances with 1 core, four pods with half a core: both keep 2 cores ready for 1 core of work.

### Cost: Cloud Run

We pay for an instance only while it handles at least one request. As an upper bound, assume that both instances are busy in every second of the 176 hours:

- Instance time: $2 \times 176 \times 3600 = 1{,}267{,}200$ s
- Processor: $1{,}267{,}200 \times 0.000024 = \$30.41$
- Memory, 0.5 GiB: $633{,}600 \times 0.0000025 = \$1.58$
- Requests: $12.672$ million $\times\ 0.40 = \$5.07$

**Total: \$37.07** a month, or \$31.05 after the free tier.

### Cost: GKE Autopilot

You pay for what the pods *ask for*, busy or not. And here is a line that many people miss. To mount a bucket, GKE [adds a second container](https://docs.cloud.google.com/kubernetes-engine/docs/how-to/cloud-storage-fuse-csi-driver-sidecar) to each pod, which asks for 0.25 core unless you say otherwise. Next to our 0.5 core, that is half as much again. We set it to 0.1. One pod per hour then costs:

| | Asked for | Price | Cost |
|---|---|---|---|
| Processor | 0.5 + 0.1 = 0.6 | \$0.0445 | \$0.02670 |
| Memory | 0.5 + 0.125 = 0.625 GiB | \$0.0049225 | \$0.00308 |
| Disk | 1 + 1 = 2 GiB | \$0.0001389 | \$0.00028 |
| **Together** | | | **\$0.030054** |

There are 4 pods in 176 hours and 2 pods in the other $730 - 176 = 554$: $704 + 1{,}108 = 1{,}812$ pod-hours. That is $1{,}812 \times 0.030054 = \$54.46$, plus the fee of $730 \times 0.10 = \$73.00$. **Total: \$127.46**, or \$54.46 if the credit covers the fee.

### Where would it flip?

Ask how the answer changes with the busy hours $h$. An hour of Cloud Run costs at most

$$
7200 \times (0.000024 + 0.5 \times 0.0000025) + \frac{72{,}000 \times 0.40}{10^6} = 0.1818 + 0.0288 = \$0.2106
$$

GKE costs $4 \times 0.03005 = 0.1202$ in a busy hour and $0.0601$ in a quiet one. Without the fee, both are equal when

$$
0.2106\,h = 0.1202\,h + 0.0601\,(730 - h)
\quad\Rightarrow\quad h = \frac{43.88}{0.1505} \approx 292
$$

So below about 292 busy hours a month, or 40% of the time, Cloud Run is cheaper. Above it, GKE is. With the fee on top, the sum gives 777 hours, and a month has only 730: for *one* service of this size, GKE never wins on price. Ten services in one cluster would share the fee.

> Run it yourself: `python predict.py --busy-hours 176`, then try 100, 400 and 700

Copy the predictions into the report **now**, and commit it. Then you cannot adjust them later.

## Step 2: Build it

### Free path

> Run it yourself: `python gate.py --check` and `python local.py check` (no Docker), then `python local.py up`

`up` does steps 1 and 4 of Project 4. A cluster called `ama` is used if it exists, and its models are trained again. Then start way 1 in a second window and leave it open:

```bash
python gate.py --idle 60
```

It writes one line to `usage.jsonl` for each copy that ends. The whole rule is in `Gate.tick`.

### Cloud path

Two services must be on before Terraform can manage the rest:

```bash
gcloud auth login && gcloud auth application-default login
gcloud config set project YOUR_PROJECT
gcloud services enable cloudresourcemanager.googleapis.com serviceusage.googleapis.com
gh api repos/OWNER/REPOSITORY --jq .id      # the number of your repository
```

Write `terraform.tfvars` in the project folder. Git ignores it:

```hcl
project              = "your-project"
billing_account      = "000000-000000-000000"
caller               = "user:you@example.com"
github_repository_id = "123456789"
```

> Run it yourself: `python run.py up` (it asks before it creates anything)

**Read the plan before you type "yes".**

There is a chicken-and-egg problem: the service needs an image, the image needs a registry, and the registry comes from Terraform. So `up` applies twice. While the variable `image` is empty, Terraform skips the service. Then the script builds the image for x86, because [Cloud Run needs `linux/amd64`](https://docs.cloud.google.com/run/docs/container-contract), pushes it, and notes its **digest**. It trains the model with this image, uploads it, and applies again.

#### Three parts of `main.tf` to understand

**The identity.** The role is given on one bucket, not on the project:

```hcl
resource "google_storage_bucket_iam_member" "run_reads_models" {
  bucket = google_storage_bucket.models.name
  role   = "roles/storage.objectViewer"
  member = google_service_account.run.member
}
```

The pods get the same role under a name built from their namespace and service account: `.../subject/ns/model/sa/model`. No key exists in either case.

**The CI login.** The provider accepts a token only if two things in it match:

```hcl
attribute_condition = "assertion.repository_id == '...' && assertion.ref == 'refs/heads/main'"
```

It checks the repository's *number*. A name can be given up and registered by a stranger. This also avoids a trap from lesson 9.15: repositories created after 15 July 2026 have numbers inside the token's `sub` field, so older examples that compare it with `repo:owner/name:...` do not match. CI may only push images. Deploying stays with you.

**The random suffix.** A deleted identity pool keeps its name [for 30 days](https://docs.cloud.google.com/iam/docs/manage-workload-identity-pools-providers). Without a new suffix, your "rebuild from nothing" would fail on the same day.

## Step 3: Test it

### Free path

```bash
python local.py same
python local.py access
python local.py load
python local.py replace
python local.py idle
python local.py units
```

- **`access`** asks the cluster four questions about the pods' account. Each answer must be "no". Then the policy evaluator of lesson 9.10 gets four requests, and may allow only reading a file under `models/`.
- **`load`** sends 6,000 requests to each way. `busy` is the time that a service paid per request would bill, `alive` the time that the containers existed.
- **`replace`**: if the front loses requests, look at the drain. The copy must serve for longer than the front needs to notice.
- **`idle`** waits for zero copies, then times two requests. The difference is the start of a container on *your* computer, not of Cloud Run.
- **`units`** puts the last load into the formulas of step 1.

For CI, do part 2 of the lab in lesson [9.17](../intermediate/17-from-commit-to-production.md). Then add another branch to its trigger. The environment `production` must refuse it.

### Cloud path

```bash
python run.py same
python run.py access
python run.py load
python run.py replace
```

**`same`** sends 50 rows to both services and to `predict` on your computer. A gap near $10^{-3}$ is no rounding error. Look for a different model file.

**`access`** runs `probe.py` *as* each service. It must read the model and must be refused for the other bucket. A 404 would not count: that may only mean that the file does not exist. If both answers are 200, somebody gave a role on the whole project.

**`load`** sends 20 requests per second for 5 minutes, without retries. **Do not compare the two waiting times.** Cloud Run is tested from your computer, over the internet with a new TLS connection each time. GKE is tested from a pod next door. The numbers mostly show the road. Compare each with its own earlier runs. While the load runs, look at the number of copies: `kubectl get hpa -n model`, and the page "Metrics" of the Cloud Run service.

**`replace`** repeats the load while a new revision or new pods take over. On GKE you can also delete one pod. On Cloud Run you cannot kill one instance yourself, so a new revision is the closest test. An instance there gets SIGTERM and then [10 seconds](https://docs.cloud.google.com/run/docs/container-contract) before it is killed. Our longest request must fit in that.

**The CI test.** Copy `ci.yaml` into `.github/workflows/`, fill in the two values from `terraform output`, and push to `main`. Then add another branch to its trigger and push there. The login step must fail. If it passes, the condition is not doing its work.

**The idle hour.** Send nothing for an hour. Cloud Run may keep an instance for up to 15 minutes, which is not billed with our setting. After that, the first request pays with a cold start. Measure it:

```bash
curl -s -o /dev/null -w '%{time_total}\n' -H "Authorization: Bearer $(gcloud auth print-identity-token)" \
  "$(terraform output -raw url)/ready"
```

Do it twice in a row. The difference is roughly the price of zero.

## Step 4: A bad hour

This step runs on the **kind** cluster in both paths, so that a fault cannot cost money. On the cloud path, run `python local.py up` now. **Do not open `incident.py`:** the answers are in the code, and a search finds them. Read them first, and you lose the exercise.

**1. Write your alarms.** `python incident.py --help` shows the form of `alarms.json`. At most five. Every 10 seconds you get six signals: `failed` and `wrong` (shares of the requests; the traffic sends one row with a known answer), `p95` in seconds, the number of pods `ready` and `waiting`, and `restarts`. Delete an alarm if you would do nothing when it rings.

**2. Ten calm minutes.** `python incident.py calm` sends traffic without a fault. The load grows from 10 to 44 requests a second, which is normal here. More than one alarm means that your rules are wrong. If requests fail here, give Docker more processors.

**3. Break it.**

```bash
python incident.py plant --seed 5     # seeds 1 to 6 are six different faults
python incident.py watch              # in a second window
```

Within five minutes, one thing breaks.

**4. Users first.** Save the evidence, take the smallest step that helps, and only then look for the cause (lesson 9.26). Use `kubectl --context kind-ama -n ama`. Write down each time at once, with `python incident.py mark noticed`, then `helped`, `understood` and `repaired`. Stop after an hour, found or not. The traffic ends then.

**5. Close it.** `python incident.py end` counts the damage, names the fault and builds everything again. Keep `incident.json`, with the seeds and the times. Git ignores it, and `usage.jsonl` too. To hand them in with your report, use `git add -f incident.json usage.jsonl`.

**6. Write the review**, one page, in [`review.md`](../code/final_project/review.md). It asks for the four times, the share of the error budget, why nothing warned earlier, and one change with an owner and a date. No blame.

*The budget by hand.* A month has $20 \times 176 \times 3600 = 12{,}672{,}000$ requests, so 99.9% allows 12,672 failures. If 20 requests a second fail for 8 minutes, that is $20 \times 480 = 9{,}600$, or 76% of the month. `end` does this sum with your failures. It leaves out wrong answers. Would you?

- **`end` names another fault than you.** Did you prove a cause, or see a symptom?
- **No alarm rang, and `wrong` is high.** Every light was green. Which alarm was missing?

After the review, do a second seed. Your change should make one of the four times shorter.

## Step 5: Explain the gap

**On the free path**, `units` has the numbers. **On the cloud path,** costs appear in the billing report with a delay, so look a day later, filtered by project. A lab of a few hours has no monthly bill. So compare **units**, not dollars: instance-seconds, pod-hours, requests. Put the measured units into your formula.

Likely reasons for a gap, in the order in which I would check them:

1. **More processor time per request** than 50 ms, because the web server works too. At 62 ms the same rules give 3 instances and 5 pods.
2. **The upper bound.** Cloud Run instances are not busy in every second, so its real bill should be lower. Each stretch of work is rounded up to 100 ms, which takes some of that back.
3. **The autoscaler is slow to go down.** Kubernetes waits [5 minutes by default](https://kubernetes.io/docs/concepts/workloads/autoscaling/horizontal-pod-autoscale/) before it removes pods.
4. **A line you forgot**: logs, traffic to the internet, the test pod.

## Step 6: The report

| | Predicted | Measured |
|---|---|---|
| Processor time per request, ms | 50 | fill in |
| Copies of way 1 under load | 2 | fill in |
| Pods under load | 4 | fill in |
| Way 1, billed seconds in 5 minutes | at most 600 | fill in |
| Failed requests while replacing: way 1, way 2 | 0, 0 | fill in |
| Largest gap in the predictions | below $10^{-9}$ | fill in |
| First request after the idle time, seconds | fill in | fill in |
| Cost per month, way 1 | \$37.07 | from measured units |
| Cost per month, way 2, with the fee | \$127.46 | from measured units |
| Busy hours at which it flips, without the fee | 292 | from measured units |
| Bad hour: minutes to noticed, helped, understood, repaired | your guess | fill in |
| Bad hour: share of the error budget | your guess | fill in |

Then write **one page** with your choice, in this order:

1. The choice, in one sentence.
2. The two or three numbers that decided it.
3. What the other way does better. If you find nothing, look again.
4. The fact that would change your mind, with a number: "above 292 busy hours", "a fourth service".
5. What moving to the other way would take. Here it is little, because the image, the model and the interface are the same.

Then go back to `design.md` and answer the five objections again, each with a number from your run.

Price is only one line. A team without a cluster also pays in working hours. Lesson [9.32](32-choosing.md) shows how to put hours into the sum.

## The same in the other two

| Part | Google Cloud | AWS | Azure |
|---|---|---|---|
| Container service | Cloud Run | ECS on Fargate | Container Apps |
| Managed Kubernetes | GKE Autopilot | [EKS Auto Mode](https://docs.aws.amazon.com/eks/latest/userguide/automode.html) | [AKS Automatic](https://learn.microsoft.com/en-us/azure/aks/intro-aks-automatic) |
| Model file | Cloud Storage, mounted | S3 | Blob Storage |
| Pod identity | Workload Identity Federation for GKE | EKS Pod Identity | Microsoft Entra Workload ID |
| Images | Artifact Registry | ECR | Container Registry |

*The trap* is the mounted bucket. Container Apps can mount Azure Files, but [not Blob Storage](https://learn.microsoft.com/en-us/azure/container-apps/storage-mounts). On ECS, look at the [volume types](https://docs.aws.amazon.com/AmazonECS/latest/developerguide/using_data_volumes.html) first. The way that works everywhere is a small step at the start of the container that downloads the model.

## Delete everything

**Free path** (and the kind cluster of step 4): stop `gate.py` with Ctrl+C, then

```bash
python local.py down
```

It ends with the lists of `kind get clusters` and `docker ps`. No line may name `ama`. Your measurements stay.

**Cloud path:**

```bash
python run.py down
```

`down` runs `terraform destroy` and then lists services, clusters, machines, disks, networks, load balancers, buckets, images and accounts. Nothing with `ama-final`, `-models-` or `-other-` may appear. Terraform deletes only what is in its state, so these lists matter more than its last line. If `destroy` stops halfway, run it again. Do not delete the state file: it is the only list of what still exists.

Two things stay on purpose. The APIs remain switched on, which costs nothing by itself. The identity pool is marked as deleted for 30 days.

Look at the billing report again after two days.

## Where it breaks

- **`replace` changes the setup behind your back.** It sets the variable `restart`. The next plain `apply` sets it back and starts one more revision. That is the disagreement between a script and a file from lesson 9.11.
- **`force_destroy = true`** lets Terraform delete a bucket with its files. Right for a lab, dangerous for real models. The same is true for the soft delete that we switch off. By default it [keeps deleted files for 7 days](https://docs.cloud.google.com/storage/docs/soft-delete), and you pay for them.
- **Overwriting `v1/model.json`.** Running copies keep the old model in memory, new ones load the new file, and both say "v1". Write each version to its own folder.
- **The state is on your laptop.** For one person and one week that is fine. For a team, it belongs in a locked, shared place.

## Go further

1. **By hand.** The traffic is the same, but Cloud Run must always keep one instance warm. An idle instance costs \$0.0000025 per vCPU-second and the same per GiB-second. What does it add in the 554 quiet hours?
2. **By hand.** What does one GKE pod cost per hour if you leave the second container at its default of 0.25 core and 0.25 GiB, with 5 GiB of disk?
3. **Think.** A colleague gives the CI identity the right to deploy as well. What can somebody now do who can push to `main`?

<details>
<summary>Answers</summary>

1. $554 \times 3600 = 1{,}994{,}400$ s. With 1 vCPU and 0.5 GiB: $1{,}994{,}400 \times 1.5 \times 0.0000025 = \$7.48$ a month. Often that is a fair price for no cold start.
2. Processor $0.75 \times 0.0445 = 0.03338$, memory $0.75 \times 0.0049225 = 0.00369$, disk $6 \times 0.0001389 = 0.00083$. Together \$0.0379, about 26% more than \$0.03005.
3. Run any code as the service, with everything that the service may read. So pushing to `main` becomes a production right. Protect the branch, require a review, and keep the service's own rights small.
</details>

## Summary

- Predict in units, commit the prediction, then measure. The gap is where you learn.
- Paying per request wins when the machine would mostly wait. The flip point says when that ends.
- One image, one model file and one interface keep the choice open.
- Test identity by trying what must fail, and test deletion by listing what is left.

You can now take a model from a laptop to a cloud: design it with numbers, package it, give it the smallest identity it needs, run it in two ways, say how much is enough, predict the bill, repair it under pressure, and remove every trace. This is the end of the course. The life after the launch, when the data changes and the model gets worse without any error, comes next. **Next: [course 10, MLOps](../../10-mlops/README.md).**

## Further reading

All pages opened on 2026-12-23.

- [Cloud Run: instance autoscaling](https://docs.cloud.google.com/run/docs/about-instance-autoscaling), with both rules.
- [Cloud Run: Cloud Storage volume mounts](https://docs.cloud.google.com/run/docs/configuring/services/cloud-storage-volume-mounts).
- [GKE Autopilot: resource requests](https://docs.cloud.google.com/kubernetes-engine/docs/concepts/autopilot-resource-requests). Autopilot may raise what you ask for.
- [Workload Identity Federation with deployment pipelines](https://docs.cloud.google.com/iam/docs/workload-identity-federation-with-deployment-pipelines), with the advice to use numbers and not names.
