# 9.40 Final Project: One Model, Two Ways

Two people argue about where a small model service should run. One says: "A container service. It costs nothing at night." The other says: "Kubernetes. At real traffic it is cheaper, and we know it." Neither has shown a number.

In this last project you settle such an argument properly. You put the same image and the same model on **Cloud Run** and on **GKE Autopilot**, Google's managed Kubernetes. You write down the cost and the number of copies *before* you build. Then you measure, explain the gap, choose one on a single page, and delete everything.

**You need:** lessons [9.10](../beginner/10-identity.md), [9.15](../intermediate/15-secrets-and-keys.md), [9.11](../beginner/11-infrastructure-as-code.md), [9.28](28-cloud-bills.md), [9.21](../intermediate/21-autoscaling.md) and [9.27](../intermediate/27-project-train-and-serve.md), a Google Cloud project with billing, and `gcloud`, Terraform or OpenTofu, Docker and `kubectl` with the [GKE plugin](https://docs.cloud.google.com/kubernetes-engine/docs/how-to/cluster-access-for-kubectl) (`gcloud components install gke-gcloud-auth-plugin`). **Time:** about two days.

The code is in [`code/final_project/`](../code/final_project/). **It has never touched a cloud.** The cost sums were checked by hand, and the Terraform was written from the documentation but not even parsed by Terraform. Expect to fix something. The report at the end is a blank form.

## What this can cost

Prices for `us-central1`, read on 23 December 2026 on the pages for [Cloud Run](https://cloud.google.com/run/pricing) and [GKE](https://cloud.google.com/kubernetes-engine/pricing):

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

## The pass mark

| Check | Bar |
|---|---|
| Same predictions | 50 rows: both services and your own computer agree within $10^{-9}$ |
| Identity | each service reads the model (200), and gets 403 for another bucket |
| Replaced copies | 0 failed requests of 6,000 while instances or pods are replaced |
| Idle hour | Cloud Run reaches zero instances, GKE stays at 2 pods |
| Rebuild | `run.py down`, then `run.py up`, and all checks pass again |
| Keyless CI | `main` can push an image, another branch cannot |
| Destroy | the lists at the end show nothing from this project |
| Report | every cost has its formula, and the choice fits on one page |

## Step 1: Predict

The design: 20 requests per second during 8 working hours on 22 days, so $8 \times 22 = 176$ busy hours a month. Each request uses 50 ms of processor time, which is $20 \times 0.05 = 1.0$ core.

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

> Run it yourself: `python run.py up` (from `code/final_project/`; it asks before it creates anything)

**Read the plan before you type "yes".**

There is a chicken-and-egg problem: the service needs an image, the image needs a registry, and the registry comes from Terraform. So `up` applies twice. While the variable `image` is empty, Terraform skips the service. Then the script builds the image for x86, because [Cloud Run needs `linux/amd64`](https://docs.cloud.google.com/run/docs/container-contract), pushes it, and notes its **digest**. It trains the model with this image, uploads it, and applies again.

### Three parts of `main.tf` to understand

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

## Step 4: Explain the gap

Costs appear in the billing report with a delay, so look a day later, filtered by project. A lab of a few hours has no monthly bill. So compare **units**, not dollars: instance-seconds, pod-hours, requests. Put the measured units into your formula.

Likely reasons for a gap, in the order in which I would check them:

1. **More processor time per request** than 50 ms, because the web server works too. At 62 ms the same rules give 3 instances and 5 pods.
2. **The upper bound.** Cloud Run instances are not busy in every second, so its real bill should be lower. Each stretch of work is rounded up to 100 ms, which takes some of that back.
3. **The autoscaler is slow to go down.** Kubernetes waits [5 minutes by default](https://kubernetes.io/docs/concepts/workloads/autoscaling/horizontal-pod-autoscale/) before it removes pods.
4. **A line you forgot**: logs, traffic to the internet, the test pod.

## Step 5: The report

| | Predicted | Measured |
|---|---|---|
| Processor time per request, ms | 50 | fill in |
| Cloud Run instances under load | 2 | fill in |
| Pods under load | 4 | fill in |
| Cloud Run instance-seconds in 5 minutes | at most 600 | fill in |
| Failed requests while replacing: Cloud Run, GKE | 0, 0 | fill in |
| Largest gap in the predictions | below $10^{-9}$ | fill in |
| First request after an idle hour, seconds | fill in | fill in |
| Cost per month, Cloud Run | \$37.07 | from measured units |
| Cost per month, GKE, with the fee | \$127.46 | from measured units |
| Busy hours at which it flips, without the fee | 292 | from measured units |

Then write **one page** with your choice, in this order:

1. The choice, in one sentence.
2. The two or three numbers that decided it.
3. What the other way does better. If you find nothing, look again.
4. The fact that would change your mind, with a number: "above 292 busy hours", "a fourth service".
5. What moving to the other way would take. Here it is little, because the image, the model and the interface are the same.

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

You can now take a model from a laptop to a cloud: package it, give it the smallest identity it needs, run it in two ways, build it from code, predict the bill, and remove every trace. What this course did not cover is the life after the launch, when the data changes and the model gets worse without any error. **Next: course 10, MLOps.**

## Further reading

All pages opened on 2026-12-23.

- [Cloud Run: instance autoscaling](https://docs.cloud.google.com/run/docs/about-instance-autoscaling), with both rules.
- [Cloud Run: Cloud Storage volume mounts](https://docs.cloud.google.com/run/docs/configuring/services/cloud-storage-volume-mounts).
- [GKE Autopilot: resource requests](https://docs.cloud.google.com/kubernetes-engine/docs/concepts/autopilot-resource-requests). Autopilot may raise what you ask for.
- [Workload Identity Federation with deployment pipelines](https://docs.cloud.google.com/iam/docs/workload-identity-federation-with-deployment-pipelines), with the advice to use numbers and not names.
