<p align="center">
  <img width="100%" src="../images/banner.svg" alt="Cloud and Kubernetes cover">
</p>

<h1 align="center">9. Cloud and Kubernetes: Intermediate</h1>

<p align="center">What a working cloud team does: private systems, pipelines, clusters, signals and repairs.</p>

<p align="center">
  <a href="#lessons">Lessons</a> · <a href="#check">Check yourself</a> · <a href="../README.md">The whole course</a> · <a href="../../README.md">All courses</a>
</p>

| | |
| --- | --- |
| Start here | [9.13 Private Networks](13-private-networks.md) |
| Size | 15 lessons, 2 of them projects. About 38 hours for the lessons and 2 days for the projects |
| Before you start | The [Beginner](../beginner/README.md) level, or containers on a server and roles in a cloud from your work |
| Tools used | Docker, Terraform, GitHub Actions, kind, kubectl, Kueue, Envoy Gateway |
| Money | Kubernetes runs on your own computer, for free. Five labs use an account, and each has [a way without one](#cost) |
| Install | [Set up once](../README.md#setup) |
| Next level | [Advanced](../advanced/README.md) |

## Who this is for

You can put a service in a container, run it on a server and repair it. Now you want to build the systems that a team depends on, and be the one who finds out what is wrong.

**Start here if you can** build an image and name it by digest, say why a request is refused and another one gets silence, decide from a policy whether a role may read a file, and read a Terraform plan.

Take the check below. If you miss one or two questions, do the lessons that are named and come back. If you miss five or more, start with [Beginner](../beginner/README.md).

**You need a little more before these lessons:**

| Before lesson | Do this first |
| --- | --- |
| 9.14 and 9.22 | [5.6 Modules, Data and the Training Loop](../../05-deep-learning-vision-rl/beginner/06-training-loop.md), only for the parts on training |
| 9.16 | [3.6 Changing Data Safely](../../03-data-engineering/beginner/06-writing-and-transactions.md), if you have never used a unique key or a transaction |
| 9.17 | [1.22 Checks That Run by Themselves](../../01-python-software-engineering/intermediate/22-automatic-checks.md) |
| 9.18 | the image from [Project 1](../beginner/08-project-model-image.md), its steps 1 and 2 |

<a id="lessons"></a>
## Lessons

- 9.13 [Private Networks](13-private-networks.md)
- 9.14 [Storage That Feeds a GPU](14-storage.md)
- 9.15 [Secrets and Keys](15-secrets-and-keys.md)
- 9.16 [Queues, Events and Functions](16-queues-and-functions.md)
- 9.17 [From Commit to Production](17-from-commit-to-production.md)
- 9.18 **[Project 3: Private Batch Scoring](18-project-batch-scoring.md)**
- 9.19 [Kubernetes Is a Loop](19-kubernetes-is-a-loop.md)
- 9.20 [Scheduling and GPUs](20-scheduling-and-gpus.md)
- 9.21 [Scaling Up and Down](21-autoscaling.md)
- 9.22 [Batch Jobs and Training on a Cluster](22-batch-and-training.md)
- 9.23 [Serving on Kubernetes](23-serving-on-kubernetes.md)
- 9.24 [Storage and Secrets in Kubernetes](24-storage-in-kubernetes.md)
- 9.25 [Seeing What Runs](25-logs-metrics-traces.md)
- 9.26 [Find the Fault in a Cluster](26-find-the-fault.md)
- 9.27 **[Project 4: Train and Serve on Kubernetes](27-project-train-and-serve.md)**

First you build a system from parts of the cloud (9.13 to 9.18). Then you do the same work in a cluster (9.19 to 9.24). At the end you watch it, repair it and prove it (9.25 to 9.27).

**Did you skip optional parts in Beginner?** Now three of them help: "The best interval" in lesson [9.9](../beginner/09-renting-machines.md) before 9.22, and "GPU images" in lesson [9.6](../beginner/06-images.md) and "Is the GPU really working?" in lesson [9.3](../beginner/03-remote-work.md) before 9.20.

**Do you come for machine learning?** The services that train and serve a model for you are in Advanced: [9.30 Managed Training](../advanced/30-managed-training.md) and [9.31 Managed Endpoints](../advanced/31-managed-endpoints.md). You can read both after lesson 9.21.

<a id="cost"></a>
### What can cost money

All other lessons of this level are free. The prices were read on 23 December 2026.

| Lesson | If you forget the lab for 30 days | Without an account |
| --- | --- | --- |
| [9.13 Private Networks](13-private-networks.md) | \$8.13 | `python code/vpc_lab.py` |
| [9.14 Storage](14-storage.md) | **\$184.00**, for one machine with a fast network | `python code/storage_lab.py store`, then `model` |
| [9.15 Secrets and Keys](15-secrets-and-keys.md) | nothing. Going further: \$0.40 a month for a secret, \$1 for a key | step 1 needs only GitHub, then `python code/envelope_lab.py` |
| [9.16 Queues](16-queues-and-functions.md) | less than \$1 | Lab 1, `python code/queue_lab.py --lab` |
| [9.18 Project 3](18-project-batch-scoring.md) | about \$29 | parts 1 and 4, and reading parts 2 and 3 |
| [9.23 Serving](23-serving-on-kubernetes.md), optional part | a machine with a GPU, by the hour | leave it out |
| [9.27 Project 4](27-project-train-and-serve.md), optional part | up to about \$425, most of it for a GPU | leave it out. The project itself runs on your computer |

**Which cloud?** The labs from 9.13 to 9.18 are written out for AWS. On Azure or Google Cloud, read them, do the free way, and use the short commands for your cloud at the end of each lab. If you need a complete system on your cloud soon, read the lesson for [Azure](../advanced/34-azure-for-ml.md) or [Google Cloud](../advanced/35-google-cloud-for-ml.md) right after Project 3. It builds on that project, and it names a few lessons of Advanced on bills and endpoints that you can look up when you meet them.

<a id="example"></a>
## The running example in one page

Everything in this course carries one small model. It takes 30 numbers from a scan and gives a probability. The data has 569 rows and comes with scikit-learn. The model is small on purpose: the work is around it.

| Part | What it is |
| --- | --- |
| [`code/model_service/`](../code/model_service/) | the service and its Dockerfile |
| `/live` | is the program running? |
| `/ready` | may it get requests? No while the model loads, and no while it stops |
| `/predict` | takes a body such as `{"rows": [[30 numbers]]}` |
| `MODEL_PATH`, `WORK_MS`, `DRAIN_SECONDS` | settings: which model file, extra work per request, seconds between "not ready" and the end |
| `ml-data`, `ml-reader` | the bucket with the data, and the role that may read it |
| `shop` | the name of this service in the Kubernetes lessons |

**Words we use without explaining them again**

| Word | Meaning | Lesson |
| --- | --- | --- |
| digest | a hash that names exactly one image | [9.6](../beginner/06-images.md) |
| SIGTERM, SIGKILL | "please stop", and "you are stopped" | [9.2](../beginner/02-linux-on-a-server.md) |
| drain | say "not ready", serve what is still coming, then end | [9.7](../beginner/07-running-a-service.md) |
| role | an identity with rights that a program may take for a short time | [9.10](../beginner/10-identity.md) |
| plan, state | what Terraform wants to change, and what it remembers | [9.11](../beginner/11-infrastructure-as-code.md) |
| runbook | a page that tells a tired person what to check and what to do | [9.1](../beginner/01-the-job.md) |

<a id="check"></a>
## Check yourself before you start

<details>
<summary>1. A service answers on the server itself, and from outside the connection is refused. What do you check first?</summary>

On which address it listens. On `127.0.0.1` it answers only the machine itself. Gap: lesson [9.4](../beginner/04-networks.md).
</details>

<details>
<summary>2. A container ended with exit code 137. What do you know?</summary>

It was killed with SIGKILL, often because it used more memory than its limit, or because it did not stop in time. Gap: lessons [9.2](../beginner/02-linux-on-a-server.md) and [9.5](../beginner/05-container-from-scratch.md).
</details>

<details>
<summary>3. You change one line in <code>app.py</code>, and the build installs all packages again. Why?</summary>

The code is copied before the packages are installed, so every step after the copy runs again. Copy the list of packages first. Gap: lesson [9.6](../beginner/06-images.md).
</details>

<details>
<summary>4. Why do you deploy a digest and not the tag <code>1.0.0</code>?</summary>

A tag can be moved to another image. A digest always means the same bytes. Gap: lessons [9.6](../beginner/06-images.md) and [9.8](../beginner/08-project-model-image.md).
</details>

<details>
<summary>5. What is the difference between <code>/live</code> and <code>/ready</code>?</summary>

Not live means: restart me. Not ready means: send me nothing new, for example while the model loads or while I stop. Gap: lesson [9.7](../beginner/07-running-a-service.md).
</details>

<details>
<summary>6. 20 requests arrive each second and each takes 0.5 seconds. How many are inside at the same time?</summary>

$20 \times 0.5 = 10$ on average. Gap: lesson [9.7](../beginner/07-running-a-service.md).
</details>

<details>
<summary>7. One policy allows an action, another one denies it. What happens?</summary>

It is denied. One explicit deny wins over every allow. Gap: lesson [9.10](../beginner/10-identity.md).
</details>

<details>
<summary>8. How does a program on a rented machine get rights without a key in a file?</summary>

The machine has a role, and the cloud hands out credentials that expire. Gap: lesson [9.10](../beginner/10-identity.md).
</details>

<details>
<summary>9. A Terraform plan says "1 to add, 1 to destroy", and you changed only a name. What happened?</summary>

Some properties cannot change on a living thing, so it is destroyed and created again. For a bucket with data that is a disaster. Gap: lesson [9.11](../beginner/11-infrastructure-as-code.md).
</details>

<details>
<summary>10. A budget alert is set to \$10. What does it stop?</summary>

Nothing. It sends a mail, hours late. Gap: lesson [9.9](../beginner/09-renting-machines.md).
</details>

## What you can do at the end

- build a private network in which a job reaches its data and nothing else
- keep the storage from making an expensive machine wait
- run a system without a stored password, and rotate a key
- write a worker for which a second delivery changes nothing
- move one image from a commit to production, with a review, one lane and a way back
- run a model on Kubernetes: rights to a node, jobs, autoscaling, updates without a lost request
- find out what is wrong in a cluster, in an order that you can explain
- say with numbers what your system did, and compare it with what you predicted

You will have two projects to show: a system that scores files and survives a killed worker, and a cluster that trains and serves.

## What this level does not make you ready for

- **One particular cloud, in full.** You know the ideas, and one or two real systems. A team has its own cloud and its own habits, and you still need some weeks with them.
- **Being on call alone.** You know the order of the questions. Being calm at three in the morning comes from doing it with somebody who has done it before.
- **Senior roles.** These ask how much is enough, what it costs, who may do what, and which design wins. That is [Advanced](../advanced/README.md), and it also takes years of real work. Of the 67 senior adverts that we read on 24 December 2026, 54 gave a number of years, and the middle value was 5.
