<p align="center">
  <img width="100%" src="images/banner.svg" alt="Cloud and Kubernetes cover">
</p>

<h1 align="center">9. Cloud and Kubernetes</h1>

<p align="center">Three levels, from one Linux server to the platform under a whole company's models.</p>

<p align="center">
  <a href="#levels">Choose a level</a> · <a href="#lessons">Lessons</a> · <a href="../README.md">All courses</a> · <a href="../docs/faq.md">FAQ</a>
</p>

| | |
| --- | --- |
| Start here | [Choose a level](#levels) |
| Size | 40 lessons in 3 levels, 5 of them projects. Three of the 40 are one lesson for three clouds, and you read one of them |
| Level | Beginner, Intermediate, Advanced |
| Before you start | Beginner needs Python up to lesson 1.8 and the shell. The page of each level says what it needs |
| Money | Every level can be done for free. [Cloud labs cost money](#money): each one states the cost first and ends by deleting everything |
| Tools used | Linux, Docker, Terraform, kind, kubectl, FastAPI, boto3, and AWS, Azure or Google Cloud |
| Code | [code/](code/) |

A cloud or platform engineer keeps the machines, networks and clusters under a service working. This course does it with one small model that has to answer requests. It follows the way that work grows: first you run one server by the book, then you build and repair the systems of a team, then you decide what to run, how much of it, and by which rules.

<a id="levels"></a>
## Choose a level

| | [Beginner](beginner/README.md) | [Intermediate](intermediate/README.md) | [Advanced](advanced/README.md) |
| --- | --- | --- | --- |
| Start here if you can | write a small Python program and move around in a shell | run a container on a server, read a policy and a Terraform plan | run a service on Kubernetes and find a fault in it |
| You learn to | put a model on a server, and repair it with a runbook | build private systems, pipelines and clusters that a team depends on | plan, price, protect and upgrade a platform, and defend the choice |
| Lessons | 9.1 to 9.12 | 9.13 to 9.27 | 9.28 to 9.40 |
| Time | about 26 hours, and projects of half a day and 1 to 2 days | about 38 hours and 2 projects of one day | about 28 hours with one cloud, and a project of 3 to 4 days |
| At the end | one server that you can build again from files | a system that scores files, and a cluster that trains and serves | a design, one model run in two ways, and a bad hour |

**Not sure?** The page of each level has a short check. Each question names the lesson that closes the gap. You may start at any level, and stop at the end of any level.

**Is this enough for a job?** Beginner alone is not enough for most jobs with a title such as Cloud Engineer or Platform Engineer. We read 172 adverts for cloud, platform and reliability engineers on 24 December 2026. 55 had no word such as Senior or Staff in the title. 49 of those gave a number of years, and the middle value was 3. Each page says what its level makes you ready for, and what it does not.

## How to take the course

1. Take the check on the page of a level, and start where you miss only a few questions.
2. Choose **one** cloud and stay with it, see [below](#clouds). You do not need an account.
3. Read the lessons of a level in order. In Beginner, skip what is marked optional.
4. Do the sums on paper before you read the answer. Then run the script. A lesson gives the command and says how to read the result.
5. Build the project at the end of the level before you go on. Put it in a repository of your own.

<a id="clouds"></a>
### One cloud is enough

The ideas are the same in AWS, Azure and Google Cloud, and each lesson says what the parts are called in all three and where they truly differ. The full labs are not the same everywhere:

| Full lab on | Lessons |
| --- | --- |
| Your own computer | 9.1 to 9.8, 9.12, 9.17, 9.19 to 9.29, 9.32, 9.36 to 9.40 |
| AWS | 9.9 to 9.11, 9.13 to 9.16, 9.18, 9.30, 9.33 |
| Azure | 9.31, 9.34 |
| Google Cloud | 9.35, one of the two paths in 9.40, and an optional part of 9.27 |

Take the cloud of your employer, or the one that adverts near you name. If you have no preference, take AWS, because most full labs here use it. On another cloud, read the AWS lab, do its free way, and use the short commands for your cloud in the same lesson. Your cloud then gets a complete lesson of its own in Advanced: [AWS](advanced/33-aws-for-ml.md), [Azure](advanced/34-azure-for-ml.md) or [Google Cloud](advanced/35-google-cloud-for-ml.md). The Kubernetes lessons fit all of them, because they run on your own computer.

<a id="money"></a>
### Money, and the way without an account

**Without an account** you can do every lesson and every project. Each cloud lab begins with a box, "No cloud account?", that says what to do instead. You then know how the parts work, and you have not touched a real cloud. Say so honestly when somebody asks.

**With an account,** follow four rules. Set a budget alert before the first lab (lesson [9.9](beginner/09-renting-machines.md) or [9.10](beginner/10-identity.md)). It sends a mail, hours late, and stops nothing. Read "What this can cost" before you type. Delete on the same day. Run the commands at the end that list what is left. The page of each level shows what every lab costs if you forget it for 30 days. The highest number is \$184, in lesson [9.14](intermediate/14-storage.md), apart from optional parts with a GPU.

<a id="setup"></a>
### Set up once

Course 1 starts scripts with `uv run`. Here we write `python`, so make one environment for the whole course. In a terminal, go to the folder `09-cloud-kubernetes/` and type:

```bash
uv venv
source .venv/bin/activate        # on Windows: .venv\Scripts\activate
python code/path_lab.py
```

Type the `activate` line again in each new terminal. Commands in the lessons run from this folder. Where a lesson says `cd` first, it works inside one folder of `code/`. Most scripts need nothing else. Before Project 1, add the packages of the model service and the tests:

```bash
uv pip install -r code/model_service/requirements.txt pytest
```

Other tools come when you need them:

| Before lesson | Install |
| --- | --- |
| 9.2 | [Multipass](https://documentation.ubuntu.com/multipass/latest/), for a Linux machine on your own computer that you may break |
| 9.5 | [Docker](https://docs.docker.com/get-started/get-docker/) with Compose |
| 9.9 | the command line of your cloud, only if you have an account |
| 9.11 | [Terraform](https://developer.hashicorp.com/terraform/install) or OpenTofu, only for the lab with an account |
| 9.14 | `uv pip install boto3`, only with an AWS account |
| 9.15 | `uv pip install cryptography` |
| 9.19 | [kind](https://kind.sigs.k8s.io/docs/user/quick-start/) and [kubectl](https://kubernetes.io/docs/tasks/tools/). Give Docker about 4 processors and 8 GB of memory for the larger labs |
| 9.33 | `uv pip install "boto3[crt]"`, also without an account |

What an environment is: lesson [1.18](../01-python-software-engineering/beginner/18-packages-and-environments.md).

<a id="lessons"></a>
## Lessons

### [Beginner](beginner/README.md)

- 9.1 [The Job: From a Laptop to a Service People Use](beginner/01-the-job.md)
- 9.2 [Linux on a Server](beginner/02-linux-on-a-server.md)
- 9.3 [Remote Work That Survives](beginner/03-remote-work.md)
- 9.4 [Networks](beginner/04-networks.md)
- 9.5 [A Container from Linux Parts](beginner/05-container-from-scratch.md)
- 9.6 [Images That Build Fast and Stay Small](beginner/06-images.md)
- 9.7 [Running a Model Service](beginner/07-running-a-service.md)
- 9.8 **[Project 1: Ship One Model as an Image](beginner/08-project-model-image.md)**
- 9.9 [Renting Machines](beginner/09-renting-machines.md)
- 9.10 [Who May Do What: Identity and Permissions](beginner/10-identity.md)
- 9.11 [Infrastructure as Code](beginner/11-infrastructure-as-code.md)
- 9.12 **[Project 2: One Service on One Server](beginner/12-project-one-server.md)**

### [Intermediate](intermediate/README.md)

- 9.13 [Private Networks](intermediate/13-private-networks.md)
- 9.14 [Storage That Feeds a GPU](intermediate/14-storage.md)
- 9.15 [Secrets and Keys](intermediate/15-secrets-and-keys.md)
- 9.16 [Queues, Events and Functions](intermediate/16-queues-and-functions.md)
- 9.17 [From Commit to Production](intermediate/17-from-commit-to-production.md)
- 9.18 **[Project 3: Private Batch Scoring](intermediate/18-project-batch-scoring.md)**
- 9.19 [Kubernetes Is a Loop](intermediate/19-kubernetes-is-a-loop.md)
- 9.20 [Scheduling and GPUs](intermediate/20-scheduling-and-gpus.md)
- 9.21 [Scaling Up and Down](intermediate/21-autoscaling.md)
- 9.22 [Batch Jobs and Training on a Cluster](intermediate/22-batch-and-training.md)
- 9.23 [Serving on Kubernetes](intermediate/23-serving-on-kubernetes.md)
- 9.24 [Storage and Secrets in Kubernetes](intermediate/24-storage-in-kubernetes.md)
- 9.25 [Seeing What Runs](intermediate/25-logs-metrics-traces.md)
- 9.26 [Find the Fault in a Cluster](intermediate/26-find-the-fault.md)
- 9.27 **[Project 4: Train and Serve on Kubernetes](intermediate/27-project-train-and-serve.md)**

### [Advanced](advanced/README.md)

- 9.28 [Reading a Cloud Bill](advanced/28-cloud-bills.md)
- 9.29 [Capacity and Promises](advanced/29-capacity-and-promises.md)
- 9.30 [Managed Training](advanced/30-managed-training.md)
- 9.31 [Managed Endpoints](advanced/31-managed-endpoints.md)
- 9.32 [Managed or Your Own, and Which Cloud?](advanced/32-choosing.md)
- 9.33 [AWS for ML, Start to Finish](advanced/33-aws-for-ml.md)
- 9.34 [Azure for ML, Start to Finish](advanced/34-azure-for-ml.md)
- 9.35 [Google Cloud for ML, Start to Finish](advanced/35-google-cloud-for-ml.md)
- 9.36 [Sharing a Cluster: Rights and Limits](advanced/36-sharing-a-cluster.md)
- 9.37 [Rules for Many Accounts](advanced/37-rules-for-many-accounts.md)
- 9.38 [Upgrading a Running Cluster](advanced/38-upgrading-a-cluster.md)
- 9.39 [Losing a Region](advanced/39-losing-a-region.md)
- 9.40 **[Final Project: One Model, Two Ways](advanced/40-final-project.md)**

Of lessons 9.33, 9.34 and 9.35, read the one for your cloud.
