<p align="center">
  <img width="100%" src="../images/banner.svg" alt="Cloud and Kubernetes cover">
</p>

<h1 align="center">9. Cloud and Kubernetes: Advanced</h1>

<p align="center">Decide, price, protect: bills, capacity, choices, rules, upgrades and a lost region.</p>

<p align="center">
  <a href="#lessons">Lessons</a> · <a href="#check">Check yourself</a> · <a href="../README.md">The whole course</a> · <a href="../../README.md">All courses</a>
</p>

| | |
| --- | --- |
| Start here | [9.28 Reading a Cloud Bill](28-cloud-bills.md) |
| Size | 13 lessons, 1 of them a project. You read 11: of 9.33, 9.34 and 9.35 only the one for your cloud. About 28 hours for the lessons (more on Azure, where that lesson takes about a day) and 3 to 4 days for the project |
| Before you start | The [Intermediate](../intermediate/README.md) level, or a job in which you run services on a cluster |
| Tools used | Python, kind, kubectl, Terraform, and the managed services of AWS, Azure or Google Cloud |
| Money | Free on your own computer, also the final project. Seven labs can use an account, and each has [a way without one](#cost) |
| Install | [Set up once](../README.md#setup) |
| After this | Course [10, MLOps](../../10-mlops/README.md), and course [11, System Design to Principal](../../11-system-design/README.md) |

## Who this is for

You run services on Kubernetes and in a cloud, or you finished Intermediate. Now people ask you how much is enough, what it costs, who may do what, and whether you should run it yourself at all.

**Start here if you can** update a service without losing a request, find out why a pod does not start, build a small system with roles and a private network, and move a change to production through a pipeline.

You do not have to read all lessons in a row. 9.28 and 9.29 belong together, and so do 9.30 to 9.32 with the lesson for your cloud, and 9.36 to 9.38. The final project needs 9.28, 9.29, 9.36, 9.38 and 9.39.

<a id="lessons"></a>
## Lessons

- 9.28 [Reading a Cloud Bill](28-cloud-bills.md)
- 9.29 [Capacity and Promises](29-capacity-and-promises.md)
- 9.30 [Managed Training](30-managed-training.md)
- 9.31 [Managed Endpoints](31-managed-endpoints.md)
- 9.32 [Managed or Your Own, and Which Cloud?](32-choosing.md)
- 9.33 [AWS for ML, Start to Finish](33-aws-for-ml.md)
- 9.34 [Azure for ML, Start to Finish](34-azure-for-ml.md)
- 9.35 [Google Cloud for ML, Start to Finish](35-google-cloud-for-ml.md)
- 9.36 [Sharing a Cluster: Rights and Limits](36-sharing-a-cluster.md)
- 9.37 [Rules for Many Accounts](37-rules-for-many-accounts.md)
- 9.38 [Upgrading a Running Cluster](38-upgrading-a-cluster.md)
- 9.39 [Losing a Region](39-losing-a-region.md)
- 9.40 **[Final Project: One Model, Two Ways](40-final-project.md)**

**Read one of the three clouds.** 9.33, 9.34 and 9.35 build the same system, each on its own cloud. After yours, go on to 9.36.

<a id="cost"></a>
### What can cost money

All other lessons of this level are free. The prices were read on 23 December 2026.

| Lesson | If you forget the lab for 30 days | Without an account |
| --- | --- | --- |
| [9.28 Cloud Bills](28-cloud-bills.md), optional part | \$0.01 for each look at your own bill | parts 1 and 2, with public price lists |
| [9.30 Managed Training](30-managed-training.md) | about \$0.10 for each GB of image. The lab itself costs at most \$0.18 | part 1, on your computer |
| [9.31 Managed Endpoints](31-managed-endpoints.md) | **about \$127**, for two machines and a registry on Azure | `python code/endpoint_lab.py` |
| [9.33 AWS](33-aws-for-ml.md) | about \$0.20 | "Rehearse for free" |
| [9.34 Azure](34-azure-for-ml.md) | about \$15. A free trial account will not finish this lab | "At home first" |
| [9.35 Google Cloud](35-google-cloud-for-ml.md) | cents | "Rehearse for free" |
| [9.40 Final Project](40-final-project.md) | about \$115 on Google Cloud | the free path, on your computer |

<a id="example"></a>
## The running example in one page

One small model goes through the whole course. It takes 30 numbers from a scan and gives a probability. In a cluster the service is called `shop`.

| Fact | Value | Where it comes from |
| --- | --- | --- |
| Way in | `/live`, `/ready`, `/predict` with `{"rows": [[30 numbers]]}` | [9.7](../beginner/07-running-a-service.md) |
| Work for one request | 50 ms of one core, an example that we set with `WORK_MS` | [9.27](../intermediate/27-project-train-and-serve.md) |
| One pod asks for | 0.5 core | [9.27](../intermediate/27-project-train-and-serve.md) |
| Target of the autoscaler | 60% of that | [9.21](../intermediate/21-autoscaling.md) |
| Image | named by digest, the same in test and production | [9.17](../intermediate/17-from-commit-to-production.md) |
| Data and rights | bucket `ml-data`, read by the role `ml-reader` | [9.10](../beginner/10-identity.md) |

**Words we use without explaining them again**

| Word | Meaning | Lesson |
| --- | --- | --- |
| zone, region | buildings that fail one by one, and a group of them in one part of the world | [9.9](../beginner/09-renting-machines.md) |
| private endpoint, NAT gateway | two ways out of a private network, with very different bills | [9.13](../intermediate/13-private-networks.md) |
| request (of a pod) | what the scheduler keeps free for it, used or not | [9.20](../intermediate/20-scheduling-and-gpus.md) |
| error budget | the failures that your promise allows | [9.25](../intermediate/25-logs-metrics-traces.md) |
| disruption budget | how many pods may be away for planned work | [9.23](../intermediate/23-serving-on-kubernetes.md) |
| drift | the cloud no longer looks like the code | [9.11](../beginner/11-infrastructure-as-code.md) |

<a id="check"></a>
## Check yourself before you start

<details>
<summary>1. You delete one of four pods by hand. Who starts a new one, and who chooses its node?</summary>

The ReplicaSet controller creates the pod object, the scheduler chooses the node, and the kubelet of that node starts the container. Gap: lesson [9.19](../intermediate/19-kubernetes-is-a-loop.md).
</details>

<details>
<summary>2. Six GPUs are free in the cluster, and a pod that asks for four stays Pending. How can that be?</summary>

No single node has four free, or a rule or another request keeps the pod away. Gap: lesson [9.20](../intermediate/20-scheduling-and-gpus.md).
</details>

<details>
<summary>3. 4 pods are at 90% of what they asked for, and the target is 60%. How many pods does the autoscaler want?</summary>

$\lceil 4 \times 90 / 60 \rceil = 6$. Gap: lesson [9.21](../intermediate/21-autoscaling.md).
</details>

<details>
<summary>4. An update loses a few requests each time, although every pod is healthy. What is missing?</summary>

The old pod closes before the routers know. It must fail its readiness check, go on serving for some seconds, and only then stop. Gap: lessons [9.7](../beginner/07-running-a-service.md) and [9.23](../intermediate/23-serving-on-kubernetes.md).
</details>

<details>
<summary>5. A Service has no ready addresses. Name three different causes.</summary>

The pods are not ready, the selector fits no label, or there are no pods at all, for example because of a quota. Gap: lesson [9.26](../intermediate/26-find-the-fault.md).
</details>

<details>
<summary>6. Your promise is 99.9%. In the last hour 2% of the requests failed. How fast is the budget burning?</summary>

20 times as fast as it may, because $2\% / 0.1\% = 20$. Gap: lesson [9.25](../intermediate/25-logs-metrics-traces.md).
</details>

<details>
<summary>7. A job in a private subnet gets silence, not an error, when it reads a bucket. Permission or network?</summary>

The network. A missing permission gives a clear refusal. Gap: lesson [9.13](../intermediate/13-private-networks.md).
</details>

<details>
<summary>8. A queue delivers the same message twice. Why is that normal, and what must the worker do?</summary>

The queue cannot know whether a silent worker finished. So the worker writes its result under a fixed name or key, and the second write changes nothing. Gap: lesson [9.16](../intermediate/16-queues-and-functions.md).
</details>

<details>
<summary>9. Two merged changes overtake each other in the pipeline, and production runs the older one. What prevents it?</summary>

One lane for each environment, or a check that refuses a version older than the live one. Gap: lesson [9.17](../intermediate/17-from-commit-to-production.md).
</details>

<details>
<summary>10. How does a CI job get rights in a cloud without a stored key?</summary>

It shows a signed token that says which repository, branch or environment it is, and gets a role for a short time. The role must name them exactly. Gap: lesson [9.15](../intermediate/15-secrets-and-keys.md).
</details>

If you miss one or two, do the lessons that are named and come back. If you miss five or more, start with [Intermediate](../intermediate/README.md).

## What you can do at the end

- take a bill apart, and name the line that is worth a week of work
- say how much you need next year, what stops you first, and on which day you must order
- use the error budget to decide between new features and repairs
- choose between a managed service and your own cluster, with people's time in the sum
- build one complete system on your cloud
- give several teams one cluster, and test that each stays inside its borders
- bring in a rule for a whole company without stopping everybody
- upgrade a cluster while people use it, and plan for the loss of a region

The final project asks for most of this at once. You get the request and the bars, not the steps.

## What this level does not make you

- **Senior by itself.** Of the 67 senior adverts that we read on 24 December 2026, 54 gave a number of years, and the middle value was 5. For staff roles and higher it was 7, from 41 adverts. These lessons give you the decisions to practise. The years give you the judgement.
- **Somebody who has run a large cluster.** Our clusters live on a laptop. The sums stay true with a thousand nodes, and new problems appear that no laptop shows.
- **Certified.** Many topics of the exams for cloud and Kubernetes are here. We did not write the course for an exam.
- **A leader of people.** Standards and agreement between teams are the subject of course [11](../../11-system-design/README.md), above all lesson [11.31](../../11-system-design/advanced/31-influence.md).
