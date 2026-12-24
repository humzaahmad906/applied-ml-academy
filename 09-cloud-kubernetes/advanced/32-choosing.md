# 9.32 Managed or Your Own, and Which Cloud?

Here is an example. A team of three has one model behind one web address. It runs on a Kubernetes cluster, because "that is how it is done". Each month looks like this, with example prices and an hour of work at \$80:

| | Cluster | Container service |
|---|---|---|
| Fee for the cluster | $0.10 \times 730 = 73$ | none |
| Two small machines, or two containers | $2 \times 0.10 \times 730 = 146$ | $2 \times 0.15 \times 730 = 219$ |
| Work: upgrades, alarms, add-ons | $8 \times 80 = 640$ | $1 \times 80 = 80$ |
| **Total** | **\$859** | **\$299** |

On the cloud bill alone, the two cost the same: \$219 each. The difference is in the row that no bill shows. The cluster is a fine answer to a question that this team does not have.

By the end you will be able to:

- place a workload on a ladder, from a function to a cluster, and say what each step up costs
- put people's time into the sum, and find the guess that flips the answer
- choose a cloud by data, skills and exit cost, not by a price list
- write a decision that names the fact that would change it

**You need:** [9.28](28-cloud-bills.md) for the sums, [9.29](29-capacity-and-promises.md) for the number of machines, [9.19](../intermediate/19-kubernetes-is-a-loop.md), [9.30](30-managed-training.md) and [9.31](31-managed-endpoints.md). **Time:** about 2 hours. There is no code in this lesson.

Names, fees and limits were read on the linked pages on 23 December 2026. All other prices, and all hours of work, are examples.

## 1. The ladder

Each step up gives you more control, and more to look after.

| Step | You bring | The cloud does | You still do | Climb when |
|---|---|---|---|---|
| **1. Function** | a piece of code | machines, scaling, restarts | the code, its limits on time and size | the work is too long, too big, or needs a GPU |
| **2. Container service** | an image | machines, scaling, web address, certificates | the image, its limits, the number of copies | you need model versions, special GPUs, or a split of traffic it cannot do |
| **3. Managed ML endpoint** | an image or a model | the same, plus versions, traffic split, a choice of GPU machines | instance type, scaling rule | many services must share machines, or you need a tool that only runs on Kubernetes |
| **4. Your own cluster** | everything above the control plane | the control plane, some node work | upgrades, add-ons, GPU drivers, rights, quotas between teams | |

(The **control plane** is the part of the cluster that decides what runs where, see lesson 9.19.)

Two things sit beside the ladder:

- **One plain machine** with a timer. For a job that runs once a night, this is often enough.
- **A hosted model.** You send text to somebody else's model and pay per token. Section 5 is about that.

**The rule: start on the lowest step that does the job, and climb only for a need that you can name.** "We may need it later" is not a need. "Two models must share one GPU, and this service gives each its own" is one.

Climbing later is cheaper than it looks, if you packed the model as an image that listens on a port ([9.8](../beginner/08-project-model-image.md)). Steps 2, 3 and 4 can all run it. What changes is the description around it.

## 2. What a cluster asks of you

The fee is the small part. On AWS a cluster costs [\$0.10 per hour](https://aws.amazon.com/eks/pricing/), so \$73 a month. Google Cloud [asks the same](https://cloud.google.com/kubernetes-engine/pricing), and gives a credit that covers one cluster of certain types. Azure has a [free tier](https://learn.microsoft.com/en-us/azure/aks/free-standard-pricing-tiers) for tests, without a promise about uptime.

The large part is time, and some of it has a date on it. Each Kubernetes version gets fixes for [about one year](https://kubernetes.io/releases/version-skew-policy/). AWS supports a version for [14 months](https://docs.aws.amazon.com/eks/latest/userguide/kubernetes-versions.html). After that, extended support costs \$0.60 per hour in place of \$0.10. Forget the upgrade, and the fee becomes $0.60 \times 730 = 438$ dollars a month, six times as much. After another 12 months the control plane is upgraded without you.

So a cluster means at least one upgrade a year, for the control plane, the machines and every add-on. Lesson [9.38](38-upgrading-a-cluster.md) shows what that work is. **If only one person on the team can repair it, you do not have a cluster. You have a dependency on that person.**

What you get for it is one way to run everything, machines that many teams share, and a large choice of tools. That is worth a lot to twelve teams and little to one.

## 3. Put the hours into the sum

Now one decision, worked in full.

A model needs 3 GPU instances, all day. A managed endpoint costs \$0.18 per hour and instance *more* than the same machine without the service. On an existing cluster you save that, but somebody spends 6 more hours a month on drivers, scaling and alarms. An hour costs \$80.

- **Managed costs more by** $0.18 \times 3 \times 730 = 394.20$ dollars a month.
- **Your own costs more by** $6 \times 80 = 480$ dollars a month.

Managed wins, by \$85.80. When does that flip? One instance adds $0.18 \times 730 = 131.40$ dollars:

$$
\frac{480}{131.40} = 3.65
$$

So managed wins up to 3 instances, and from 4 the sum flips.

### Do not trust the 3.65

It looks exact, and it rests on a guess: the 6 hours. Move the guess:

| Hours a month | Cost of the hours | Flips at |
|---|---|---|
| 4 | \$320 | 2.4 instances |
| 6 | \$480 | 3.7 |
| 6, and a new cluster for \$73 | \$553 | 4.2 |
| 10 | \$800 | 6.1 |

Between 4 and 10 hours, the answer for 3 to 6 instances changes completely. In that zone, the honest answer is "the money does not decide this". Choose by something else, such as who gets the call at night. The sum is clear only far away from the line: at 1 instance, managed. At 40 instances, your own.

To get the real number, write down the hours for two months.

### The move costs too

Say the service has grown to 10 instances. Your own would save $10 \times 131.40 - 480 = 834$ dollars a month. The move takes one person three weeks, 120 hours, so \$9,600.

$$
\frac{9600}{834} = 11.5 \text{ months}
$$

If you expect to replace this model within a year, do not move. Lesson 11.21 (What does one more customer cost?) and lesson 11.26 (Build or buy) go deeper into both.

### What the sum leaves out

Three things can decide alone:

- **A limit.** The service cannot do it: a timeout, a request size, a GPU type, a region. Check these first.
- **A rule.** The data may not leave a country, or a customer demands a certain setup.
- **The night.** Whose phone rings? With three people, each is on call every third week.

## 4. The same idea, three names

| Step | AWS | Azure | Google Cloud |
|---|---|---|---|
| Function | Lambda | Azure Functions | Cloud Run functions |
| Container service | Amazon ECS on Fargate, short way: Express Mode | Azure Container Apps | Cloud Run |
| Managed ML endpoint | SageMaker AI endpoint | Azure Machine Learning online endpoint | Agent Platform Endpoints |
| Cluster | Amazon EKS | AKS | GKE |
| Hosted models | Amazon Bedrock | Microsoft Foundry | Agent Platform |

### Where they truly differ

The second row looks like three names for one thing. It is not, and for a model the difference is large.

**A GPU.** [Cloud Run](https://docs.cloud.google.com/run/docs/configuring/services/gpu) can attach one to a container, and so can [Azure Container Apps](https://learn.microsoft.com/en-us/azure/container-apps/gpu-serverless-overview). On AWS, the `gpu` setting is [not valid for Fargate](https://docs.aws.amazon.com/AmazonECS/latest/developerguide/fargate-tasks-services.html), so a GPU container needs machines underneath, or step 3.

**Zero.** Cloud Run and Container Apps can go down to no copies at all. AWS Express Mode [starts with a minimum of one task](https://docs.aws.amazon.com/AmazonECS/latest/developerguide/express-service-work.html) and sets up a load balancer, which bills by the hour, busy or not. Several services can share it.

**The way out.** Container Apps runs on Kubernetes but [does not let you reach its API](https://learn.microsoft.com/en-us/azure/container-apps/compare-options). If a tool needs that API, you have reached the end of this step.

So "container service" is not yet a decision. Name the product, and check these three points.

## 5. Your model, or a hosted one?

For language models there is one more road: you call a model that somebody else runs. No machine, no image, no scaling. Whether a hosted model is good enough is a question for a test ([7.5](../../07-llm-applications/beginner/05-build-the-test-first.md)). Here we look at what running it means.

**Money.** The break-even from lesson 9.28 applies. With example prices of \$1.50 per hour for a GPU machine and \$0.002 per request, it is $1.50 \times 730 / 0.002 = 547{,}500$ requests a month, about 0.21 per second. But the machine also needs a spare copy, room for the peak, and the hours from section 3. Lesson [7.18](../../07-llm-applications/intermediate/18-serving-and-cost.md) does the sum with tokens.

**Time.** This is the part that people miss. A hosted model is switched off one day, and the date is not yours:

- Microsoft promises a finished model for [at least 6 or 12 months](https://learn.microsoft.com/en-us/azure/foundry/openai/concepts/model-retirements), depending on the family, and tells you at least 60 days before it goes.
- Amazon Bedrock gives most new models [a notice of 6 months, and some 45 days](https://docs.aws.amazon.com/bedrock/latest/userguide/model-lifecycle.html). After the last day, requests fail.

So a hosted model comes with a job that returns about once a year: test the next model, repair the prompts, change over. Without a frozen test set, that is a project with a deadline set by somebody else. Weights that you host yourself do not expire.

**Data.** Read where the request is processed. Some ways of running may send your text to another region.

Start with a hosted model for most language tasks. Move to your own when a sum, a rule or a test says so.

## 6. Which cloud?

If your company already uses one, use that one. The accounts, the rights, the network and the people are there.

If you really can choose, ask in this order.

**1. Where is the data?** Suppose a GPU costs \$1 per hour less in another cloud, and you train 200 hours a month. That saves \$200. Each month the training reads 5 TB of new data, which must leave its cloud at an example price of \$0.09 per GB:

$$
5000 \times 0.09 = 450 \text{ dollars}
$$

The cheaper GPU costs you \$250 more. It pays only below $200 / 0.09 = 2{,}222$ GB a month. This is called **data gravity**: the work moves to the data, because the data is heavy. With only a few GB of training text, there is no gravity, and the cheap GPU wins.

**2. What can the team do?** Three people who know Azure will be slower on AWS for months. Put that into the comparison.

**3. Can you get it?** A price for a GPU that you cannot rent in your region is not a price ([9.9](../beginner/09-renting-machines.md)). Ask for the quota before you decide.

**4. Then the price,** for your design, line by line, as in the lab of 9.28. If two totals differ by 10%, your guesses about traffic are larger than the difference.

### What leaving costs

People fear the bill for moving the data out. Work out an example: 50 TB at \$0.09 per GB is \$4,500. AWS even [waives this charge](https://aws.amazon.com/blogs/aws/free-data-transfer-out-to-internet-when-moving-out-of-aws/) for customers who leave, if they ask first.

Now the other part. Two people need four weeks to rewrite what is special to the old cloud: $2 \times 4 \times 40 \times 80 = 25{,}600$ dollars. **The lock is not the data. It is the work.** So look at what you would have to write again:

| Moves easily | Must be written again |
|---|---|
| the container image | roles, policies and trust |
| the model file and its test set | networks and private endpoints |
| tables in open formats such as Parquet | pipelines in the cloud's own format |
| code that reads files through one small function | code that calls the cloud's library everywhere |
| Kubernetes objects, mostly | infrastructure code: same language, other resources ([9.11](../beginner/11-infrastructure-as-code.md)) |

The cheap insurance is the left column. Keep data in open formats, serve the model from a plain image, and put calls to the cloud in one place. The expensive insurance is to build everything for two clouds from the start. Then you pay for the exit every month, whether you leave or not. Do it when a rule or a customer demands it.

## 7. Three cases

Try each one yourself before you read the decision. Prices are examples.

### Case 1. The nightly list

*Every night a job scores 200,000 customers in 20 minutes. It runs on one machine with a timer, at \$0.10 per hour, day and night. It has worked for a year. A colleague wants to move it to a managed batch service.*

The machine costs \$73 a month. As a job that pays only while it runs, with 30 minutes a night, it would be $0.5 \times 30 \times 0.10 = 1.50$ dollars. That saves \$71.50 a month, or 98%.

The move takes three days, 24 hours, so \$1,920. It pays back after $1920 / 71.50 = 27$ months.

**Decision: stay where you are.** But take the cheap half of the idea. Let a schedule start the machine before the job, and let the job stop it at the end. That is 2 hours of work, \$160, and gets nearly the same saving. It pays back in a little over 2 months. And check that somebody gets a mail when the job *fails*.

**What would change it:** the job no longer fits into the night or on one machine, or a second and third job arrive. Then the three days are shared.

### Case 2. The quiet API

*A small model on a CPU answers 300 requests a day, 2 seconds each. It has an endpoint that is always on, at \$0.15 per hour.*

Always on: $0.15 \times 730 = 109.50$ dollars a month. The real work is $300 \times 30 \times 2 = 18{,}000$ seconds, or 5 hours. The endpoint is idle more than 99% of the time.

**Decision: a container service that goes to zero and bills only during requests.** Five hours at the same price are \$0.75. Some of the first requests must wait for a start.

Be careful with the words "scales to zero". Cloud Run, for example, has [two ways to bill](https://docs.cloud.google.com/run/docs/configuring/billing-settings). In one, you pay only while a request is handled. In the other, you pay for as long as the copy lives, and it may stay for up to 15 minutes after the last request. GPUs need the second way.

Now spread 300 requests evenly over a day: one every $1440 / 300 = 4.8$ minutes. If the copy stays 15 minutes, it **never** goes to zero, and you pay for the whole month. If all requests come within 10 office hours, it lives about 10.25 hours a day, or $10.25 / 24 = 43\%$ of the time. **Zero helps when the gaps are longer than the waiting time, not when the traffic is small.**

**What would change it:** a user who cannot wait for the first start. Measure that start with your image. Then one copy that is always on may be worth its price.

### Case 3. Twelve teams and one kind of GPU

*Twelve teams each hold 4 GPUs, at \$2 per hour. Each GPU is busy 30% of the time. Teams still complain that they have too few.*

They hold 48 GPUs and use $48 \times 0.30 = 14.4$ on average. The peaks of the teams do not all fall together. Suppose the usage history shows that a shared pool of 24, with a queue and fair shares ([9.22](../intermediate/22-batch-and-training.md)), covers nearly all hours. That saves $24 \times 2 \times 730 = 35{,}040$ dollars a month. Two people to run the platform cost $2 \times 160 \times 80 = 25{,}600$.

**Decision: a shared cluster.** It saves \$9,440 a month, and one team can now use 10 GPUs on a quiet day. The money comes from *sharing*, not from Kubernetes.

**What would change it:** size. With 2 GPUs for each team, the same reasoning saves 12 GPUs, or \$17,520, and the two people cost more than that. Also check the 24: if all teams train in the same week before a release, the peaks do fall together, and the saving shrinks.

## 8. Write it down

A decision without its reasons is argued again every six months. Half a page is enough:

```
Decision:      what we do, in one sentence
Because:       the one or two facts that decided it
We looked at:  the other options, and why not
Costs:         per month, with hours of work, and the date of the prices
Change if:     a fact somebody can observe, with a number
Look again:    a date
```

The fifth line matters most. "If our needs change" is useless. "If we run more than 6 instances for two months in a row" can be measured. Lesson 11.25 (Choosing problems and recording decisions) builds on this.

### Exercise with your own system

Take one thing that you run today, or case 2 if you have none. Give it an hour, on paper. It costs nothing.

1. Fill in the form for the step where it stands *now*, as if you were choosing it today.
2. Write the sum per month for the step below and the step above. Include hours.
3. Find the guess that flips the answer, as in section 3. Halve it and double it.
4. Give the page to a colleague with the last two lines covered, and ask what would change *their* mind.

How to read it: if halving and doubling never flip the answer, you are done. If they do, go and measure that one number, and nothing else. If your colleague names a fact you did not think of, that was the reason to write it down.

## 9. Names on 23 December 2026

Old names stay in blog posts and code for years. This is the course's one list of them.

| You read | Today | Note |
|---|---|---|
| Amazon SageMaker | **Amazon SageMaker AI** | [Renamed on 3 December 2024](https://docs.aws.amazon.com/sagemaker/latest/dg/whatis.html). "Amazon SageMaker" is now a wider platform for data. Commands still say `sagemaker` |
| Bedrock Agents | **Bedrock Agents Classic** | [Closed to new customers](https://aws.amazon.com/about-aws/whats-new/2026/06/aws-service-availability/) since 30 July 2026 |
| SageMaker Model Monitor, Clarify, Debugger, Ground Truth | the same | closed to new customers, same page and date |
| AWS App Runner | the same | [closed to new customers](https://docs.aws.amazon.com/apprunner/latest/dg/apprunner-availability-change.html). AWS points to ECS Express Mode |
| Azure AI Studio, Azure AI Foundry | **Microsoft Foundry** | [table of old and new](https://learn.microsoft.com/en-us/azure/foundry/what-is-foundry) |
| Azure Machine Learning | the same | but its prompt flow [ends on 20 April 2027](https://learn.microsoft.com/en-us/azure/machine-learning/overview-what-is-azure-machine-learning) |
| Azure Functions, Linux Consumption plan | **Flex Consumption plan** | the old plan [ends on 30 September 2028](https://learn.microsoft.com/en-us/azure/azure-functions/consumption-plan) |
| Vertex AI | **Agent Platform**, in full Gemini Enterprise Agent Platform | [renamed on 22 April 2026](https://docs.cloud.google.com/gemini-enterprise-agent-platform/release-notes) |
| Vertex AI Serverless Training | **Agent Platform Serverless Training** | same page |
| Vertex AI Prediction | **Agent Platform Inference** | same page. Endpoints are Agent Platform Endpoints |

"Closed to new customers" has two meanings for you. If you already use the service, it goes on working. If you do not, every tutorial that builds on it is out of date. So check this *before* you choose: search for the service's name together with "availability change".

## 10. Where it breaks

**The decision is made by a CV.** People like to learn Kubernetes. That is a good reason for a course and a bad one for a payment service.

**Two half-steps.** A cluster *and* managed endpoints *and* functions, one of each, because every project chose alone. Now there are three things to keep alive. What the team already runs is an argument, too.

**Nobody goes down again.** Teams climb the ladder and never step back. The date on the form is there for this.

## Exercises

**1. By hand.** Managed costs \$0.25 per hour and instance more. Your own takes 10 hours a month at \$80. Where does it flip? (Answer: one instance adds $0.25 \times 730 = 182.50$ dollars. $800 / 182.50 = 4.4$, so from 5 instances.)

**2. The move.** You run 8 such instances. The move takes 160 hours. When has it paid back? (Answer: it saves $8 \times 182.50 - 800 = 660$ dollars a month and costs \$12,800, so after 19.4 months.)

**3. Zero.** A GPU container is billed while it lives and stays 15 minutes after the last request. Requests come in 4 short bursts a day, hours apart. Each burst takes 5 minutes. What share of the day do you pay for? (Answer: $4 \times (5 + 15) = 80$ minutes of 1,440, about 5.6%.)

**4. Gravity.** Another cloud is \$3 per hour cheaper for your GPU machine, and you use it 300 hours a month. Moving data out costs \$0.09 per GB. How much new data may you move each month? (Answer: $900 / 0.09 = 10{,}000$ GB. If the data stays there and is moved once, compare that one bill with the saving of all months.)

## Check yourself

<details>
<summary>Why is "scales to zero" not enough to know?</summary>

You must also know how the service bills, how long a copy stays after the last request, and how long the first user waits.
</details>

<details>
<summary>A hosted model works well. What must you plan for from the first day?</summary>

Its end. Keep a frozen test set, so that you can judge the next model in days when the notice comes.
</details>

## Summary

- Start on the lowest step that does the job. Climb for a need that you can name.
- The hours of people belong in the sum. In our example they decided it, and they were also the weakest guess.
- Near the line, money does not decide. Far away from it, it does.
- Choose the cloud where the data and the skills are. Keep the exit cheap with images, open formats and one place for cloud calls.
- Write down the fact that would change the decision, with a number and a date.

**Next: [9.33 AWS for ML, Start to Finish](33-aws-for-ml.md).** One small system on one cloud. Read only the lesson for the cloud you use: AWS, [Azure](34-azure-for-ml.md) or [Google Cloud](35-google-cloud-for-ml.md). Then go on to lesson [9.36](36-sharing-a-cluster.md).

## Further reading

- Microsoft, [Comparing Container Apps with other Azure container options](https://learn.microsoft.com/en-us/azure/container-apps/compare-options). A vendor's own ladder, clearly written.
- AWS, [Model lifecycle in Bedrock](https://docs.aws.amazon.com/bedrock/latest/userguide/model-lifecycle.html). What happens to a hosted model at the end.
