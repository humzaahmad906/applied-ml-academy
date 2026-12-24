# 9.31 Managed Endpoints

A doctor's office uses your model about ten times a day. You put it on a managed endpoint, the way the first tutorial shows. Each answer takes 0.12 seconds. So the model works for 1.2 seconds a day, and the bill counts 24 hours.

An **endpoint** is an address on the network that answers requests with a model. "Managed" means that the cloud runs the machines behind it: it starts them, checks them and replaces broken ones. Three other shapes are far cheaper for ten requests a day, but each makes somebody wait.

By the end you will be able to:

- choose between four shapes of endpoint from the traffic and the time a user can wait
- compute the number of machines, the quota and the idle cost by hand
- move 10% of the requests to a new model and back again
- say which limits of time and size will refuse your request
- delete an endpoint so that nothing is left on the bill

**You need:** [9.7](../beginner/07-running-a-service.md) for the shared model service, [9.10](../beginner/10-identity.md) for roles, and [9.21](../intermediate/21-autoscaling.md) for cold starts. **Time:** about 3 hours with the lab.

Cloud facts and prices were read on 23 December 2026. The lab is complete for Azure.

## 1. Four shapes

| Shape | What happens to a request | What you pay while nobody asks |
|---|---|---|
| **Online** (also "real-time") | a machine is waiting and answers at once | every hour of every machine |
| **Serverless** | the cloud finds or starts a container for it | nothing |
| **Asynchronous** | it goes into a queue, the answer lands in a bucket | nothing, if you allow zero machines |
| **Batch** | many are collected in a file and scored in one job | nothing |

With the first two, the caller waits on the connection. With the other two, the answer comes later.

Two questions decide most cases:

1. **Is somebody waiting on the connection?** If not, take batch or asynchronous.
2. **If yes, can that person sometimes wait for a cold start?** A **cold start** is the time to start a container and load the model. If they can, and traffic is small, take serverless. If not, online.

## 2. The cost of ten requests

We use one set of example values in the whole section. A request takes 0.12 s. A machine handles 4 requests at once and costs \$0.115 per hour. Serverless with 2 GB costs \$0.00004 per second. Both are [SageMaker AI prices](https://aws.amazon.com/sagemaker/ai/pricing/) in Virginia, the first for `ml.m5.large`. Starting a machine takes 300 s, and an idle machine stays on for another 600 s. The two times are assumptions.

**Online.** $24 \times 0.115 = 2.76$ dollars a day, or \$0.276 per request.

**Serverless.** $10 \times 0.12 \times 0.00004 = 0.000048$ dollars a day.

**Asynchronous.** The ten requests come far apart, so each one starts the machine again. One request keeps it on for $300 + 0.12 + 600 = 900.12$ s. Ten of them take 9,001.2 s, about 2.5 hours, and cost \$0.29.

**Batch.** One job at night: 300 s to start, then three rounds of 4 requests, 0.36 s. That is 300.36 s, or \$0.0096.

The queue "scales to zero", and still costs thirty times more than batch. **Rare requests that come one by one pay for the start and the idle time each time.**

### When does the machine win?

Serverless costs $0.12 \times 0.00004 = 0.0000048$ dollars per request. The machine costs \$2.76 a day. They are equal at

$$
\frac{2.76}{0.0000048} = 575{,}000 \text{ requests a day}
$$

That is 6.7 requests per second, day and night. One machine can do $4 / 0.12 = 33$ per second. So the machine becomes cheaper when it is busy for more than about 20% of the time. Lesson [9.28](28-cloud-bills.md) explains this kind of sum.

## 3. How many machines?

Now the opposite case: 50 requests per second, 0.12 s each. Lesson 9.7 gave the rule: the number of requests in work at the same time is the rate times the duration.

$$
50 \times 0.12 = 6 \text{ at once}
$$

A machine can take 4 at once. But a machine that is always full has a queue as soon as two requests come together. So we plan for 60% of the slots: $4 \times 0.6 = 2.4$. Then

$$
\frac{6}{2.4} = 2.5 \quad\Rightarrow\quad 3 \text{ machines}
$$

If one breaks, the other two still have 8 slots for 6 requests. Azure also [recommends at least three](https://learn.microsoft.com/en-us/azure/machine-learning/concept-endpoints-online) for high availability.

### The quota is larger than the plan

A **quota** is the largest number of cores that your account may use. On Azure, replacing machines during an update needs extra room. So for most machine sizes it asks for [20% more cores](https://learn.microsoft.com/en-us/azure/machine-learning/how-to-manage-quotas) than you deploy:

$$
\lceil 1.2 \times \text{machines} \rceil \times \text{cores per machine}
$$

For 10 machines with 4 cores that is $12 \times 4 = 48$ cores, not 40. You do not pay for the extra 8 unless they are used, but without them the deployment is refused. One machine with 2 cores needs $\lceil 1.2 \rceil \times 2 = 4$ cores, twice its size.

## 4. Endpoint and deployment are two things

![One endpoint sends 90 percent to blue and 10 percent to green](../images/endpoint-and-deployments.svg)

The **endpoint** is the front: a fixed address, a login and a rule for splitting the requests. The **deployment** is the back: a model, an image, and a number of machines.

So you can change the model without telling your users. The address stays. Behind it, you add a second deployment and move the traffic. The old one is often called **blue** and the new one **green**.

The split works by weight. With `blue=90 green=10`, each request is sent to green with a chance of 10%. It is a coin toss per *request*, not per *user*. The same person can get blue now and green a second later. On Azure, the header `azureml-model-deployment` skips the split and names the deployment.

Because it is chance, 10% is not exact. Of 200 requests, you expect $200 \times 0.1 = 20$ for green. The usual spread (the standard deviation) is

$$
\sqrt{200 \times 0.1 \times 0.9} = 4.24
$$

Two spreads to each side cover about 95% of cases: from 12 to 28. So 14 is no reason to look for an error, and zero is.

This lesson only shows the switch. *When* to turn it, and when to turn it back, is the subject of 10.21 (Shadow: run it, do not use it) and 10.22 (A canary with a stop rule).

### Many small models behind one address

Now 200 clinics each get their own model, and each asks 10 times a day. One endpoint per clinic costs $200 \times 2.76 = 552$ dollars a day. All together send 2,000 requests a day, 240 seconds of work. One machine could do it.

The simple way is to load all 200 models at the start. At an example size of 500 MB each, they need 100 GB of memory. Our machine has 8, of which we use 6 for models. So 12 fit.

The repair is a cache. The request names its model. If the model is in memory, the answer comes at once. If not, the machine loads it from storage and throws out one that was not used for some time. Say a load takes 4 seconds. Two kinds of traffic:

- **All clinics ask equally, in random order.** The chance that the model is in memory is $12 / 200 = 6\%$. Of 100 requests, 94 wait for a load. Three machines with 12 different models each raise this to 18%, but only if each request goes to the machine that holds its model. SageMaker AI [does that](https://docs.aws.amazon.com/sagemaker/latest/dg/multi-model-endpoints.html).
- **Ten clinics send 90% of the requests.** Their models mostly stay in memory, so most answers are quick. It is less than 90 of 100, because a rare model sometimes pushes out a busy one.

So before you share, count how many *different* models are asked for within an hour, not how many you have.

The clouds offer this in different forms:

| Form | How it shares | Fits |
|---|---|---|
| [Multi-model endpoint](https://docs.aws.amazon.com/sagemaker/latest/dg/multi-model-endpoints.html) (SageMaker AI) | one container, models loaded on demand from a bucket | many models of one framework, similar in size |
| [Inference components](https://docs.aws.amazon.com/sagemaker/latest/dg/realtime-endpoints-deploy-models.html) (SageMaker AI) | each model gets a fixed part of the CPU, memory or GPU | a few models, always loaded |
| [Shared resource pool](https://docs.cloud.google.com/gemini-enterprise-agent-platform/machine-learning/predictions/model-co-hosting) (Google Cloud) | several deployed models on the same machines | TensorFlow, and PyTorch as a preview, in Google's ready-made containers only |
| [A folder of models](https://learn.microsoft.com/en-us/azure/machine-learning/concept-online-deployment-model-specification) in one deployment (Azure) | your own code picks the file | few models, or a cache that you write yourself |

On a multi-model endpoint, the call names the file, and a new model needs only an upload:

```bash
aws sagemaker-runtime invoke-endpoint --endpoint-name clinics \
  --target-model clinic-017.tar.gz --body fileb://row.json --content-type application/json out.json
```

You pay with separation. The models compete for the same memory and processor, so one busy clinic slows the others, and one crash hits all. The caller must also not be able to choose another clinic's file: let your own service set the name after the login. Give a model its own endpoint if it is busy all day, has a strict time limit, or must be kept apart by contract.

## 5. Login, time and size

### Who may call?

Azure offers [three ways](https://learn.microsoft.com/en-us/azure/machine-learning/how-to-authenticate-online-endpoint):

- a **key**: a long password that never expires by itself
- a **token** of the service, which expires
- a token of your **cloud identity**, which expires and is tied to a role

Take the third. A key that leaks works until somebody notices. Lesson 9.10 has the reasons.

### Three limits that refuse a request

**Time.** Every service cuts the connection after a maximum. Azure managed online endpoints start with [5 seconds and allow up to 180](https://learn.microsoft.com/en-us/azure/machine-learning/reference-yaml-deployment-managed-online). A model that needs 6 seconds works on your laptop and fails here until you change the setting.

**Size.** A scanned document of 30 MB does not fit into a real-time request to SageMaker AI, where the limit is 25 MB. Send the address of the file in a bucket instead.

**Requests at once.** On Azure, `max_concurrent_requests_per_instance` is **1** unless you set it. The service answers with status 429 ("too many requests") when more than [twice that number per machine](https://learn.microsoft.com/en-us/azure/machine-learning/how-to-troubleshoot-online-endpoints) are open at once. With one machine and the default, the third request at the same moment may be refused, although the CPU has nothing to do. Find out how many your container can really handle (lesson 9.7), and write that.

## 6. Four shapes in code

[`code/endpoint_lab.py`](../code/endpoint_lab.py) plays one day of traffic through all four shapes. It uses only the standard library. The online shape keeps a list of times at which each slot becomes free:

```python
def online(arrivals, seconds, slots, instances, hourly):
    free = [0.0] * (slots * instances)
    answers = []
    for now in arrivals:
        end = max(now, heapq.heappop(free)) + seconds
        heapq.heappush(free, end)
        answers.append(end - now)
    return answers, instances * 24 * hourly
```

`heappop` returns the slot that is free first. If that time is in the past, the request starts now. If not, it waits. The cost does not look at the requests at all.

The asynchronous shape uses the same slots, but the machine can be off. Then the old stretch goes on the bill, and all slots are free only after the start:

```python
    if started is None or now > last_end + cooldown:
        if started is not None:
            paid += last_end + cooldown - started
        started, free = now, [now + boot] * slots
```

Serverless gives each request its own container and uses a warm one again if it can.

There are three patterns of traffic:

- **rare**: about 10 requests a day, at random moments
- **steady**: 5 per second, all day
- **bursts**: 50 per second for one minute, four times a day

> Run it yourself: `python code/endpoint_lab.py`

The column "over limit" is the share of answers that took more than 5 seconds. A cheap shape with a high share there is of no use to a person who waits.

**In "rare"**, look at the median of serverless. If requests come further apart than the 300 s that a container stays warm, almost every one is a cold start. If 8 seconds are too long for your users, serverless does *not* solve the problem, and you pay for a machine or make the model start faster.

**In "steady"**, the queue never stays empty long enough to switch off. It costs about as much as online and gives nothing for it.

**In "bursts"**, look at online with one machine. We can check it by hand. In one minute 3,000 requests come, and the machine can answer 33.3 per second, so 2,000. The other 1,000 need 30 more seconds. The last user waits half a minute, on a machine that is idle for the rest of the day.

> Run it yourself: `python code/endpoint_lab.py --instances 3`

The waiting in "bursts" should disappear, but online costs three times more in *every* pattern. Then try `--cold 1` and `--cold 60`: the cold start decides about serverless.

The model is simple on purpose. Requests all take the same time, serverless has no upper limit of containers, and the asynchronous shape never adds a second machine. It bills serverless only for the answers. Use it to choose what to test.

### A shape and an idle cost for each pattern

| Traffic | First shape to try | Idle cost with our prices |
|---|---|---|
| Rare, a person waits | serverless | \$0, and a cold start for most requests |
| Rare, nobody waits | batch once a day | \$0, answers the next day |
| Steady, a person waits | online | \$2.76 per day and machine |
| Bursts, a person waits | serverless, or online with autoscaling on a schedule | \$0, or \$2.76 per day and machine that stays on |
| Bursts, nobody waits | asynchronous | \$0 after the queue is empty |

Our steady traffic lies just below the 6.7 per second from section 2. The prices are close, so avoid the cold starts.

## 7. The same idea, three names

| | Azure Machine Learning | SageMaker AI (AWS) | Agent Platform (Google Cloud, before: Vertex AI) |
|---|---|---|---|
| Online | managed online endpoint | real-time endpoint | endpoint for online inference |
| Serverless, own container | not in this service; [Container Apps](https://learn.microsoft.com/en-us/azure/container-apps/scale-app) can go to zero | serverless inference | not in this service; [Cloud Run](https://docs.cloud.google.com/run/docs/about-instance-autoscaling) can go to zero |
| Asynchronous | build it with a queue ([9.16](../intermediate/16-queues-and-functions.md)) | asynchronous inference | build it with a queue |
| Batch | batch endpoint | batch transform | batch inference |
| The back part | deployment | production variant | deployed model |
| Longest online request | 180 s | [60 s](https://docs.aws.amazon.com/sagemaker/latest/dg/deploy-model-options.html), 8 min when streaming | [60 s shared, 1 hour dedicated](https://docs.cloud.google.com/gemini-enterprise-agent-platform/machine-learning/predictions/choose-endpoint-type) |
| Largest online request | no size given; [5 MBPS](https://learn.microsoft.com/en-us/azure/machine-learning/how-to-manage-quotas) of traffic per endpoint | 25 MB | 1.5 MB shared, 10 MB dedicated |

On SageMaker AI, serverless takes 4 MB and 60 s, asynchronous 1 GB and one hour.

### Where they truly differ

**Zero machines for an online endpoint.** Azure managed online endpoints [cannot do it](https://learn.microsoft.com/en-us/azure/machine-learning/concept-endpoints). SageMaker AI can, but only if the model is placed as an [inference component](https://docs.aws.amazon.com/sagemaker/latest/dg/endpoint-auto-scaling-zero-instances.html). While there are zero machines, requests fail, and it takes minutes until one is back. Google Cloud has it as a [preview](https://docs.cloud.google.com/gemini-enterprise-agent-platform/machine-learning/predictions/autoscaling). A request that arrives at zero gets a 429 and is *dropped*. It only wakes the model. In both, the caller must try again. A queue does not lose the request.

**What the container must look like.** SageMaker AI wants [`/ping` and `/invocations` on port 8080](https://docs.aws.amazon.com/sagemaker/latest/dg/your-algorithms-inference-code.html). Google Cloud lets you choose the paths, but the body must be [`{"instances": [...]}`](https://docs.cloud.google.com/gemini-enterprise-agent-platform/machine-learning/predictions/custom-container-requirements). Azure lets you name the port and the paths, and does not look into the body. So our image from lesson 9.7 should run there without a change. The other two need a small adapter.

**What a deletion takes with it.** On Azure, deleting the endpoint deletes its deployments. Google Cloud refuses to delete an endpoint until every model is taken off. SageMaker AI deletes the machines, but leaves the configuration and the model entry.

## 8. Lab: 10% to green, and back

> **No cloud account?** `python code/endpoint_lab.py`, and again with `--instances 3`, shows waiting and cold starts without a cloud. Read the lab, and say after each step what a customer would notice. Nothing later needs this endpoint.

### What this can cost

| What | Price, East US | 3 hours | Forgotten for 30 days |
|---|---|---|---|
| Two `Standard_F2s_v2` machines | \$0.0846 per hour each | \$0.51 | \$121.82 |
| Container registry, Basic | \$0.1666 per day | about \$0.02 | \$5.00 |
| Image build, logs, storage | small amounts | cents | depends on the logs |

The prices come from the [Azure price list](https://prices.azure.com/api/retail/prices). **While idle, the two machines cost the same as under load.** A deployment that failed to start [can also be billed](https://learn.microsoft.com/en-us/azure/machine-learning/how-to-view-online-endpoints-costs).

**First the budget.** In the portal, open *Cost Management*, then *Budgets*, and [create one](https://learn.microsoft.com/en-us/azure/cost-management-billing/costs/tutorial-acm-create-budgets) of \$10 with an e-mail at 50%. It warns you, but stops nothing.

You need the Azure CLI with the `ml` extension, and the right to give roles (for example *Owner*). You also need 8 free cores for this machine size: $\lceil 1.2 \rceil \times 2 = 4$ for each deployment. Look in the studio of Azure Machine Learning under *Quota*.

### Part 1: two models, one image

Run everything from the folder `09-cloud-kubernetes`, in the environment from [Set up once](../README.md#setup).

```bash
SUFFIX=$RANDOM$RANDOM
GROUP=endpoint-lab  LOCATION=eastus  WORKSPACE=ws${SUFFIX}
REGISTRY=reglab${SUFFIX}  ENDPOINT=tumour-${SUFFIX}
SUBSCRIPTION=$(az account show --query id -o tsv)

mkdir -p lab25/v1/model lab25/v2/model
MODEL_PATH=lab25/v1/model/model.json MODEL_VERSION=v1 python code/model_service/model.py --epochs 200
MODEL_PATH=lab25/v2/model/model.json MODEL_VERSION=v2 python code/model_service/model.py --epochs 400

az group create --name $GROUP --location $LOCATION
az configure --defaults group=$GROUP workspace=$WORKSPACE
az acr create --name $REGISTRY --sku Basic --admin-enabled true
az acr build --registry $REGISTRY --image model-service:v1 code/model_service
az ml workspace create --name $WORKSPACE --location $LOCATION \
  --container-registry $(az acr show --name $REGISTRY --query id -o tsv)
```

`az acr build` builds in the cloud, so the image fits the machine there. On free credits these builds are [paused at the moment](https://learn.microsoft.com/en-us/azure/container-registry/container-registry-tasks-overview). Then build at home with `docker build --platform linux/amd64`, run `az acr login --name $REGISTRY`, and push. The workspace needs the admin account of the registry. Outside a lab, avoid such shared passwords (lesson [9.15](../intermediate/15-secrets-and-keys.md)).

Your account may create the endpoint, but not yet *ask* the model. Give it that role:

```bash
az role assignment create --role "AzureML Data Scientist" \
  --assignee $(az ad signed-in-user show --query id -o tsv) \
  --scope /subscriptions/${SUBSCRIPTION}/resourceGroups/${GROUP}/providers/Microsoft.MachineLearningServices/workspaces/${WORKSPACE}
```

### Part 2: the endpoint and blue

The function below writes one deployment file for each colour:

```bash
cat > lab25/endpoint.yml <<EOF
\$schema: https://azuremlschemas.azureedge.net/latest/managedOnlineEndpoint.schema.json
name: ${ENDPOINT}
auth_mode: aad_token
EOF

deployment() {   # colour, number of the model version
cat > lab25/$1.yml <<EOF
\$schema: https://azuremlschemas.azureedge.net/latest/managedOnlineDeployment.schema.json
name: $1
endpoint_name: ${ENDPOINT}
model: {name: tumour, version: $2, path: ./v$2/model}
environment_variables:
  MODEL_PATH: /var/azureml-app/azureml-models/tumour/$2/model/model.json
environment:
  image: ${REGISTRY}.azurecr.io/model-service:v1
  inference_config:
    liveness_route: {port: 8080, path: /live}
    readiness_route: {port: 8080, path: /ready}
    scoring_route: {port: 8080, path: /predict}
instance_type: Standard_F2s_v2
instance_count: 1
request_settings: {max_concurrent_requests_per_instance: 4, request_timeout_ms: 5000}
EOF
}
deployment blue 1
deployment green 2

az ml online-endpoint create --file lab25/endpoint.yml
az ml online-deployment create --file lab25/blue.yml --all-traffic
```

The model is not in the image: the service [mounts it as a folder](https://learn.microsoft.com/en-us/azure/machine-learning/how-to-deploy-custom-container), and `MODEL_PATH` points there. The two health paths are those of lesson 9.7. `aad_token` is the login by identity.

If the deployment fails, read what the container said:

```bash
az ml online-deployment get-logs --endpoint-name $ENDPOINT --name blue --lines 100
```

### Part 3: green, first without traffic

```bash
az ml online-deployment create --file lab25/green.yml
az ml online-endpoint show --name $ENDPOINT --query traffic

export ENDPOINT_URL=$(az ml online-endpoint show --name $ENDPOINT --query scoring_uri -o tsv)
export ENDPOINT_TOKEN=$(az ml online-endpoint get-credentials --name $ENDPOINT --query accessToken -o tsv)
```

> Run it yourself: `python code/endpoint_lab.py ask --requests 20 --deployment green --models lab25/v1/model/model.json lab25/v2/model/model.json`

All 20 answers should name `v2`, although green has 0% of the traffic. The script also computes each answer with the model file on your laptop. The number of different answers should be 0. If not, the endpoint serves another model than you think. Status 401 means that the token is missing or old. For 403, wait some minutes: a new role needs time.

### Part 4: the split, and back

```bash
az ml online-endpoint update --name $ENDPOINT --traffic "blue=90 green=10"
```

> Run it yourself: `python code/endpoint_lab.py ask --requests 200 --models lab25/v1/model/model.json lab25/v2/model/model.json`

Count the `v2` answers. Between 12 and 28 is what chance gives. A count outside happens about once in 20 runs, so repeat before you worry. With 0, look at the traffic rule.

This test **cannot** show whether v2 is better. It counts who answered, not who was right.

Now go back, and ask again. No answer should name `v2`:

```bash
az ml online-endpoint update --name $ENDPOINT --traffic "blue=100 green=0"
```

The way back is quick, because blue never stopped. That is the reason to pay for two deployments for a while. But green gets no requests now, and still costs \$0.0846 per hour.

### Delete everything

```bash
az ml online-endpoint delete --name $ENDPOINT --yes
az ml workspace delete --name $WORKSPACE --all-resources --permanently-delete --yes
az group delete --name $GROUP --yes
az configure --defaults group='' workspace=''
rm -rf lab25

# Must say false
az group exists --name $GROUP
# Must come back empty
az resource list --query "[?resourceGroup=='$GROUP'].name" -o tsv
```

`--permanently-delete` matters: otherwise the workspace is only hidden [for 14 days](https://learn.microsoft.com/en-us/azure/machine-learning/concept-soft-delete), and its name stays taken. `--all-resources` also deletes the storage, the key vault and the registry that belong to it. Look into *Cost Management* again the next day.

### The same in the other two

**SageMaker AI.** You create a model, then an endpoint configuration with two production variants, then the endpoint. The split uses [weights](https://docs.aws.amazon.com/sagemaker/latest/dg/model-ab-testing.html), not percentages: 9 and 1 is the same as 90 and 10.

```bash
aws sagemaker update-endpoint-weights-and-capacities --endpoint-name tumour \
  --desired-weights-and-capacities VariantName=blue,DesiredWeight=90 VariantName=green,DesiredWeight=10

aws sagemaker delete-endpoint --endpoint-name tumour
aws sagemaker delete-endpoint-config --endpoint-config-name tumour
aws sagemaker delete-model --model-name tumour-v1   # and v2
```

*The trap:* deleting only the configuration or the model does not stop the bill. The machines belong to the endpoint.

**Google Cloud.** You upload a model, create an endpoint and deploy the model to it. In the split, `0` means "the model that I am deploying now":

```bash
gcloud ai endpoints deploy-model <endpoint> --region=us-central1 --model=<model-v2> \
  --display-name=green --machine-type=n1-standard-2 --traffic-split=0=10,<blue-id>=90
gcloud ai endpoints update <endpoint> --region=us-central1 --traffic-split=<blue-id>=100

gcloud ai endpoints undeploy-model <endpoint> --region=us-central1 --deployed-model-id=<green-id>
gcloud ai endpoints delete <endpoint> --region=us-central1
```

*The trap:* the number in the split is the id of the *deployed* model, not of the model. And the endpoint can be deleted only [after every model is taken off](https://docs.cloud.google.com/gemini-enterprise-agent-platform/machine-learning/predictions/undeploy-model), blue too.

## 9. Where it breaks

**Only one half is deleted.** You delete the deployments, the endpoint stays, and callers get a 404 from an address that looks alive. Or you set green to 0% and call it "off", and it costs \$61 a month. List endpoints *and* deployments when you look for forgotten machines.

**The endpoint gives up before the model does.** After the timeout the caller gets a 408, but your container may still be computing. If the caller tries again, the same work runs twice. Make the limit in your code shorter than the one of the endpoint.

**The error is in another place.** On Azure, status 424 means that *your container* did not answer with 200. Read its logs.

**Autoscaling hides a cold start.** A new machine must download the image, load the model and pass its health check. For a one-minute burst that is too late. For known hours, add machines on a schedule.

## Exercises

**1. By hand.** 80 requests per second, 0.2 s each, 8 slots per machine, 50% target. How many machines, and how many cores of Azure quota with 4 cores per machine? (Answer: $80 \times 0.2 = 16$ at once. $16 / 4 = 4$ machines. $\lceil 4.8 \rceil \times 4 = 20$ cores.)

**2. Is it broken?** You send 400 requests with 5% for green, and 11 come from green. (Answer: expected are 20, and the spread is $\sqrt{400 \times 0.05 \times 0.95} = 4.36$. Two spreads give 11 to 29. So 11 is at the edge: repeat the test before you search.)

**3. Choose.** 2,000 scanned contracts of 40 MB arrive each evening. Each takes 90 s, and the results are needed the next morning. Which shape, and which two limits rule out a SageMaker AI real-time endpoint? (Answer: batch. 40 MB is above 25 MB, and 90 s is above 60 s.)

**4. Harder.** In a copy of `endpoint_lab.py`, let the online shape run 3 machines from 8 to 18 h and 1 machine otherwise. What does a day cost? (Answer: $3 \times 10 + 1 \times 14 = 44$ machine hours, times 0.115 is \$5.06, against \$8.28 for 3 machines all day.) Then see which bursts still wait. (None: all four fall between 8 and 18 h.)

## Check yourself

<details>
<summary>Green has 0% of the traffic. Why does it still cost money, and why might you want that?</summary>

You pay for machines, not for requests. While both run, one number moves the traffic back.
</details>

<details>
<summary>Your endpoint can scale to zero. What does the first user see after a quiet night?</summary>

It depends on the shape. Serverless: a slow answer. An online endpoint at zero: an error, and the caller must try again. Asynchronous: the request waits in the queue and is answered after the start.
</details>

## Summary

- Online pays for hours. Serverless pays for work, asynchronous for work plus waking up, and batch wakes up once.
- Ask first whether somebody waits, and then whether they can bear a cold start.
- Machines: rate times duration, divided by the slots you want to fill. Then check the quota, which is larger.
- The endpoint is the address, the deployment is the machines. The split is a chance per request.
- Many rarely used models can share a machine, if the ones in use at the same time fit into its memory.
- 0% of the traffic is not 0 dollars. Delete the pair, then list what is left.

**Next: [9.32 Managed or Your Own, and Which Cloud?](32-choosing.md)** You know what each building block does, what it costs and how it fails. Now we choose between them, and between clouds.

## Further reading

- [Online endpoints in Azure Machine Learning](https://learn.microsoft.com/en-us/azure/machine-learning/concept-endpoints-online).
- [Safe rollout for online endpoints](https://learn.microsoft.com/en-us/azure/machine-learning/how-to-safely-rollout-online-endpoints).
- [Asynchronous endpoints that scale to zero](https://docs.aws.amazon.com/sagemaker/latest/dg/async-inference-autoscale.html). Read the optional policy at the end: without it, the first request can wait long for others.
