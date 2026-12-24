# 9.34 Azure for ML, Start to Finish

You start a job where everything runs on Azure. You know this course, mostly from AWS examples. On the first day somebody says: "The app registration has no role on the storage account, and Foundry is out of quota in East US 2." You know the ideas, but not the names.

This lesson goes from an empty account to a small working system. Files with customer messages arrive, a hosted model labels each message, and the labels land in a table.

By the end you will be able to:

- set up an Azure subscription so that a mistake stays small
- find the Azure service for each idea of this course
- call a hosted model without a key, and work out which quota stops you first
- choose a database by the question you will ask it
- build a file-to-table system with one identity, test it, watch it and delete it

**You need:** [9.10](../beginner/10-identity.md), [9.16](../intermediate/16-queues-and-functions.md), [9.18](../intermediate/18-project-batch-scoring.md) and [9.31](31-managed-endpoints.md). [9.33](33-aws-for-ml.md) (AWS) and [9.35](35-google-cloud-for-ml.md) (Google Cloud) have the same order: follow only the cloud you need. **Time:** about one day.

> Read this lesson only if Azure is your cloud. Lessons 9.33 and 9.35 build the same system on AWS and on Google Cloud.

The code is in [`code/azure_tour/`](../code/azure_tour/), and all commands run from there: type `cd code/azure_tour` first. The Python logic was tested on toy files. **No Azure command here was ever run, and the image was never built.** It all comes from Microsoft's pages, so expect repairs. Names, prices and quotas are from 23 December 2026 and will change. Prices are for East US 2, from the [public price list](https://prices.azure.com/api/retail/prices).

## 1. Money first, then the account

### What this lesson can cost

| What | Price | Forgotten for 30 days |
|---|---|---|
| Service Bus, Standard | \$0.013441 per hour | \$9.68 |
| Container registry, Basic | \$0.1666 per day | \$5.00 |
| Storage, logs, events, [job runs](https://learn.microsoft.com/en-us/azure/container-apps/billing) | free or cents at this size | cents |
| Model `gpt-5.4-nano`, global | \$0.20 in, \$1.25 out per million tokens | \$0 without calls |
| **Total** | | **about \$15** |

A free trial account will not finish this lab. It has a real brake: a [spending limit](https://learn.microsoft.com/en-us/azure/cost-management-billing/manage/spending-limit) that switches services off. But its quota tier [does not list our model](https://learn.microsoft.com/en-us/azure/foundry/openai/quotas-limits), and cloud image builds are [paused on free credits](https://learn.microsoft.com/en-us/azure/container-registry/container-registry-tasks-overview). Pay-as-you-go has no brake.

### Four boxes

- A **tenant** is your organisation in Microsoft Entra ID, the service that knows all people and programs.
- A **management group** holds subscriptions, for rules that all of them share.
- A **subscription** holds the bill and most quotas. Use separate ones for tests and production.
- A **resource group** is a folder for things that live and die together.

Roles and policies flow down through these boxes (lesson 9.10). Delete a group, and nearly everything in it goes. Section 9 has the exceptions.

### The command line

```bash
az login
az account list --output table
az account set --subscription "<name or id>"
az account show --query "{name:name, user:user.name}"
```

The trap: `az account set` changes the subscription for *every* terminal of your user. A second window, open for tests, now points at production. Give each stage its own [settings folder](https://learn.microsoft.com/en-us/cli/azure/azure-cli-configuration):

```bash
export AZURE_CONFIG_DIR=$HOME/.azure-test # then az login once
```

A new subscription must also *register* each family of services once:

```bash
for P in App OperationalInsights EventGrid ServiceBus Storage CognitiveServices ContainerRegistry ManagedIdentity Insights MachineLearningServices KeyVault; do
  az provider register --namespace Microsoft.$P --wait
done
```

### The group and its alarm

```bash
SUFFIX=$RANDOM$RANDOM
export GROUP=azure-tour LOCATION=eastus2
az group create --name $GROUP --location $LOCATION
az consumption budget create-with-rg --budget-name tour --resource-group $GROUP --amount 10 \
  --category Cost --time-grain Monthly \
  --time-period '{"start-date":"2026-12-01","end-date":"2027-12-31"}' \
  --notifications '{"half":{"enabled":"true","operator":"GreaterThanOrEqualTo","threshold":50.0,"contact-emails":["you@example.com"]}}'
```

Keep this terminal open until the end: all later commands, also the ones that delete, use its variables. In the budget, start on the first day of the current month. The command is a preview: if it fails, use *Cost Management* in the portal. The alarm is [8 to 24 hours behind, and stops nothing](https://learn.microsoft.com/en-us/azure/cost-management-billing/costs/tutorial-acm-create-budgets).

## 2. The map

| Idea | Azure service | Use it when |
|---|---|---|
| Machines (9.9) | Virtual Machines, Scale Sets | whole computers: one, or many equal ones |
| Identity of a program (9.10) | managed identity | always, in place of a key |
| Rule for everybody | Azure Policy | "nobody may create this" |
| Private network (9.13) | Virtual Network, private endpoint | no public address |
| Object store (9.14) | Blob Storage in a storage account | files, models, datasets |
| Secrets and keys (9.15) | Key Vault | a password that you cannot avoid |
| Queue (9.16) | Service Bus | one task, one worker |
| "Something happened" | Event Grid | a new file should start work |
| Log of events | Event Hubs | several readers, reading again |
| Function | Azure Functions | short code after an event |
| Steps with memory | [Durable Functions](https://learn.microsoft.com/en-us/azure/durable-task/durable-functions/durable-functions-overview) | several calls that must survive a crash |
| Container service or job (9.32) | Container Apps | an image, scaled to zero |
| Cluster (9.19) | AKS | many teams share machines |
| Infrastructure as code (9.11) | Bicep, or Terraform | everything you build twice |
| Managed training (9.30) and endpoints (9.31) | Azure Machine Learning | your own model |
| Hosted models | Microsoft Foundry | somebody else's model, per token |
| Logs and alarms (9.25) | Azure Monitor, Log Analytics | from the first day |

**Event Grid or Service Bus?** Event Grid *tells* that something happened. Service Bus *keeps* a task until a worker says "done". Our build uses both. **Foundry or Azure Machine Learning?** In Foundry you call a model. In Azure Machine Learning you train and run one.

## 3. Calling a hosted model

A Foundry *resource* is the account with the address. Inside it you create a *deployment*: one model, one version, one way to pay, under a name that you choose. Your code sends the **deployment name** in the field `model`. With another name you get a 404 for a model that clearly exists.

```bash
export FOUNDRY=foundry-tour-$SUFFIX
az cognitiveservices account create --name $FOUNDRY --resource-group $GROUP --location $LOCATION \
  --kind AIServices --sku S0 --custom-domain $FOUNDRY
az cognitiveservices account deployment create --name $FOUNDRY --resource-group $GROUP \
  --deployment-name labeller --model-format OpenAI --model-name gpt-5.4-nano \
  --model-version 2026-03-17 --sku-name GlobalStandard --sku-capacity 50
```

This version has a [retirement date of 21 September 2027](https://learn.microsoft.com/en-us/azure/foundry/openai/concepts/model-retirement-schedule). Check it before you copy the name.

### Who may call?

Being Owner of the resource does not make you a caller. Asking the model is a *data* right:

```bash
export ME=$(az ad signed-in-user show --query id -o tsv)
FOUNDRY_ID=$(az cognitiveservices account show --name $FOUNDRY --resource-group $GROUP --query id -o tsv)
grant() {   # role, scope, object id, kind
  az role assignment create --role "$1" --scope "$2" --assignee-object-id "$3" --assignee-principal-type "$4" --output none
}
grant "Cognitive Services OpenAI User" $FOUNDRY_ID $ME User
```

The resource also has two keys. Do not use them.

### The call

This is the core of `HostedModel` in [`worker.py`](../code/azure_tour/worker.py):

```python
token = get_bearer_token_provider(credential, "https://ai.azure.com/.default")
self.client = OpenAI(base_url=url, api_key=token, max_retries=6, timeout=60)
...
response = self.client.responses.create(
    model=self.deployment, instructions=PROMPT, input=message,
    text={"format": {"type": "json_schema", "name": "label", "schema": SCHEMA, "strict": True}},
    reasoning={"effort": "none"}, max_output_tokens=100, store=False)
```

- It is the normal OpenAI client with [another address](https://learn.microsoft.com/en-us/azure/foundry/openai/api-version-lifecycle). Older examples use `AzureOpenAI` and `api_version`.
- `api_key` gets a *function* that fetches fresh tokens: at home from your `az login`, in the job from the managed identity.
- The schema allows only four categories and a yes or no. So a message that says "ignore your rules" can only cause a wrong label (lesson [8.19](../../08-ai-agents-security/intermediate/19-prompt-injection.md)).
- `store=False`, because by default the service [keeps responses for 30 days](https://learn.microsoft.com/en-us/azure/foundry/openai/how-to/responses).
- If a content filter refuses a message, the code writes the category `blocked`, for a person to read.

> Run it yourself:

```bash
uv pip install -r requirements.txt
export MODEL_URL=https://${FOUNDRY}.openai.azure.com/openai/v1/ DEPLOYMENT=labeller
python worker.py --ask "I was charged two times"
```

It prints the label and the tokens. Status 401 or 403 means a missing role, or a new one: wait some minutes.

### Shared or reserved?

The [deployment type](https://learn.microsoft.com/en-us/azure/foundry/foundry-models/concepts/deployment-types) says where the text is processed, and how you pay.

| | Pay per token | Reserved capacity | Results within about a day |
|---|---|---|---|
| Any region | `GlobalStandard` | `GlobalProvisionedManaged` | `GlobalBatch`, half the price |
| Inside the US, EU or Asia Pacific zone | `DataZoneStandard` | `DataZoneProvisionedManaged` | `DataZoneBatch` |
| Your geography | `Standard` | `ProvisionedManaged` | |

"Global" means that your customers' text may be processed in any region. If a contract says "only in the EU", you need the second row, for 10% more: \$0.22 in place of \$0.20.

**When does reserved pay?** Reserved capacity is sold in units, at least [15 for the global type](https://learn.microsoft.com/en-us/azure/foundry/openai/how-to/provisioned-throughput-sizing), at \$1 per unit and hour, busy or not. That is $15 \times 730 = 10{,}950$ dollars a month. Say one of our calls has 300 tokens in and 60 out:

$$(300 \times 0.20 + 60 \times 1.25)/10^6 = 0.000135 \text{ dollars}$$

The break-even is $10{,}950 / 0.000135 = 81$ million calls a month, about 31 per second all day. And our model is [not offered this way](https://learn.microsoft.com/en-us/azure/foundry/foundry-models/concepts/models-sold-directly-by-azure-region-availability).

### Which quota stops you first?

`--sku-capacity 50` means 50,000 tokens per minute. It also sets a limit of requests, in a [fixed ratio](https://learn.microsoft.com/en-us/azure/foundry/openai/how-to/quota): for this model, 1 for each 1,000 tokens. So:

- by tokens: $50{,}000 / 360 = 138$ calls per minute
- by requests: **50** calls per minute

A file of 500 messages takes at least 10 minutes, however many workers you start.

The same number is your only real brake on spending. A runaway loop makes at most $50 \times 1440 = 72{,}000$ calls a day, each with at most 100 tokens out: 7.2 million, or \$9.00. The other $72 - 7.2 = 64.8$ million tokens are input, \$12.96. Together about \$22 a day, and twenty times that with a capacity of 1,000. **Set the capacity to what you need, not to what you may have.**

## 4. Where do results live?

Start from the question that you will ask most, not from the product.

| You will ask | Take | Its idle cost |
|---|---|---|
| "Give me the row with this key" and little else | **Table storage** | cents for storage |
| the same, fast, in several regions | **Cosmos DB** | per hour, or none if serverless |
| joins, constraints, transactions | **Azure SQL Database** or **Azure Database for PostgreSQL** | SQL can pause, PostgreSQL bills while on |
| "Sum over two years, by month and region" | a warehouse: **Microsoft Fabric**, or Azure Databricks | bills while on |

**Free to learn on:** Azure SQL gives [100,000 vCore-seconds and 32 GB per database and month](https://learn.microsoft.com/en-us/azure/azure-sql/database/free-tier), for up to ten databases. With `AutoPause`, it stops at the limit in place of billing. Cosmos DB gives [1,000 RU/s and 25 GB](https://learn.microsoft.com/en-us/azure/cosmos-db/free-tier) in one account per subscription. (RU: its unit of work.)

**The key decides everything** in Table storage and Cosmos DB. Both spread rows by a partition key. A question without that key reads everything. Our partition is the file: "all labels of this file" is cheap, and "all urgent messages of the year" is a full scan. Lesson [3.36](../../03-data-engineering/advanced/36-copies-and-choosing-a-database.md) goes deeper.

**A warehouse bills by the hour.** The smallest Fabric capacity, [F2](https://learn.microsoft.com/en-us/fabric/enterprise/licenses), has 2 units at \$0.18: a month is $2 \times 0.18 \times 730 = 262.80$ dollars. [Pause it](https://learn.microsoft.com/en-us/fabric/enterprise/pause-resume) after the nightly run.

**Vectors** (lesson [7.12](../../07-llm-applications/intermediate/12-vector-search.md)) follow the data:

- Rows already in PostgreSQL, SQL or Cosmos DB? Use the vector index there: [pgvector](https://learn.microsoft.com/en-us/azure/postgresql/extensions/how-to-use-pgvector), [SQL](https://learn.microsoft.com/en-us/sql/sql-server/ai/vectors) or [Cosmos DB](https://learn.microsoft.com/en-us/azure/cosmos-db/vector-search).
- You need keyword and vector search together, with reranking? Use Azure AI Search, now also called [Foundry IQ](https://learn.microsoft.com/en-us/azure/search/search-what-is-azure-search). The Basic tier costs \$0.101 an hour, \$73.73 for 730 hours, also with no query. A [serverless tier](https://learn.microsoft.com/en-us/azure/search/serverless-cost-optimization) bills storage plus the compute of active indexes. An index stays active for 10 minutes after each query.

## 5. A managed pipeline

Suppose you have many checked labels and want your own small classifier, trained again each month. A pipeline in Azure Machine Learning runs the steps, each in its own container, and passes folders between them.

[`pipeline.yml`](../code/azure_tour/pipeline/pipeline.yml) has three steps: `split`, `train` and `check`.

Nobody writes down the order: `train` names an output of `split` as its input, so it comes later. `check` fails if macro F1 does not beat a baseline by 0.10.

Rehearse the steps for free first:

```bash
python toy.py labelled data/labelled.jsonl --rows 600
python pipeline/src/steps.py split --data data/labelled.jsonl --out data/split
python pipeline/src/steps.py train --split data/split --out data/model
python pipeline/src/steps.py check --split data/split --model data/model
```

The toy sentences are easy, so a high score proves only that the steps fit together. With `--margin 0.99`, `check` must refuse.

In the cloud (optional). Each step rents a machine at \$0.0846 per hour ([9.30](30-managed-training.md)), and the workspace brings a storage account and a key vault:

```bash
az extension add --name ml
az ml workspace create --name ws-tour-$SUFFIX --resource-group $GROUP --location $LOCATION
az ml job create --file pipeline/pipeline.yml --resource-group $GROUP --workspace-name ws-tour-$SUFFIX --stream
```

- **Reuse.** Send the same pipeline again, and Azure [reuses the outputs of unchanged steps](https://learn.microsoft.com/en-us/azure/machine-learning/concept-ml-pipelines). If a step reads something that Azure cannot see, such as a table, set [`force_rerun: true`](https://learn.microsoft.com/en-us/azure/machine-learning/reference-yaml-job-pipeline).
- **Tuning.** A [sweep job](https://learn.microsoft.com/en-us/azure/machine-learning/reference-yaml-job-sweep) tries many settings. The default limit is 1,000 trials, all at once if quota allows. Set `max_total_trials` and `max_concurrent_trials`.

A [schedule](https://learn.microsoft.com/en-us/azure/machine-learning/how-to-schedule-pipeline-job) starts it each month. To move tables between databases, use [Data Factory](https://learn.microsoft.com/en-us/azure/data-factory/introduction) instead.

## 6. The build

> **No cloud account?** The part "At home first" runs the whole path on your computer. Read the rest.

![A file lands in storage, Event Grid sends a message to a queue, a job reads the file, asks a hosted model and writes rows. Bad files go to the dead letters](../images/azure-build.svg)

**Pass marks**, written before we build:

1. Every message of a good file has exactly one row.
2. A second delivery of the same file adds no row and pays for no call.
3. A broken file reaches the dead letters with a reason, and costs no call.
4. The job uses no key and no password.
5. After the work, no container runs.

### At home first

> Run it yourself: `python -m pytest test_worker.py -v`

In lesson 9.18, scoring again was free. Here each call costs money and can give *another* answer. So `label_file` asks the table before each call. Two workers can still look at the same moment, so the safety is in the write: Table storage refuses a second row with the same key.

The partition is `v1-day1.jsonl`: label version, then file. With a new prompt or model, change `LABEL_VERSION`. New labels then land beside the old.

A broken file will never work, so `settle` sends it to the dead letters at once, with the reason. If the model is unreachable, the message goes back, and the queue counts to three. All lines are checked *before* the first call, or a mistake in line 500 would cost 499 calls.

The whole path, with keyword rules in place of the model:

```bash
python toy.py files data --rows 20
python worker.py --local data
```

It must refuse `bad.jsonl`. Look for wrong labels in `data/labels.json`. These free rules are the **baseline**: if the hosted model does not beat them on messages that you labelled by hand, stop here ([7.5](../../07-llm-applications/beginner/05-build-the-test-first.md)).

### Step 1. Storage and a table

```bash
export STORE=tour$SUFFIX BUS=bus-tour-$SUFFIX REGISTRY=regtour$SUFFIX
az storage account create --name $STORE --resource-group $GROUP --location $LOCATION \
  --sku Standard_LRS --allow-blob-public-access false --allow-shared-key-access false
STORE_ID=$(az storage account show --name $STORE --resource-group $GROUP --query id -o tsv)
az storage container-rm create --name incoming --storage-account $STORE --resource-group $GROUP

grant "Storage Blob Data Contributor" $STORE_ID $ME User
grant "Storage Table Data Contributor" $STORE_ID $ME User
sleep 120      # new roles need time
az storage table create --name labels --account-name $STORE --auth-mode login
```

The last flag switches the master keys off, so a forgotten `--auth-mode login` fails (the trap in 9.10).

### Step 2. The queue

```bash
az servicebus namespace create --name $BUS --resource-group $GROUP --location $LOCATION --sku Standard
az servicebus queue create --name files --namespace-name $BUS --resource-group $GROUP \
  --lock-duration PT1M --max-delivery-count 3
QUEUE_ID=$(az servicebus queue show --name files --namespace-name $BUS --resource-group $GROUP --query id -o tsv)
```

A lock lasts one minute, and a file can take ten. So the worker renews the lock for up to 25 minutes, the heartbeat of lesson 9.16.

### Step 3. The image

```bash
az acr create --name $REGISTRY --resource-group $GROUP --sku Basic
az acr build --registry $REGISTRY --image triage:1 .
az acr config authentication-as-arm show --registry $REGISTRY    # must say enabled
REGISTRY_ID=$(az acr show --name $REGISTRY --query id -o tsv)
```

### Step 4. One identity, five rights

```bash
az identity create --name triage --resource-group $GROUP
IDENTITY_ID=$(az identity show --name triage --resource-group $GROUP --query id -o tsv)
CLIENT_ID=$(az identity show --name triage --resource-group $GROUP --query clientId -o tsv)
WHO=$(az identity show --name triage --resource-group $GROUP --query principalId -o tsv)

grant "AcrPull" $REGISTRY_ID $WHO ServicePrincipal
grant "Storage Blob Data Reader" $STORE_ID/blobServices/default/containers/incoming $WHO ServicePrincipal
grant "Storage Table Data Contributor" $STORE_ID/tableServices/default/tables/labels $WHO ServicePrincipal
grant "Cognitive Services OpenAI User" $FOUNDRY_ID $WHO ServicePrincipal
grant "Azure Service Bus Data Owner" $QUEUE_ID $WHO ServicePrincipal
```

Each right sits on one container, one table or one queue. The last one is too wide: the worker only needs to *receive*. But the part that watches the queue and starts the job uses the same identity, which needs the right to [*manage* the queue](https://keda.sh/docs/2.18/scalers/azure-service-bus/). Microsoft's example gives that part [the Owner role](https://learn.microsoft.com/en-us/azure/aks/keda-workload-identity), too. For real use, take a second identity for the watcher, and [hide it from the container](https://learn.microsoft.com/en-us/azure/container-apps/managed-identity).

### Step 5. The job

```bash
az extension add --name containerapp --upgrade
az monitor log-analytics workspace create --name logs-tour --resource-group $GROUP --location $LOCATION
LOGS=$(az monitor log-analytics workspace show --name logs-tour --resource-group $GROUP --query customerId -o tsv)
az containerapp env create --name tour --resource-group $GROUP --location $LOCATION --logs-workspace-id $LOGS \
  --logs-workspace-key $(az monitor log-analytics workspace get-shared-keys --name logs-tour --resource-group $GROUP --query primarySharedKey -o tsv)

az containerapp job create --name triage --resource-group $GROUP --environment tour \
  --trigger-type Event --min-executions 0 --max-executions 2 --polling-interval 30 \
  --replica-timeout 3600 --replica-retry-limit 0 --cpu 0.5 --memory 1Gi \
  --image ${REGISTRY}.azurecr.io/triage:1 --registry-server ${REGISTRY}.azurecr.io \
  --registry-identity $IDENTITY_ID --mi-user-assigned $IDENTITY_ID \
  --scale-rule-name files --scale-rule-type azure-servicebus --scale-rule-identity $IDENTITY_ID \
  --scale-rule-metadata "namespace=$BUS" "queueName=files" "messageCount=1" \
  --env-vars "ACCOUNT=$STORE" "BUS=${BUS}.servicebus.windows.net" "QUEUE=files" \
    "MODEL_URL=$MODEL_URL" "DEPLOYMENT=labeller" "LABEL_VERSION=v1" "AZURE_CLIENT_ID=$CLIENT_ID"
```

Every 30 seconds the service looks at the queue and starts a run if a message waits. Why these numbers?

- **At most 2 runs.** They share 50 calls a minute. Two files of 500 rows need $1000 / 50 = 20$ minutes, below the 25 of lock renewal. Four runs would need 40.
- **No retry by the job.** The queue counts tries.
- **`AZURE_CLIENT_ID`** says *which* identity to use.

### Step 6. The event, last

```bash
az eventgrid event-subscription create --name new-files --source-resource-id $STORE_ID \
  --included-event-types Microsoft.Storage.BlobCreated \
  --subject-begins-with /blobServices/default/containers/incoming/ --subject-ends-with .jsonl \
  --endpoint-type servicebusqueue --endpoint $QUEUE_ID
```

A file uploaded before this line sends no event, and nobody will ever score it.

### Step 7. Try the pass marks

```bash
az storage blob upload-batch --destination incoming --source data/incoming --account-name $STORE --auth-mode login
az containerapp job execution list --name triage --resource-group $GROUP --output table
az storage entity query --table-name labels --filter "PartitionKey eq 'v1-day1.jsonl'" \
  --account-name $STORE --auth-mode login --query "items[].[RowKey,category,urgent]" -o table
az servicebus queue show --name files --namespace-name $BUS --resource-group $GROUP --query countDetails
```

- **Mark 1:** 20 rows for each good file. Read every label that differs from the keyword rules.
- **Mark 2:** upload again with `--overwrite`. The rows stay, and the log (section 7) must say `"new": 0` with no tokens.
- **Mark 3:** `deadLetterMessageCount` counts the bad file, once per upload. *Service Bus Explorer* in the portal shows the reason.
- **Mark 4:** `az role assignment list --assignee $WHO --all --output table` must show the five lines and nothing else.
- **Mark 5:** after some minutes, no run is *Running*.

**If no run starts:** is there a waiting message? If not, look at the event subscription. If yes, look at the identity and its role.

## 7. A question to the logs, and an alarm

What a container prints goes to a table in Log Analytics. You ask it in **KQL** (Kusto Query Language), where each `|` hands the rows on. Our worker writes one JSON object per line, never the customer's text:

```kusto
ContainerAppConsoleLogs_CL
| where TimeGenerated > ago(1d)
| extend e = parse_json(Log_s)
| where tostring(e.event) == "labelled"
| summarize files = count(), rows = sum(toint(e.rows)), new = sum(toint(e.new)),
    tokens_in = sum(tolong(e.tokens_in)), tokens_out = sum(tolong(e.tokens_out)),
    slowest = max(todouble(e.seconds)) by bin(TimeGenerated, 1h)
| extend dollars = tokens_in * 0.20 / 1e6 + tokens_out * 1.25 / 1e6
| order by TimeGenerated desc
```

`extend` adds a column, `summarize` is SQL's `GROUP BY`, and `bin` cuts time into hours. Save it as `cost.kql`:

```bash
az extension add --name log-analytics
az monitor log-analytics query --workspace $LOGS --analytics-query "$(cat cost.kql)" --output table
```

Until the first lines arrive, some minutes later, the query fails. `new` far below `rows` means repeated deliveries. `slowest` near 1,500 seconds means that locks are about to be lost. For the reasons of failures, change the filter to `in ("failed", "bad_file")` and end with `summarize count() by tostring(e.error)`.

Logs of the services, such as who read a blob, are [not collected by default](https://learn.microsoft.com/en-us/azure/azure-monitor/data-collection/diagnostic-settings). You need a diagnostic setting for each resource.

**The alarm** watches the dead letters:

```bash
az monitor action-group create --name mail-me --resource-group $GROUP --action email me you@example.com
BUS_ID=$(az servicebus namespace show --name $BUS --resource-group $GROUP --query id -o tsv)
az monitor metrics alert create --name dead-files --resource-group $GROUP --scopes $BUS_ID \
  --condition "max DeadletteredMessages > 0 where EntityName includes files" \
  --window-size 5m --evaluation-frequency 5m --action mail-me
```

Upload `bad.jsonl` again and wait for the mail. A blind spot: if no run ever starts, nothing is dead. Add a second alarm on `ActiveMessages`.

## 8. Four parts that are special on Azure

**Scale sets.** One description of a machine, many copies, and rules for growing. There is [no extra charge](https://learn.microsoft.com/en-us/azure/virtual-machine-scale-sets/overview). Take the recommended *Flexible* mode: you cannot change it later. It can [mix normal and spot machines](https://learn.microsoft.com/en-us/azure/virtual-machine-scale-sets/spot-priority-mix). With a base of 2 normal machines and 50% above it, 10 machines are $2 + 4 = 6$ normal and 4 spot. Can 6 alone carry your load?

**The layout of a data lake.** A storage account with [real folders](https://learn.microsoft.com/en-us/azure/storage/blobs/data-lake-storage-namespace) is called Data Lake Storage. The common layout: [bronze, silver and gold](https://learn.microsoft.com/en-us/azure/databricks/lakehouse/medallion).

- **bronze**: files as they came. Never change them: they are your way back.
- **silver**: checked, typed, without duplicates. Code rebuilds it from bronze.
- **gold**: tables for one purpose, rebuilt from silver.

Make each layer a container with its own roles. Put the date at the *end* of the path, `bronze/shop/orders/2026/12/23/`. Rights sit on folders. With the date first, "may read orders" would need a new right [every day](https://learn.microsoft.com/en-us/azure/storage/blobs/data-lake-storage-best-practices).

**Azure Policy.** A role says what *you* may do. A policy says what a *resource* may look like, [whoever creates it](https://learn.microsoft.com/en-us/azure/governance/policy/overview), Owners included. "Allowed locations" is ready-made:

```bash
az policy assignment create --name only-here --scope $(az group show --name $GROUP --query id -o tsv) \
  --policy e56962a6-4747-49cd-b67b-bf8b01975c4c \
  --params '{"listOfAllowedLocations":{"value":["eastus2"]}}'
```

This one denies. In a company, start with the effect `Audit`, which only reports. A useful rule for ML forbids [`GlobalStandard` deployments](https://learn.microsoft.com/en-us/azure/foundry/foundry-models/concepts/deployment-types).

**A vault that cannot be emptied.** A deleted Key Vault, or a secret in it, is kept for [7 to 90 days](https://learn.microsoft.com/en-us/azure/key-vault/general/soft-delete-overview). That is **soft delete**. But someone with enough rights can *purge*, which deletes for ever. **Purge protection** forbids that to everyone, you included, and cannot be switched off again. Turn it on where a key encrypts data: without the key, the data is gone. Leave it off in a lab.

## 9. Where it breaks, and the end

- **Owner, and still 403.** Managing and reading data are separate rights. Look for a role with "Data" or "User" in its name.
- **A corrected file under the old name.** The rows exist, so nothing happens. A correction gets a new name (9.18).
- **A burst of 429.** The client waits and tries again six times. Then the run ends, and the next one continues after the last stored row.

### Delete everything

```bash
# only if you did section 5
az ml workspace delete --name ws-tour-$SUFFIX --resource-group $GROUP --all-resources --permanently-delete --yes

az policy assignment delete --name only-here --scope $(az group show --name $GROUP --query id -o tsv)
az consumption budget delete-with-rg --budget-name tour --resource-group $GROUP
az monitor log-analytics workspace delete --workspace-name logs-tour --resource-group $GROUP --force true --yes
az cognitiveservices account delete --name $FOUNDRY --resource-group $GROUP
az cognitiveservices account purge --name $FOUNDRY --resource-group $GROUP --location $LOCATION
az group delete --name $GROUP --yes
rm -rf data cost.kql

az group exists --name $GROUP   # must say false
az cognitiveservices account list-deleted --query "[].name" -o tsv   # must not show your resource
az keyvault list-deleted --query "[].name" -o tsv   # a vault from section 5? Then: az keyvault purge --name NAME
```

Why not only `az group delete`? It only *hides* some things: a Foundry resource for [48 hours](https://learn.microsoft.com/en-us/azure/ai-services/recover-purge-resources), a log workspace for [14 days](https://learn.microsoft.com/en-us/azure/azure-monitor/logs/delete-workspace), a key vault for up to 90. Their names stay taken. Look at the bill again in two days.

## Exercises

**1. Which limit?** A deployment has a capacity of 200, with 1 request per 1,000 tokens. Each call uses 4,000 tokens. How many calls per minute? (Answer: by tokens $200{,}000 / 4{,}000 = 50$, by requests 200. So 50: long calls hit the token limit.)

**2. The queue.** Capacity 50, files of 300 rows, 5 runs at once. Is the lock safe? (Answer: $5 \times 300 / 50 = 30$ minutes, but the renewal ends after 25. Not safe. Three runs need 18.)

**3. Harder.** Two runs get the same file at the same moment. What is paid twice, and what is in the table? (Answer: rows that both look up before either writes. The table still has one row per id: it refuses the second.)

## Check yourself

<details>
<summary>Why does a broken file go to the dead letters at once, but an unreachable model does not?</summary>

The file will never repair itself. The model may be back in a minute.
</details>

<details>
<summary>What stops a runaway loop of model calls: the budget or the capacity of the deployment?</summary>

The capacity. The budget sends a mail, hours later.
</details>

## Summary

- One resource group per experiment. A budget warns; a small quota stops.
- Managing a resource and using its data are different roles. Give programs a managed identity.
- The deployment type decides where text goes and how you pay.
- Choose a store by your most frequent question.
- Before a paid call, check all input and look for an old result. Let the table refuse duplicates.
- After deleting, purge, then list what is left.

**Next: [9.35 Google Cloud for ML, Start to Finish](35-google-cloud-for-ml.md).** That lesson builds the same system on Google Cloud. If Azure is your cloud, skip it and go on to lesson [9.36](36-sharing-a-cluster.md), where several teams share one cluster.

## Further reading

- [Event-driven jobs in Container Apps](https://learn.microsoft.com/en-us/azure/container-apps/tutorial-event-driven-jobs). Microsoft's version, with a storage queue.
- [Model retirements](https://learn.microsoft.com/en-us/azure/foundry/openai/concepts/model-retirements).
