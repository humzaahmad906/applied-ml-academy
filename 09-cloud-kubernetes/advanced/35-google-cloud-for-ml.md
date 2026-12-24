# 9.35 Google Cloud for ML, Start to Finish

Your new team works on Google Cloud. You search for "Vertex AI" and find a product with another name. A colleague says: "Just put the file in the bucket, Eventarc wakes the function and it loads into BigQuery." You know every idea in that sentence, but few of the names.

This lesson goes from an empty account to a small system. A file of support tickets arrives, a hosted model labels each ticket, and the labels land in a table.

By the end you will be able to:

- set up a project, a budget and a spend cap, and keep test and production apart
- find the Google service for each idea of this course, by its name of today
- call Gemini without a key, and decide between shared and reserved capacity with a sum
- choose a store by how you read the data
- build a file-to-table system that survives a repeated event, then watch it and delete it

**You need:** [9.10](../beginner/10-identity.md) for roles, [9.16](../intermediate/16-queues-and-functions.md) for events and functions, [9.28](28-cloud-bills.md) for sums and [9.32](32-choosing.md). For another cloud, read [9.33 (AWS)](33-aws-for-ml.md) or [9.34 (Azure)](34-azure-for-ml.md) instead. **Time:** about 4 hours with the lab.

> Read this lesson only if Google Cloud is your cloud. Lessons 9.33 and 9.34 build the same system on AWS and on Azure.

**What was tested and what was not.** The logic in [`code/gcp_tour/`](../code/gcp_tour/) passed its tests on a laptop, with stand-ins for the bucket, the model and the table. **No command here was ever run on Google Cloud**, and the pipeline was never compiled. Expect to repair something. Facts and prices were read on Google's pages on 23 December 2026, for Iowa (`us-central1`).

## 1. Money, projects and the command line

### What this lesson can cost

| | Price | This lab |
|---|---|---|
| Model, Gemini 3.5 Flash-Lite | [\$0.30 per million tokens in, \$2.50 out](https://cloud.google.com/gemini-enterprise-agent-platform/generative-ai/pricing) | far below one cent |
| Function, events, table, logs | per use, each with a free part | below one cent |
| One pipeline run (section 5) | \$0.03, plus its machines | about \$0.05 |

**Forgotten for 30 days:** cents, for a few files and one image. The real risk is a large upload.

### A project is a box you can throw away

On Google Cloud, everything lives in a **project**: machines, buckets, roles and logs. A **billing account** pays for one or more projects.

A service account of the test project can do nothing in production until somebody gives it a role there. So use one project for each environment, and a new one for a lab: [shutting it down](https://docs.cloud.google.com/resource-manager/docs/delete-restore-projects) removes everything in it.

```bash
gcloud config configurations create tour
gcloud auth login
gcloud billing accounts list
export BILLING=0X0X0X-0X0X0X-0X0X0X        # yours, from the list
export PROJECT=gcp-tour-$(date +%s) REGION=us-central1

gcloud projects create ${PROJECT}
gcloud billing projects link ${PROJECT} --billing-account=${BILLING}
gcloud config set project ${PROJECT}
gcloud config set run/region ${REGION}
gcloud auth application-default login
```

### Profiles, and the login that ignores them

A **configuration** is Google's word for a command line profile: one account, one project, one region. Switch with `gcloud config configurations activate tour`.

But `gcloud` has one login, and your **Python code has another**: the last command above. It is called Application Default Credentials (ADC). Each new login [overwrites it](https://docs.cloud.google.com/sdk/gcloud/reference/auth/application-default/login). Switch the configuration, and your Python code stays with the old account. So name the project in the code.

### A budget warns, a cap stops

```bash
gcloud services enable billingbudgets.googleapis.com
gcloud billing budgets create --billing-account=${BILLING} --display-name=gcp-tour \
  --budget-amount=5USD --filter-projects=projects/${PROJECT} \
  --credit-types-treatment=exclude-all-credits \
  --threshold-rule=percent=0.50 --threshold-rule=percent=1.0
```

The currency must be the one of your billing account. A normal [budget](https://docs.cloud.google.com/billing/docs/how-to/budgets) only sends mail, and the first mail can take hours.

Google now also has [spend caps](https://docs.cloud.google.com/billing/docs/how-to/budgets-spend-caps). A cap covers one project, one service and one month. At 100% it pauses new use of that service. Set one for *Agent Platform* in the console, under Billing, at \$5.

The brake works with a delay, and it does not stop a machine or a disk that already exists.

## 2. The map

Names first. In April 2026, **Vertex AI** became the **Gemini Enterprise Agent Platform**. Google's pages now mostly say **Gemini platform**. Roles and addresses still say `aiplatform`. Vertex AI Pipelines is now Agent Platform Pipelines, Agent Engine is Agent Runtime, and Vector Search 2.0 is Agent Retrieval ([release notes](https://docs.cloud.google.com/gemini-enterprise-agent-platform/release-notes)).

| Idea | Lesson | On Google Cloud | Take it when |
|---|---|---|---|
| Machine | [9.9](../beginner/09-renting-machines.md) | Compute Engine | you need full control, or a special GPU or TPU |
| Identity | [9.10](../beginner/10-identity.md) | IAM, service accounts | always |
| Network | [9.13](../intermediate/13-private-networks.md) | VPC, Private Google Access | something must not reach the internet |
| Files | [9.14](../intermediate/14-storage.md) | Cloud Storage | it is the first place for all data |
| Secrets | [9.15](../intermediate/15-secrets-and-keys.md) | Secret Manager, Cloud KMS | a role cannot replace the password |
| Queue, event | [9.16](../intermediate/16-queues-and-functions.md) | Pub/Sub, Eventarc | work can wait, or several programs listen |
| Function | [9.16](../intermediate/16-queues-and-functions.md) | Cloud Run functions | you have code and want no Dockerfile |
| Several steps | [9.16](../intermediate/16-queues-and-functions.md) | Workflows | a retry should not repeat finished steps |
| Images, containers | [9.6](../beginner/06-images.md), [9.18](../intermediate/18-project-batch-scoring.md) | Artifact Registry, Cloud Run services and jobs | you have an image and want no machines |
| Kubernetes | [9.19](../intermediate/19-kubernetes-is-a-loop.md) | GKE | many teams share machines |
| Training, endpoints | [9.30](30-managed-training.md), [9.31](31-managed-endpoints.md) | Gemini platform | the model is your own |
| Hosted model | [9.32](32-choosing.md) | Gemini, and others in Model Garden | somebody else's model is good enough |
| Setup as code | [9.11](../beginner/11-infrastructure-as-code.md) | Terraform | you will build it twice |
| Logs, alarms | [9.25](../intermediate/25-logs-metrics-traces.md) | Cloud Logging, Cloud Monitoring | always |

## 3. Calling a hosted model: Gemini

### The call

```python
from google import genai

client = genai.Client(enterprise=True, project="YOUR_PROJECT", location="global")
answer = client.models.generate_content(
    model="gemini-3.5-flash-lite",
    contents="Say hello in one short line.",
)
print(answer.text, answer.usage_metadata)
```

There is no key here. `enterprise=True` means "use my project and my role". Without it, the package talks to the Gemini API for developers, which wants an API key.

If a tutorial imports `vertexai.generative_models`, stop: that module [was removed in June 2026](https://docs.cloud.google.com/gemini-enterprise-agent-platform/machine-learning/python-sdk/sdk-migration). The [package's own page](https://github.com/googleapis/python-genai) advises a newer call for new code, `client.interactions.create`, which can keep a conversation on the server. We need no memory, so we use the older call, which stays supported.

For JSON, give a schema: `response_mime_type` and [`response_json_schema`](https://docs.cloud.google.com/gemini/platform/models/capabilities/control-generated-output) in `config`. Still check the answer: if it is cut off at the token limit, it is broken JSON (lesson [7.3](../../07-llm-applications/beginner/03-reliable-output.md)).

### Who is allowed?

The caller needs the role `roles/aiplatform.user` on the project. It allows much more than calling a model, such as starting jobs. So give it to the service account of one small service, not to a team.

### Where does the request go?

`location` decides:

- **`global`**: any region with free capacity. Fewest refusals, no promise about the place.
- **`us` or `eu`**: the request is [processed inside that area](https://docs.cloud.google.com/gemini/platform/resources/locations).

For this model, everything except `global` costs 10% more.

### Shared or reserved?

| Way | You get | For |
|---|---|---|
| [Standard PayGo](https://docs.cloud.google.com/gemini-enterprise-agent-platform/models/standard-paygo) | shared, per token | the start, and most systems |
| Priority PayGo | served first, dearer | a user who waits |
| Flex PayGo (preview), Batch | half price, slower | work that can wait |
| Provisioned Throughput | capacity of your own, paid used or not | a steady load that must not be refused |

You buy Provisioned Throughput in units called **GSU**. For this model, one unit handles 3,360 tokens per second, and an output token counts as 9.

Assume 5 requests per second, each with 1,000 tokens in and 100 out:

$$
5 \times (1{,}000 + 9 \times 100) = 9{,}500 \text{ per second}, \qquad 9{,}500 / 3{,}360 = 2.83 \rightarrow 3 \text{ units}
$$

A unit costs about \$2,700 a month when you sign for one month, and \$2,000 when you sign for a year. So three units cost \$8,100 or \$6,000 a month.

The same load per token: one request costs $(1{,}000 \times 0.30 + 100 \times 2.50) / 1{,}000{,}000 = 0.00055$ dollars. A month of 730 hours has 13.14 million requests, so \$7,227.

So even at full load, day and night, the monthly unit is *dearer* than tokens. You buy certainty. Only the one-year price saves money, and only above $6{,}000 / 0.00055 = 10.9$ million requests a month, or 83% of the time.

### Quotas and error 429

Your organization has a **tier**, set by what it spent in the last 30 days. For the Flash-Lite models, the first tier (\$10 to \$250) gives 2 million tokens per minute, with output counted 9 times again.

A ticket with 400 tokens in and 20 out counts as $400 + 9 \times 20 = 580$. So the tier allows $2{,}000{,}000 / 580 = 3{,}448$ tickets per minute.

The tier is not a wall. You may go above it when there is room, and you get **error 429** when there is none. [Google's advice](https://docs.cloud.google.com/gemini/platform/models/deploy/error-code-429): use `global`, spread the requests evenly, and wait longer after each refusal.

### The end date

Every model has [a retirement date](https://docs.cloud.google.com/gemini/platform/models/model-versions). For [this one](https://docs.cloud.google.com/gemini/platform/models/gemini/3-5-flash-lite) it is 21 July 2027 or later. So the model name is a setting, and section 5 tests the next one.

## 4. Where do the results go?

Ask **how you will read the data**, not how much there is. A warehouse reads columns, a database reads rows ([3.29](../../03-data-engineering/intermediate/29-warehouses-and-clusters.md)). Google [lists all its stores](https://docs.cloud.google.com/docs/databases).

| You will ask | Take | The trap |
|---|---|---|
| "Give me this one document", from an app | [Firestore](https://docs.cloud.google.com/firestore/native/docs/overview) | You usually pay per document read, so a list of 10,000 is 10,000 reads |
| "Give me this key", very often, huge tables | [Bigtable](https://docs.cloud.google.com/bigtable/docs/overview) | One sorted key. Its nodes run day and night |
| Joins, transactions, questions not known yet | Cloud SQL, [AlloyDB](https://docs.cloud.google.com/alloydb/docs/overview) for more load, [Spanner](https://cloud.google.com/spanner) for many regions | Runs day and night |
| Sums over many rows, reports | **BigQuery** | You pay for what a query *reads* |

A small Cloud SQL machine with 1 vCPU and 3.75 GiB costs $0.0413 + 3.75 \times 0.007 = 0.06755$ dollars per hour, or \$48.64 in 30 days, before its disk. If you stop it, the [disk and the address still bill](https://docs.cloud.google.com/sql/docs/postgres/start-stop-restart-instance).

### BigQuery in five minutes

BigQuery has no machine to start. [You pay](https://cloud.google.com/bigquery/pricing) for storage and for each TiB that a query reads: \$6.25, with the first TiB of a month free. `LIMIT 10` does not make a query on a normal table cheaper, because the columns are read anyway.

What helps is a **partition**: the table is cut by day. Say a table has 2 TiB for 365 equal days. A query over all of it costs $2 \times 6.25 = 12.50$ dollars. With a filter on one day it costs $12.50 / 365 = 0.03$ dollars. `bq query --dry_run` shows the bytes first and runs nothing.

BigQuery can also do some ML by itself. [BigQuery ML](https://docs.cloud.google.com/bigquery/docs/bqml-introduction) trains models with SQL, a quick baseline. [`AI.CLASSIFY`](https://docs.cloud.google.com/bigquery/docs/reference/standard-sql/bigqueryml-syntax-ai-classify) asks Gemini for a label, once per row: `SELECT AI.CLASSIFY(text, ['billing', 'delivery']) ...`

**So if your tickets are already in BigQuery, you do not need the build in section 6.** But put a filter in that line: a model call for each row of a large table is a large bill.

### Vectors

Four places can do vector search ([7.12](../../07-llm-applications/intermediate/12-vector-search.md)):

| Place | Take it when | Watch out |
|---|---|---|
| [BigQuery](https://docs.cloud.google.com/bigquery/docs/vector-search-intro) | the vectors belong to rows there, and nobody waits for the answer | below 10 MB the [index stays empty](https://docs.cloud.google.com/bigquery/docs/vector-index), and the search reads everything |
| [pgvector in Cloud SQL](https://docs.cloud.google.com/sql/docs/postgres/generate-manage-vector-embeddings) | you filter with SQL and join | the machine above, always on |
| [Agent Retrieval](https://docs.cloud.google.com/gemini-enterprise-agent-platform/build/vector-search-2/overview) | a user waits, and the data is stored with its vectors | the newest, so check its limits |
| [Vector Search](https://docs.cloud.google.com/gemini-enterprise-agent-platform/build/vector-search/overview) | very many vectors and questions | you pay for each node while the index is *deployed*, used or not |

For the last one, [a small node](https://cloud.google.com/products/gemini-enterprise-agent-platform/pricing) (`e2-standard-2`) costs \$0.0938 per hour, or \$67.54 in 30 days. An `e2-standard-16` costs \$540.34.

**For our tickets:** we want counts per label and day. That is BigQuery, partitioned by day.

## 5. A managed pipeline

| | Agent Platform Pipelines | Workflows |
|---|---|---|
| Made for | building or testing a model | joining any services |
| You write | Python with the KFP package, which makes a YAML graph | YAML |
| Extra | skips a step whose inputs are the same | can wait [up to a year](https://docs.cloud.google.com/workflows/docs/overview) |
| Price | \$0.03 per run, plus the machines | the first 5,000 internal steps a month are free |

**The rule:** for a *model*, or a decision about one, take Pipelines. For *data or an action*, take Workflows. For one step, as in section 6, take neither.

Lesson [10.11](../../10-mlops/intermediate/11-a-pipeline-that-skips-work.md) builds a pipeline by hand, and [10.16](../../10-mlops/intermediate/16-the-model-gate.md) explains the gate. In ours, step one scores a model on a frozen test set. Step two fails if the score is under the bar, or not better than always giving the most common label. Run it before you change the model or the prompt.

```python
@dsl.pipeline(name="check-model")
def check_model(project: str, model: str, rules: str, schema: str, bucket: str, name: str, bar: float):
    scores = score_step(project=project, model=model, rules=rules, schema=schema, bucket=bucket, name=name)
    gate_step(accuracy=scores.outputs["accuracy"], baseline=scores.outputs["baseline"], bar=bar)
```

This function only draws a graph, and Google runs it later. So each step carries its own imports, and uses nothing else from your file. The prompt comes from the `main.py` of the build, so the test checks the real thing.

**The trap is the cache.** A step with the same inputs is [skipped](https://docs.cloud.google.com/gemini-enterprise-agent-platform/machine-learning/pipelines/configure-caching), and its old answer is used. The input here is the *name* of the test file. Change the file under the same name, and you get the old score. So the name has a version: `test-v1.jsonl`.

A step runs on an `e2-standard-4` if you ask for nothing else, at \$0.154 per hour. With two steps of 4 minutes each (an example): $0.03 + (8 / 60) \times 0.154 = 0.05$ dollars.

## 6. The build: from a file to a table

> **No cloud account?** The part "Rehearse for free" needs only Python. Read the rest.

![A file makes an event, the event calls a function that asks Gemini and loads BigQuery](../images/gcp-flow.svg)

[`main.py`](../code/gcp_tour/main.py) is the function, [`pipeline.py`](../code/gcp_tour/pipeline.py) the check from section 5, and [`play.py`](../code/gcp_tour/play.py) makes toy tickets, tests on your laptop and checks the real result.

### One event, two deliveries

Eventarc delivers each event **at least once**. So the same file can come twice, even at the same moment, and every count would be wrong.

In BigQuery, [a job id works only once](https://docs.cloud.google.com/bigquery/docs/reliability-import). So we make the id from the file:

```python
def base_id(bucket, name, generation):
    return "tickets-" + hashlib.sha256(f"{bucket}/{name}#{generation}".encode()).hexdigest()[:32]
```

The **generation** is a number that Cloud Storage gives to each upload. The same upload always makes the same id, and a second load with it is refused:

```python
try:
    job = bq.load_table_from_json(rows, table, job_id=job_id, job_config=config)
except Conflict:
    job = bq.get_job(job_id)      # somebody else is loading this file: wait for that job
job.result()                      # raises when the load failed
```

If a load *fails*, its id is used up as well. So the function adds a number, `-0`, `-1` and so on, and `find_job` looks for the first free one. If it finds a finished load, it stops before it calls the model.

### Which errors should come back?

For Eventarc, a normal answer means "done", and an error means "send it again".

| Error | Will waiting help? | What we do |
|---|---|---|
| A broken file | no | log it, answer "done" |
| Error 429, or a failed load | yes | raise, so the event comes back after 10 seconds or more |
| The model lost a ticket | perhaps | raise |

We send 20 tickets in one call, and a model can skip one. So each ticket has an id, and an answer with another set of ids is refused.

### Rehearse for free

You need only Python, and no account.

> Run it yourself: `python code/gcp_tour/play.py test`

Each line names one promise, such as "two copies at the same time give ten rows". `FAILED` marks a broken one.

> Run it yourself: `python code/gcp_tour/play.py make /tmp/gcp-tour`

This writes two files with ten tickets each, a broken file, and a test set of 20 others.

### Accounts and rights

```bash
export INBOX=${PROJECT}-inbox WORK=${PROJECT}-work
export NUMBER=$(gcloud projects describe ${PROJECT} --format='value(projectNumber)')
sa() { echo "$1@${PROJECT}.iam.gserviceaccount.com"; }
allow() { gcloud projects add-iam-policy-binding ${PROJECT} \
  --member="serviceAccount:$1" --role="$2" --condition=None --quiet; }

gcloud services enable aiplatform.googleapis.com artifactregistry.googleapis.com \
  bigquery.googleapis.com cloudbuild.googleapis.com compute.googleapis.com eventarc.googleapis.com \
  logging.googleapis.com monitoring.googleapis.com pubsub.googleapis.com run.googleapis.com storage.googleapis.com

for B in ${INBOX} ${WORK}; do gcloud storage buckets create gs://${B} --location=${REGION}; done
for A in scorer trigger checker; do gcloud iam service-accounts create ${A}; done

# The function: call the model, start load jobs, read the inbox
allow $(sa scorer) roles/aiplatform.user
allow $(sa scorer) roles/bigquery.jobUser
gcloud storage buckets add-iam-policy-binding gs://${INBOX} \
  --member="serviceAccount:$(sa scorer)" --role=roles/storage.objectViewer

# The trigger may receive events. Cloud Storage may publish them. The builder may build
allow $(sa trigger) roles/eventarc.eventReceiver
allow $(gcloud storage service-agent --project=${PROJECT} --format='value(.)') roles/pubsub.publisher
allow ${NUMBER}-compute@developer.gserviceaccount.com roles/run.builder
```

### The table

```bash
bq query --location=${REGION} --use_legacy_sql=false "
CREATE SCHEMA tour OPTIONS (location = '${REGION}');
CREATE TABLE tour.tickets (ticket STRING, label STRING, file STRING, model STRING, scored_at TIMESTAMP)
PARTITION BY DATE(scored_at);
GRANT \`roles/bigquery.dataEditor\` ON SCHEMA tour TO 'serviceAccount:$(sa scorer)';"
```

The scorer may write in this dataset only. The ticket text is not stored again, because it can hold private data.

### Deploy

```bash
gcloud run deploy scorer --source code/gcp_tour --function on_upload --base-image python314 --region ${REGION} \
  --service-account $(sa scorer) --no-allow-unauthenticated \
  --concurrency 1 --max-instances 3 --timeout 300 --cpu 1 --memory 1Gi \
  --set-env-vars GOOGLE_CLOUD_PROJECT=${PROJECT},REGION=${REGION},MODEL=gemini-3.5-flash-lite,TABLE=${PROJECT}.tour.tickets

gcloud run services add-iam-policy-binding scorer --region ${REGION} \
  --member="serviceAccount:$(sa trigger)" --role=roles/run.invoker

gcloud eventarc triggers create new-tickets --location=${REGION} \
  --destination-run-service=scorer --destination-run-region=${REGION} \
  --event-filters="type=google.cloud.storage.object.v1.finalized" \
  --event-filters="bucket=${INBOX}" --service-account=$(sa trigger)
```

There is no Dockerfile: `--source code/gcp_tour` sends that folder to Google, which builds the image. `--max-instances 3` is the brake: at most three files at once. The 1 GiB of memory is a guess: look at the memory graph of the service, and lower it if there is room.

If the trigger fails with "permission denied", wait some minutes and repeat it.

**Now the step that most guides leave out.** Behind the trigger is a Pub/Sub subscription. It waits [only 10 seconds](https://docs.cloud.google.com/run/docs/configuring/request-timeout) for an answer, and then sends the event again, while your function is still working. Our table survives that, but you pay for the model twice. So allow more time than the function has, and [stop trying](https://docs.cloud.google.com/eventarc/docs/retry-events) after 10 minutes in place of 24 hours:

```bash
export SUB=$(gcloud eventarc triggers describe new-tickets --location=${REGION} \
  --format='value(transport.pubsub.subscription)')
gcloud pubsub subscriptions update ${SUB} --ack-deadline=600 --message-retention-duration=10m
```

### Send the files

Wait two minutes: a new trigger needs time.

```bash
gcloud storage cp /tmp/gcp-tour/inbox/a.jsonl /tmp/gcp-tour/inbox/b.jsonl gs://${INBOX}/
sleep 60
bq query --location=${REGION} --use_legacy_sql=false --format=json --max_rows=1000 \
  'SELECT ticket, label, file FROM tour.tickets' > /tmp/gcp-tour/rows.json
python code/gcp_tour/play.py check /tmp/gcp-tour/rows.json /tmp/gcp-tour
```

How to read the result:

- **`missing` is not empty:** a file was not loaded, or no event arrived. The queries in section 7 tell which.
- **`more than once` is not empty:** did you upload the same file twice? That is a new generation, so it counts as new work.
- **The model is not better than the keyword rule:** 20 invented tickets prove nothing. On your own tickets it would mean that you need no model ([7.5](../../07-llm-applications/beginner/05-build-the-test-first.md)).
- **t-020 is "billing":** its text gave an order, and the model obeyed ([8.19](../../08-ai-agents-security/intermediate/19-prompt-injection.md)).

### What a thousand tickets cost

Assume 400 tokens in and 20 out per ticket, and 50 calls of 5 seconds each.

- **Model:** $1000 \times (400 \times 0.30 + 20 \times 2.50) / 1{,}000{,}000 = 0.170$ dollars
- **Function:** $50 \times 5 \times (0.000024 + 0.0000025) = 0.007$ dollars
- **Loading:** nothing, load jobs are free

Together \$0.177. The function mostly waits, and is still only 4% of the bill.

### Run the check from section 5

```bash
allow $(sa checker) roles/aiplatform.user
gcloud storage buckets add-iam-policy-binding gs://${WORK} \
  --member="serviceAccount:$(sa checker)" --role=roles/storage.objectUser
gcloud storage cp /tmp/gcp-tour/test-v1.jsonl gs://${WORK}/

python -m venv /tmp/gcp-tour/venv && source /tmp/gcp-tour/venv/bin/activate
uv pip install "kfp>=2,<3" "google-cloud-aiplatform>=2.0.1"
python code/gcp_tour/pipeline.py compile
python code/gcp_tour/pipeline.py submit --project ${PROJECT} --bucket ${WORK} --account $(sa checker) --bar 0.8
```

If `gate` is red, the pipeline *works* and the model did not pass. If `score-test-set` is red, open its log.

## 7. Logs and alarms

A function that writes one line of JSON gets [a searchable entry](https://docs.cloud.google.com/run/docs/logging). Its fields are under `jsonPayload`. The [query language](https://docs.cloud.google.com/logging/docs/view/logging-query-language) is a list of conditions, and a new line means "and".

Did anything arrive? Ask for the requests:

```bash
gcloud logging read 'resource.type="cloud_run_revision"
resource.labels.service_name="scorer"
httpRequest.status>0' --freshness=1h --limit=20 --format='table(timestamp, httpRequest.status, httpRequest.latency)'
```

- **No lines:** the event never came. Look at the trigger and its bucket.
- **403:** the role `run.invoker` is missing.
- **500:** the function raised an error, and the event comes back.
- **204:** done, or a broken file. Then ask:

```bash
gcloud logging read 'resource.labels.service_name="scorer"
jsonPayload.event=("file_failed" OR "try_failed")' \
  --freshness=1h --format='table(timestamp, jsonPayload.event, jsonPayload.file, jsonPayload.reason)'
```

This language finds lines and cannot add them up. For tokens per day, use Log Analytics in the console, which [reads the same logs with SQL](https://docs.cloud.google.com/logging/docs/log-analytics). Logs cost \$0.50 per GiB after [the first 50 GiB a month](https://cloud.google.com/products/observability/pricing), and are kept for 30 days.

### An alarm

A [log-based alert](https://docs.cloud.google.com/logging/docs/alerting/log-based-alerts) sends a mail when a matching line appears:

```bash
export CHANNEL=$(gcloud beta monitoring channels create --display-name=me --type=email \
  --channel-labels=email_address=you@example.com --format='value(name)')
cat > /tmp/gcp-tour/alert.json <<EOF
{"displayName": "ticket file failed", "combiner": "OR",
 "conditions": [{"displayName": "error line", "conditionMatchedLog": {
   "filter": "resource.type=\"cloud_run_revision\" AND resource.labels.service_name=\"scorer\" AND jsonPayload.event=(\"file_failed\" OR \"try_failed\")"}}],
 "alertStrategy": {"notificationRateLimit": {"period": "300s"}, "autoClose": "604800s"},
 "notificationChannels": ["${CHANNEL}"]}
EOF
gcloud monitoring policies create --policy-from-file=/tmp/gcp-tour/alert.json
gcloud storage cp /tmp/gcp-tour/inbox/broken.jsonl gs://${INBOX}/
```

The last line sends the broken file. A mail should follow within minutes.

For "more than 20 in an hour", make a [log-based metric](https://docs.cloud.google.com/logging/docs/logs-based-metrics/counter-metrics) that counts the lines, and put the alert on the metric.

**After ten minutes of errors, the event is gone.** To try again, copy the file into the bucket again. It counts as new work.

## 8. What Google does its own way

**TPUs.** Lesson [9.9](../beginner/09-renting-machines.md) explains these chips, and when moving to them pays back. You pay [per chip](https://cloud.google.com/tpu/pricing). The chip called Trillium costs \$2.70 per hour in `us-east1`, or \$1.35 with *flex-start*, where you wait until capacity is free. Eight chips cost $8 \times 2.70 = 21.60$ dollars an hour. Rent them [through Compute Engine](https://docs.cloud.google.com/tpu/docs/tpus-in-compute-engine), GKE or the Gemini platform. The older Cloud TPU API, used in many tutorials, is deprecated.

**Managed instance groups.** You give a template and a number, and [Compute Engine](https://docs.cloud.google.com/compute/docs/instance-groups) keeps that many equal machines alive. It replaces one that fails a health check, adds machines under load, and rolls out a new image step by step, at no extra price. Take it for a model on a few GPU machines, when Kubernetes would be too much ([9.32](32-choosing.md)). Give the health check time: if loading takes 6 minutes and the check gives up after 5, the group kills every machine before it is ready.

**Dataflow** runs programs written with [Apache Beam](https://docs.cloud.google.com/dataflow/docs/concepts/beam-programming-model), where the same code can read a finished file or an endless stream. Google starts and stops the workers. Take it when many machines must share one job, such as joining terabytes. A batch job ends by itself. **A streaming job runs, and bills, until you [cancel or drain](https://docs.cloud.google.com/dataflow/docs/guides/stopping-a-pipeline) it.** Drain finishes the data already inside.

**VPC Service Controls** draw a [perimeter](https://docs.cloud.google.com/vpc-service-controls/docs/overview) around projects. IAM asks "who are you?". The perimeter asks "where does the data go?". A thief with a valid login still cannot copy your bucket to another project. You need an organization for it. Start in *dry-run* mode, which logs what would be blocked and blocks nothing.

## 9. Where it breaks

**The function writes into its own inbox.** If the function saved a result in the bucket that starts it, each result would start it again. That is a loop with a model bill. So `scorer` may only read there, and other files go into a second bucket.

**The dataset is "not found".** If your code asks in `US` and the data is in `us-central1`, BigQuery does not find it. Name the location each time.

**It works for you and not for the function.** On your laptop, Python uses *your* login, and you are the owner of the project. The function runs as `scorer`.

### Delete everything

The second command removes everything in the project.

```bash
gcloud projects describe ${PROJECT}
gcloud projects delete ${PROJECT}

gcloud billing budgets list --billing-account=${BILLING} --format='table(name, displayName)'
gcloud billing budgets delete NAME_FROM_THE_LIST   # and the spend cap, in the console

gcloud auth application-default revoke
gcloud config configurations activate default
gcloud config configurations delete tour
rm -rf /tmp/gcp-tour check_model.yaml
```

You can restore a project for 30 days, but its buckets may be gone sooner. Its id is never free again.

## Exercises

**1. Reserved or not.** Your load is 12 requests per second, with 500 tokens in and 40 out. How many units of Provisioned Throughput is that? (Answer: $12 \times (500 + 9 \times 40) = 10{,}320$ per second, and $10{,}320 / 3{,}360 = 3.07$. So 4 units, and the fourth is nearly empty.)

**2. Choose a store.** (a) A phone app shows one customer's last order. (b) An analyst asks each month for the average per country over three years. (c) A shop needs orders and stock to change together. (Answer: (a) Firestore, one document. (b) BigQuery, and nothing runs in between. (c) Cloud SQL, because this is a transaction.)

**3. Harder: a new prompt.** You improve the rules and want to score old files again, without losing the old labels. What do you change? (Answer: copying the files again makes new generations, so they are scored. But then each ticket has two labels, and nothing says which prompt made which. So add a column with a prompt version to the table and to the rows, and let every query name one version.)

## Check yourself

<details>
<summary>You switched the gcloud configuration, and your Python script still writes to the old project. Why?</summary>

Python uses the Application Default Credentials, a separate file. Name the project in the code, and log in again if the account differs.
</details>

## Summary

- One project for each environment. A lab gets its own project, so that one command deletes it.
- Reserved throughput buys certainty. Do the sum before you call it a saving.
- Events come at least once. A BigQuery job id made from the file makes the load happen once.
- Raise the 10 second limit behind the trigger, and let only errors that waiting can repair come back.

**Next: [9.36 Sharing a Cluster: Rights and Limits](36-sharing-a-cluster.md).** One system on one cloud belongs to one team. Now several teams share a cluster, and you decide what each of them may do.

## Further reading

- [Trigger functions from Cloud Storage](https://docs.cloud.google.com/run/docs/tutorials/trigger-functions-storage). Google's version of our build.
