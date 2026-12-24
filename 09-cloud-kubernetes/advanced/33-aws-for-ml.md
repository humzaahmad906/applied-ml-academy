# 9.33 AWS for ML, Start to Finish

Your new job runs on AWS. You know what a role, a bucket and an endpoint are. On Monday you get a login, and the console shows a very long list of services. Which ones do you need, and how do they fit together?

This lesson goes from an empty account to a small system. A file of support tickets arrives, a hosted model labels each ticket, and the labels land in a table. Then you break it, read its logs and delete it.

By the end you will be able to:

- set up an account, a budget and command line profiles that keep test and production apart
- pick the AWS service for each idea of this course
- call a hosted model with a role that can call nothing else
- choose a database, a warehouse and a vector store by how you read the data
- build, watch and delete a workflow on AWS

**You need:** [9.10](../beginner/10-identity.md) for roles, [9.16](../intermediate/16-queues-and-functions.md) for events and functions, [9.28](28-cloud-bills.md) for sums and [9.32](32-choosing.md). For another cloud, read [9.34 (Azure)](34-azure-for-ml.md) or [9.35 (Google Cloud)](35-google-cloud-for-ml.md) instead. **Time:** about 4 hours with the lab.

> Read this lesson only if AWS is your cloud. The next two build the same system on Azure and on Google Cloud.

**What was tested and what was not.** The code in [`code/aws_tour/`](../code/aws_tour/) was tried on a laptop, with stand-ins for the bucket, the model and the table. The template was **never deployed**. Read the plan before you run it. Facts and prices were read on the linked pages and in AWS's [public price files](https://docs.aws.amazon.com/awsaccountbilling/latest/aboutv2/price-changes.html) on 23 December 2026, for Virginia (`us-east-1`).

## 1. Money, accounts and the command line

### What this lesson can cost

| | Price | This lab |
|---|---|---|
| Model, Nova 2 Lite | \$0.33 per million tokens in, \$2.75 out | far below one cent for 8 tickets |
| Workflow, functions, table | per use (section 6) | below one cent |
| Two alarms | \$0.10 each per month | at most \$0.20 |

**While idle:** only the alarms and a few stored kilobytes. **Forgotten for 30 days:** about \$0.20. The real risk is a large upload: 100,000 tickets would cost about \$27.

A new account starts on one of two [plans](https://docs.aws.amazon.com/awsaccountbilling/latest/aboutv2/free-tier-plans.html). Both give \$100 of credit. The **free plan** charges nothing, but it ends after six months or when the credit is used up. Then the account **closes**. The **paid plan** bills what the credit does not cover.

### Two kinds of budget

The budget from lesson 9.10 updates up to three times a day. A loop that calls a model can be faster. AWS now has [AI cost budgets](https://docs.aws.amazon.com/cost-management/latest/userguide/budgets-managing-costs.html), which update within minutes of usage. They can even [block new Bedrock requests](https://docs.aws.amazon.com/cost-management/latest/userguide/budgets-action-block-bedrock.html) at the limit, but only if the budget is made in the management account of an organization. In a single account you get the warning and no brake.

Set the normal budget now (sign in first, see *Profiles* below):

```bash
export AWS_REGION=us-east-1
export ACCOUNT=$(aws sts get-caller-identity --query Account --output text)
aws budgets create-budget --account-id ${ACCOUNT} \
  --budget '{"BudgetName":"aws-tour","BudgetLimit":{"Amount":"5","Unit":"USD"},"TimeUnit":"MONTHLY","BudgetType":"COST"}' \
  --notifications-with-subscribers '[{"Notification":{"NotificationType":"ACTUAL","ComparisonOperator":"GREATER_THAN","Threshold":50},"Subscribers":[{"SubscriptionType":"EMAIL","Address":"you@example.com"}]}]'
```

### One account is one blast radius

A role in the test account can do nothing in production unless both sides allow it (lesson 9.10). So companies use one account for each environment, joined in an **organization** with one bill.

If you are alone, one account is enough. Protect its first login, the **root user**: turn on multi-factor login, [create no access keys for it](https://docs.aws.amazon.com/IAM/latest/UserGuide/root-user-best-practices.html), and work as an administrator user.

Who protects what? AWS calls it [shared responsibility](https://aws.amazon.com/compliance/shared-responsibility-model/). AWS looks after the building, the hardware and the layer below your machine. You look after your data, your permissions and, on an EC2 machine, the operating system.

### Profiles

Old guides paste a permanent access key into `aws configure`. Today you sign in through the browser and get credentials that expire.

- **Your own account:** [`aws login`](https://docs.aws.amazon.com/cli/latest/userguide/cli-configure-sign-in.html) (version 2.32 or later). An IAM user needs the policy `SignInLocalDevelopmentAccess`.
- **A company:** usually [`aws configure sso`](https://docs.aws.amazon.com/cli/latest/userguide/cli-configure-sso.html), with an address from your team.

A **profile** is a name for one login, one account and one region:

```bash
aws login --profile study
aws configure set region us-east-1 --profile study
export AWS_PROFILE=study
aws sts get-caller-identity
```

`AWS_PROFILE` holds for this terminal only. Give no profile the name `default`, and a forgotten profile becomes an error in place of a change in the wrong account.

## 2. The map

| Idea | Lesson | On AWS | Take it when |
|---|---|---|---|
| Machine | [9.9](../beginner/09-renting-machines.md) | EC2 | you need full control or a special GPU |
| Identity | [9.10](../beginner/10-identity.md) | IAM roles | always |
| Network | [9.13](../intermediate/13-private-networks.md) | VPC, endpoints | something must not reach the internet |
| Files | [9.14](../intermediate/14-storage.md) | S3 | it is the first place for all data |
| Secrets | [9.15](../intermediate/15-secrets-and-keys.md) | Secrets Manager, KMS | a role cannot replace the password |
| Queue, event | [9.16](../intermediate/16-queues-and-functions.md) | SQS, EventBridge | work can wait, or several programs listen |
| Function | [9.16](../intermediate/16-queues-and-functions.md) | Lambda | a run is short and needs no GPU |
| Several steps | [9.16](../intermediate/16-queues-and-functions.md) | Step Functions | a retry should not repeat finished steps |
| Images, containers | [9.6](../beginner/06-images.md), [9.18](../intermediate/18-project-batch-scoring.md) | ECR, ECS on Fargate | you have an image and want no machines |
| Kubernetes | [9.19](../intermediate/19-kubernetes-is-a-loop.md) | EKS | many teams share machines |
| Training, endpoints | [9.30](30-managed-training.md), [9.31](31-managed-endpoints.md) | SageMaker AI | the model is your own |
| Hosted model | [9.32](32-choosing.md) | Bedrock | somebody else's model is good enough |
| Setup as code | [9.11](../beginner/11-infrastructure-as-code.md) | CloudFormation, or Terraform | you will build it twice, or must delete all of it |
| Logs, alarms | [9.25](../intermediate/25-logs-metrics-traces.md) | CloudWatch | always |
| Who did what | [9.15](../intermediate/15-secrets-and-keys.md) | CloudTrail | you ask who changed or called something |

If a tutorial uses SageMaker Model Monitor, Clarify or Ground Truth, or the first Bedrock Agents, stop: these are [closed to new customers](https://aws.amazon.com/about-aws/whats-new/2026/06/aws-service-availability/). For agents, AWS now offers AgentCore ([course 8, appendix](../../08-ai-agents-security/intermediate/23-managed-agents.md)).

## 3. Calling a hosted model: Bedrock

### The call

Bedrock offers models of many companies behind one request format, called **Converse**. We use Amazon's Nova 2 Lite.

```python
import boto3

bedrock = boto3.client("bedrock-runtime", region_name="us-east-1")
answer = bedrock.converse(
    modelId="us.amazon.nova-2-lite-v1:0",
    messages=[{"role": "user", "content": [{"text": "Say hello in one short line."}]}],
    inferenceConfig={"maxTokens": 50, "temperature": 0},
)
print(answer["output"]["message"]["content"][0]["text"], answer["usage"])
```

There is no key in this code. Your login or role signs the request, as with a bucket. Install the package with `uv pip install "boto3[crt]"`: without the part in brackets, Python [cannot use](https://boto3.amazonaws.com/v1/documentation/api/latest/guide/credentials.html) the credentials from `aws login`.

Look at the name of the model. `amazon.nova-2-lite-v1:0` is the model. With `us.` in front, it is an **inference profile**: a door that sends your request to one of several regions. The [model's page](https://docs.aws.amazon.com/bedrock/latest/userguide/model-card-amazon-nova-2-lite.html) says that from Virginia it cannot be called without such a door. There are [two kinds](https://docs.aws.amazon.com/bedrock/latest/userguide/cross-region-inference.html):

- **`us.`, `eu.`, `jp.`** keep the request inside a geography.
- **`global.`** may use any commercial region, and costs about 10% less.

If a rule says that data stays in the EU, use `eu.` and never `global.`.

### Who is allowed?

The old advice to request each model in the console is mostly out of date. [Many models are open](https://docs.aws.amazon.com/bedrock/latest/userguide/model-access.html) to any role with the right permission. For models of other companies, the first call also starts a subscription in AWS Marketplace, so the first caller needs rights for that.

The trap is in the policy. A request through a profile touches the profile **and** the model in each region behind it. If you allow only the profile, you get `AccessDenied`. You need [two statements](https://docs.aws.amazon.com/bedrock/latest/userguide/geographic-cross-region-inference.html), here from our template and shortened:

```yaml
- Effect: Allow
  Action: "bedrock:InvokeModel"          # Converse needs this right, too
  Resource:
    - !Sub "arn:aws:bedrock:${AWS::Region}:${AWS::AccountId}:inference-profile/us.${Model}"
    - !Sub "arn:aws:bedrock:${AWS::Region}:${AWS::AccountId}:project/default"
- Effect: Allow
  Action: "bedrock:InvokeModel"
  Resource:                              # us-east-1, us-east-2 and us-west-2
    - !Sub "arn:aws:bedrock:us-east-1::foundation-model/${Model}"
    - ...
  Condition:
    StringEquals:
      "bedrock:InferenceProfileArn": "...the profile above..."
```

The condition says: this model, but only through this door. The line with `project` is new. Bedrock now sorts calls into [projects](https://docs.aws.amazon.com/bedrock/latest/userguide/projects.html), and the [reference](https://docs.aws.amazon.com/bedrock/latest/APIReference/API_runtime_Converse.html) asks for a right on the default one, too. A company rule that blocks unused regions can also break the call.

### Shared or reserved?

By default you share the machines with everybody and pay per token. AWS offers [other tiers](https://docs.aws.amazon.com/bedrock/latest/userguide/service-tiers-inference.html):

| Way | You get | For |
|---|---|---|
| Standard | shared, per token | the start, and most systems |
| Flex | cheaper and slower. Half price for this model | work that can wait |
| Priority | served first, dearer | a user who waits |
| Batch | a file in, a file out later. Half price for this model | a large pile |
| Reserved, or Provisioned Throughput | capacity of your own, paid used or not | a steady, heavy load |

Not every model has every tier. When does your own capacity pay? One unit of [Provisioned Throughput for this model](https://docs.aws.amazon.com/bedrock/latest/userguide/prov-thru-supported.html) costs \$60.50 per hour without a commitment. Assume a ticket of 400 tokens in and 20 out:

$$
\frac{400 \times 0.33 + 20 \times 2.75}{1{,}000{,}000} = 0.000187 \text{ dollars}, \qquad \frac{60.50}{0.000187} = 323{,}529 \text{ tickets per hour}
$$

That is 90 per second, day and night. Below that, stay with tokens. Above it, ask AWS how much one unit can do.

### Quotas

The quota is counted in **tokens per minute**, and it [counts tokens that you have not used](https://docs.aws.amazon.com/bedrock/latest/userguide/quotas-token-burndown.html). When a request starts, its input *plus* its `maxTokens` is taken from the quota. What was not needed is given back at the end.

Say your quota is 100,000 (an example). A ticket has 400 tokens, and the answer needs 20.

- With `maxTokens` at 4,000, each request takes 4,400 at the start. Only $100{,}000 / 4{,}400 = 22$ fit at the same time.
- With `maxTokens` at 100, it takes 500, and 200 fit.

The bill is the same. So lower `maxTokens` before you ask for more quota. For some models one output token also counts as several. A new account may have [lower quotas](https://docs.aws.amazon.com/bedrock/latest/userguide/quotas.html) than the published ones, so look at your own:

```bash
aws service-quotas list-service-quotas --service-code bedrock \
  --query "Quotas[?contains(QuotaName,'Nova 2 Lite')].[QuotaName,Value]" --output table
```

### The end date

The same page says "EOL no sooner than 2 December 2026", with a notice of at least 6 months. That date has passed, so the notice may come any day. That is why the model name is a setting in our template.

## 4. Where do the results go?

Ask **how you will read the data**, not how much there is. Lesson [3.29](../../03-data-engineering/intermediate/29-warehouses-and-clusters.md) explains why a warehouse reads columns and a database reads rows.

| You will ask | Take | Price while idle | The trap |
|---|---|---|---|
| "Give me ticket t-007", very often | **DynamoDB** | storage only | You can search only by the keys that you planned. An item holds [at most 400 KB](https://docs.aws.amazon.com/amazondynamodb/latest/developerguide/Constraints.html) |
| Joins, transactions, questions not known yet | **Aurora PostgreSQL**, serverless | storage only, if it may [pause](https://docs.aws.amazon.com/AmazonRDS/latest/AuroraUserGuide/aurora-serverless-v2-auto-pause.html) | The first query after a pause waits. One open connection prevents the pause |
| A sum over last year, now and then | **Athena** on files in S3 | storage only | \$5 per TB *read*. A query without a filter on the partition reads all of it |
| Reports all day, many people | **Redshift** Serverless | storage only | Each start bills [at least 60 seconds](https://docs.aws.amazon.com/redshift/latest/mgmt/serverless-billing.html), and the default size is 128 units |

A unit of Redshift costs \$0.375 per hour. A dashboard sends one tiny query every five minutes, so each one bills a full minute: $128 \times 0.375 / 60 = 0.80$ dollars. With 12 queries an hour that is \$9.60 an hour. At the smallest size, 4 units, it is \$0.30.

### Vectors

Lesson [7.12](../../07-llm-applications/intermediate/12-vector-search.md) explains vector search. On AWS, compare four places:

| Place | Take it when | Example price |
|---|---|---|
| **[S3 Vectors](https://docs.aws.amazon.com/AmazonS3/latest/userguide/s3-vectors.html)** | many vectors, few questions, and 100 ms up to a second is fine | \$0.06 per GB-month, plus queries |
| **[DynamoDB vector index](https://docs.aws.amazon.com/amazondynamodb/latest/developerguide/VectorSearch.html)** | the items are in DynamoDB already | per GB written and searched |
| **[pgvector](https://docs.aws.amazon.com/AmazonRDS/latest/AuroraUserGuide/AuroraPostgreSQL.VectorDB.html) in Aurora** | you filter with SQL and join | half a unit, always on: $0.5 \times 0.12 \times 730 = 43.80$ dollars a month |
| **[OpenSearch Serverless](https://docs.aws.amazon.com/opensearch-service/latest/developerguide/serverless-scaling.html)** | keyword and vector search together, many questions | one unit, always on: $0.24 \times 730 = 175.20$ dollars a month |

One million vectors with 1,024 numbers of 4 bytes are 4.1 GB, so \$0.25 a month in S3 Vectors. OpenSearch Serverless can now go to zero, too, with a cold start.

**For our tickets:** one row per ticket, read by its number. That is DynamoDB. The key is the ticket plus the version of the scorer, so a new prompt writes beside the old one.

## 5. A managed pipeline

| | SageMaker Pipelines | Step Functions |
|---|---|---|
| Made for | building a model: prepare, train, evaluate, register | joining any AWS services |
| You write | Python that produces a graph | JSON, or a drawing in the console |
| Extra | [skips steps whose input is the same](https://docs.aws.amazon.com/sagemaker/latest/dg/pipelines-caching.html), and records which data made which model | waits for people, retries, up to one year |
| Price of the service itself | [none](https://docs.aws.amazon.com/sagemaker/latest/dg/pipelines.html), you pay for the jobs | \$0.025 per 1,000 steps |

**The rule:** if the result is a *model*, take SageMaker Pipelines. If the result is *data or an action*, take Step Functions. Lesson [10.11](../../10-mlops/intermediate/11-a-pipeline-that-skips-work.md) builds the first kind. We build the second.

Step Functions has [two types](https://docs.aws.amazon.com/step-functions/latest/dg/choosing-workflow-type.html), and you cannot change it later. **Standard** keeps the history of each run for 90 days and bills per step. **Express** runs for at most five minutes, may run twice, and bills by time and memory. We take Standard, to *see* each step.

## 6. The build: from a file to a table

> **No cloud account?** The part "Rehearse for free" runs the real functions on your computer. Read the rest.

![A file makes an event, the event starts a workflow that reads, scores and saves each ticket](../images/aws-flow.svg)

The folder has four files:

| File | What it is |
|---|---|
| `functions/app.py` | two Lambda functions: read a file, score one ticket |
| `pipeline.asl.json` | the workflow |
| `template.yaml` | everything else: bucket, table, roles, rule, alarms |
| `play.py` | plays the workflow on your laptop, and checks the result from AWS |

### The function that scores

```python
def score(event, context):
    response = bedrock.converse(
        modelId=os.environ["MODEL_PROFILE"],
        system=[{"text": RULES}],
        messages=[{"role": "user", "content": [{"text": event["text"]}]}],
        inferenceConfig={"maxTokens": 100, "temperature": 0},
        toolConfig={"tools": [TOOL], "toolChoice": {"tool": {"name": "save_label"}}},
    )
    usage = response["usage"]
    log.info("model called", extra={
        "ticket": event["ticket"], "tokens_in": usage["inputTokens"],
        "tokens_out": usage["outputTokens"], "model_ms": response["metrics"]["latencyMs"]})
    return {"ticket": event["ticket"], "version": os.environ["SCORER_VERSION"],
            "label": label_in(response), ...}
```

- **The answer comes as a tool call.** The tool has one field with four allowed labels, and `toolChoice` forces the model to use it. `label_in` still checks the label, because a schema is a request and not a promise (lesson [7.3](../../07-llm-applications/beginner/03-reliable-output.md)).
- **It logs before it checks.** A useless answer costs tokens, too. The text of the ticket is never logged: it can hold private data.
- **It tries only once.** If the AWS client and the workflow both retry, their numbers multiply.

### The workflow

One step, shortened:

```json
"Score": {
  "Type": "Task",
  "Resource": "arn:aws:states:::lambda:invoke",
  "Arguments": {"FunctionName": "${ScoreFunction}", "Payload": "{% $states.input %}"},
  "Output": "{% $states.result.Payload %}",
  "Retry": [
    {"ErrorEquals": ["ThrottlingException", "..."],
     "IntervalSeconds": 2, "MaxAttempts": 4, "BackoffRate": 2, "JitterStrategy": "FULL"},
    {"ErrorEquals": ["BadAnswer"], "IntervalSeconds": 1, "MaxAttempts": 1}],
  "Catch": [{"ErrorEquals": ["States.ALL"], "Next": "SaveFailure", "Output": {"...": "..."}}],
  "Next": "SaveLabel"
}
```

Text between `{%` and `%}` is computed, in a small language called JSONata. The `.$` names in lesson 9.16 are the older style. Do not mix the two.

The errors are treated by what can help:

| Error | Will waiting help? | What we do |
|---|---|---|
| Too many tokens (`ThrottlingException`) | yes | 4 more tries. The waits are random, below 2, 4, 8 and 16 seconds |
| A bad answer | perhaps | 1 more try |
| A bad file | no | fail at once, and send a mail |

The workflow writes the row itself, without a function:

```json
"ConditionExpression": "attribute_not_exists(ticket) OR outcome = :failed"
```

An event can arrive twice (lesson 9.16). A finished row is never replaced, but a failed one may be repaired by a second run.

A step may pass on [at most 256 KiB](https://docs.aws.amazon.com/step-functions/latest/dg/service-quotas.html), and one run may have at most 25,000 events in its history. By our count, a ticket without retries makes about 14 events, so $25{,}000 / 14 \approx 1{,}785$ tickets fit. `parse` refuses files above 200,000 bytes or 1,000 tickets. For more, split the file.

### Rehearse for free

You need Python with `boto3`. No account is used here.

```bash
python code/aws_tour/play.py make data
python code/aws_tour/play.py run data
```

`run` uses the real functions and the real workflow file. A **keyword rule** plays the model. It is also your baseline: if a list of words does as well, you need no model. Then:

- `bad.jsonl` must fail as a whole, and `tickets.jsonl` must succeed.
- With `--twice`, the second round must say "already there" for each ticket. But count the calls to the model: they double. The table is safe, the bill is not.
- With `--refuse 99`, every call is refused. Read the status of `tickets.jsonl`, then its rows. Section 7 comes back to this.

### Deploy

We use **CloudFormation**, AWS's own tool for what lesson 9.11 did with Terraform. AWS keeps the state, and everything in a **stack** is deleted together. The code needs a small bucket first.

```bash
export CODE=aws-tour-code-${ACCOUNT}
aws s3 mb s3://${CODE}
aws cloudformation package --template-file code/aws_tour/template.yaml --s3-bucket ${CODE} \
  --output-template-file packed.yaml

# The plan. The command prints a second command that shows it
aws cloudformation deploy --stack-name aws-tour --template-file packed.yaml \
  --capabilities CAPABILITY_IAM --parameter-overrides Email=you@example.com --no-execute-changeset
```

In the plan, every line must be an *Add*. `CAPABILITY_IAM` means "yes, this creates roles". Then run the last command again without `--no-execute-changeset`, and confirm the mail about the alarms.

(In Europe, change the prefix `us` *and* the list of regions in the template.)

```bash
out() { aws cloudformation describe-stacks --stack-name aws-tour \
  --query "Stacks[0].Outputs[?OutputKey=='$1'].OutputValue" --output text; }
export BUCKET=$(out Bucket) TABLE=$(out Table) PIPELINE=$(out Pipeline) LOGS=$(out ScoreLogs)

aws s3 cp data/in/tickets.jsonl s3://${BUCKET}/in/tickets.jsonl
sleep 60
aws stepfunctions list-executions --state-machine-arn ${PIPELINE} \
  --query 'executions[].[name,status]' --output table
aws dynamodb scan --table-name ${TABLE} > rows.json
python code/aws_tour/play.py check rows.json
```

`check` sets three labels side by side: a person's, the model's and the keywords'.

- **A ticket is missing:** the run is still busy, or stopped. Open it in the console under Step Functions. Each step shows its input, output and error.
- **`FAILED: AccessDeniedException`:** the role, the model or a company rule. Read section 3 again.
- **The model and the person agree more often than the keywords and the person:** good, but eight tickets only check the pipes. Lesson [7.5](../../07-llm-applications/beginner/05-build-the-test-first.md) builds a real test.
- **t-008 is "billing":** the text of the ticket gave an order, and the model obeyed. Lesson [8.19](../../08-ai-agents-security/intermediate/19-prompt-injection.md) is about this.

### What a thousand tickets cost

Assume 400 tokens in, 20 out, and 1.5 seconds per call in a function with 256 MB. Each ticket passes three steps.

| Part | Sum | 1,000 tickets |
|---|---|---|
| Model | $1000 \times 0.000187$ | \$0.187 |
| Workflow | $3000 \times 0.000025$ | \$0.075 |
| Function | $1000 \times (1.5 \times 0.25 \times 0.0000166667 + 0.0000002)$ | \$0.006 |
| Table | $1000 \times 0.000000625$ | \$0.001 |
| **Total** | | **\$0.269** |

*Steering* the work costs 40% as much as the model. For this lab the first 4,000 steps a month are free. For a million tickets, put ten tickets into one step.

### Your own model instead

Only `Score` changes. Let it call a SageMaker AI endpoint, or let the workflow start your container on Fargate and wait. The rest stays.

## 7. Logs and alarms

The functions write JSON logs, so each field can be asked for by its name. The language is **Logs Insights**. Read it from top to bottom:

```bash
ask() {
  local ID=$(aws logs start-query --log-group-name ${LOGS} \
    --start-time $(( $(date +%s) - 3600 )) --end-time $(date +%s) \
    --query-string "$1" --query queryId --output text)
  sleep 5; aws logs get-query-results --query-id ${ID} --query 'results[*][*].value' --output json
}

ask 'filter message = "model called"
     | stats count(*) as calls, sum(tokens_in) as t_in, sum(tokens_out) as t_out, pct(model_ms, 95) as p95 by bin(5m)'

ask 'filter level = "ERROR" | stats count(*) as errors by errorType'
```

The first gives, for each five minutes, the calls, the tokens and the time that 95% of the calls stay under. Tokens times price is the cost of the model, today and not tomorrow. The second says *what* goes wrong. A query costs \$0.005 per GB that it reads, so keep the time window short.

By default, Bedrock [does not log](https://docs.aws.amazon.com/bedrock/latest/userguide/model-invocation-logging.html) prompts and answers. Before you turn that on, decide who may read these private texts.

### Two alarms, because one is blind

Send the bad file:

```bash
aws s3 cp data/in/bad.jsonl s3://${BUCKET}/in/bad.jsonl
```

After some minutes a mail should come from the alarm `FileFailed`. It watches `ExecutionsFailed`.

Now remember `--refuse 99`. Every ticket failed, and the run was called a success, because each failure was *caught* and written down. The first alarm would sleep through that. So the second one, `ScoringFails`, counts the errors of the scoring function: 5 or more in five minutes. **When you catch an error, you must also count it.**

To repair failed tickets, upload the same file again. The condition lets the workflow replace failed rows only.

## 8. What only AWS has

**Trainium and Inferentia.** These are AWS's own chips. You rent them as [`trn` and `inf` machines](https://docs.aws.amazon.com/ec2/latest/instancetypes/ac.html). [Trainium](https://aws.amazon.com/ai/machine-learning/trainium/) is now offered for training *and* for answering, up to Trainium3. The newest Inferentia machines are still `inf2`. Your code needs AWS's Neuron software, and CUDA code does not run. Lesson [9.9](../beginner/09-renting-machines.md) works out when a move pays back. Run one real job first, and compare the cost *per job*.

**EFA** (Elastic Fabric Adapter) is a network card for training on many machines. It lets the machines exchange gradients [without the normal network path](https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/efa.html) through the operating system. One rule decides your design: EFA traffic cannot cross zones. So all machines of one training must be in one zone, and you need the capacity *there* ([9.22](../intermediate/22-batch-and-training.md)).

**API Gateway** puts a web address before your functions ([9.16](../intermediate/16-queues-and-functions.md)). The cheap HTTP API (\$1 per million requests) ends after 30 seconds. The REST API (\$3.50) can [stream](https://docs.aws.amazon.com/apigateway/latest/developerguide/response-transfer-mode.html) the answer for up to 15 minutes. So a chat that shows words as they come needs the REST type.

## 9. Where it breaks

**The right command in the wrong place.** You look for a table, and it is "gone". It is in another region or another account. Run `aws sts get-caller-identity` for the account. For the region, look at `echo $AWS_REGION` first: it wins over the region in the profile.

**A new prompt with the old version name.** You improve the rules and upload the old file. Every row says "already there". You paid for all calls, and nothing changed. Change `ScorerVersion` with each new prompt or model.

**A timeout is not a failure.** Our workflow stops after 30 minutes. That counts as `ExecutionsTimedOut`, and `FileFailed` does not see it (exercise 3).

**A stack that will not go.** CloudFormation cannot delete a bucket with files in it. Empty it first, as below. If a deletion fails, read the reason in the stack's events.

### Delete everything

```bash
aws s3 rm s3://${BUCKET} --recursive
aws cloudformation delete-stack --stack-name aws-tour
aws cloudformation wait stack-delete-complete --stack-name aws-tour
aws s3 rm s3://${CODE} --recursive
aws s3api delete-bucket --bucket ${CODE}
aws budgets delete-budget --account-id ${ACCOUNT} --budget-name aws-tour   # or keep it
rm -rf data rows.json packed.yaml

# All five must come back empty
aws cloudformation list-stacks --query "StackSummaries[?StackName=='aws-tour' && StackStatus!='DELETE_COMPLETE'].StackStatus"
aws s3api list-buckets --query "Buckets[?starts_with(Name,'aws-tour')].Name"
aws dynamodb list-tables --query "TableNames[?starts_with(@,'aws-tour')]"
aws logs describe-log-groups --query "logGroups[?starts_with(logGroupName,'aws-tour')].logGroupName"
aws lambda list-functions --query "Functions[?starts_with(FunctionName,'aws-tour')].FunctionName"
```

The listings see one region only.

## Exercises

**1. Quota.** Your quota is 60,000 tokens per minute. A request has 1,000 tokens in, and `maxTokens` is 2,000. The model really writes 200. How many requests can be open at once? And with `maxTokens` at 250? (Answer: $60{,}000 / 3{,}000 = 20$, and $60{,}000 / 1{,}250 = 48$.)

**2. Choose a store.** (a) A web page shows one customer's latest score, 500 times a second. (b) An analyst asks twice a month for the average per country. (c) Ten million text pieces are searched by meaning, 40 times a day. (Answer: (a) DynamoDB, one key. (b) Athena on Parquet files, nothing runs in between. (c) S3 Vectors: many vectors, few questions.)

**3. The blind alarm.** Add an alarm for runs that time out. How do you test it? (Answer: copy `FileFailed` and set the metric to `ExecutionsTimedOut`. For the test, set `TimeoutSeconds` in the workflow to 1, deploy, upload a file, and set it back.)

**4. Harder: ten in one step.** Change `score` so that it takes ten tickets and answers with ten labels. What does the workflow line cost now for 1,000 tickets, if you save ten rows in one step, and what new error must you check? (Answer: 100 groups with 3 steps are 300 steps, \$0.0075 in place of \$0.075. The model can skip a ticket or mix two up. So send each ticket's number, demand it back, and refuse an answer in which the set of numbers differs. One bad answer now spoils ten tickets.)

## Check yourself

<details>
<summary>The role may use the inference profile, and the call still ends in AccessDenied. Why?</summary>

The request also touches the model itself, in each region behind the profile, and the project.
</details>

<details>
<summary>All runs are green. Does that mean that all tickets have a label?</summary>

No. Caught errors do not fail the run. Count the rows with `outcome = failed`, and the errors of the function.
</details>

## Summary

- Keep accounts and profiles apart, sign in with credentials that expire, and set a budget before the first resource.
- Bedrock is called with a role. A model behind an inference profile needs rights on both, and `maxTokens` uses up quota.
- Choose a store by the question you will ask it: key, join, scan or similarity.
- SageMaker Pipelines makes models. Step Functions joins services. Decide for each error whether waiting helps.
- A caught error is a silent error, unless something counts it.

**Next: [9.34 Azure for ML, Start to Finish](34-azure-for-ml.md).** That lesson builds the same system on Azure. If AWS is your cloud, skip it and go on to lesson [9.36](36-sharing-a-cluster.md), where several teams share one cluster.

## Further reading

- [Transforming data with JSONata in Step Functions](https://docs.aws.amazon.com/step-functions/latest/dg/transforming-data.html). The language between `{%` and `%}`.
- [Handling errors in Step Functions](https://docs.aws.amazon.com/step-functions/latest/dg/concepts-error-handling.html). All error names.
