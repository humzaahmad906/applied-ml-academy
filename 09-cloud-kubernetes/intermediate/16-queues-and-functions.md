# 9.16 Queues, Events and Functions

A customer buys one thing and is billed twice. Two workers each took "charge order 7" from the queue, and each did its job correctly.

The queue promised to deliver every message **at least once**, and it did. So a program that reads from a queue must give the same result for one delivery or five. This lesson shows how to write one.

By the end you will be able to:

- explain why a message can arrive twice, and work out when it will
- choose the hidden time, the number of retries and the number of workers
- write a consumer for which a second delivery changes nothing
- connect a bucket, a queue and a function, and find a message that keeps failing

**You need:** [9.10 Who may do what](../beginner/10-identity.md) for roles, and basic Python and SQL (a unique key and a transaction: lesson [3.6](../../03-data-engineering/beginner/06-writing-and-transactions.md)). **Time:** about 3 hours with the labs.

Cloud facts and prices were checked on the linked pages on 23 December 2026.

## 1. Why put a queue in the middle?

If a web shop calls the billing program directly, a dead billing program loses the order. A **queue** is a list that lives outside both. The shop writes a message and is finished. Workers take messages at their own speed, and a burst only makes the list longer.

You pay with a delay, and with a new question: when may the queue forget a message?

- **When it hands it out.** If the worker then dies, the message is gone. This is *at most once*.
- **When the worker says "done".** If the worker dies before that, the message is handed out again. This is *at least once*.

There is no third way. The work and the "done" are two steps, and a crash can always fall between them. The queue can only choose between "maybe never" and "maybe twice". Twice is almost always better, because you can make it harmless.

## 2. The hidden time

A queue does not remove a message when a worker receives it. It **hides** it for a while. AWS calls this the *visibility timeout*. The worker gets a **receipt** with the message. If it sends the receipt back in time, the message is deleted. If not, the message becomes visible again, and another worker gets it with a new receipt.

So a crash repairs itself. But a *slow* worker looks exactly like a dead one.

### Work it out

The work takes 90 seconds, the hidden time is 60, and several workers are free.

| Time | What happens |
|---|---|
| 0 | A receives order 7, receipt r1 |
| 60 | The hidden time is over. B receives order 7, receipt r2 |
| 90 | A finishes and charges the customer. Its receipt r1 is out of date, so the message stays |
| 120 | The hidden time is over again. C receives order 7, receipt r3 |
| 150 | B finishes and charges the customer a second time. r2 is out of date too |

![Worker A is still working when the message becomes visible, so worker B starts the same work](../images/visibility.svg)

It gets worse if the queue gives up after three deliveries. At 180 a fourth would be due, so it puts the message aside as "failed". At 210 C charges the customer for the third time. The result is three charges and a message in the list of failures, although every attempt succeeded.

There are two repairs:

1. **Make the hidden time longer than the slowest work**, not the average work. But after a real crash, nobody touches the message until then.
2. **Extend it while you work.** Set a short hidden time, and let the worker say "still here" at regular moments. This is a **heartbeat**. A crash is noticed quickly, and slow work stays hidden, on the AWS queue SQS for up to [12 hours](https://docs.aws.amazon.com/AWSSimpleQueueService/latest/SQSDeveloperGuide/sqs-visibility-timeout.html).

Neither repair removes duplicates completely. A worker can still crash between the charge and the delete. And SQS keeps copies on several servers, so a deleted message [can come back](https://docs.aws.amazon.com/AWSSimpleQueueService/latest/SQSDeveloperGuide/standard-queues-at-least-once-delivery.html) if one of them was away. The real protection is in the consumer.

## 3. Build the queue

The idea fits in a few lines. From [`code/queue_lab.py`](../code/queue_lab.py):

```python
def receive(self, now):
    for message in list(self.messages):
        if message["hidden_until"] > now:
            continue
        if message["receives"] >= self.max_receives:
            self.messages.remove(message)
            self.dead.append(message["body"])
            continue
        self.issued += 1
        message["receives"] += 1
        message["receipt"] = f"r{self.issued}"
        message["hidden_until"] = now + self.visibility
        return message["receipt"], message["body"]
    return None
```

Time is an argument, so we can test "60 seconds later" without waiting. The counter counts deliveries, not errors: the queue never learns why a message came back.

Each delivery makes a new receipt, and our `delete` returns `False` for an old one. The real SQS is less helpful: [the request succeeds](https://docs.aws.amazon.com/AWSSimpleQueueService/latest/APIReference/API_DeleteMessage.html), but the message might not be deleted. So a hidden time that is too short stays unnoticed, unless you measure how long the work takes.

## 4. Make the second delivery harmless

An operation is **idempotent** if doing it twice has the same effect as doing it once. "Set the light to on" is idempotent. "Press the switch" is not.

### The fix that does not work

Everybody writes this first:

```python
if order_id not in done:      # 1. look
    charge(order_id)          # 2. do
    done.add(order_id)        # 3. remember
```

Two workers can both pass line 1 before either reaches line 3. And a crash between 2 and 3 forgets a charge that happened. Swapping 2 and 3 does not help: then a crash between them remembers a charge that never happened.

*Do* and *remember* must be **one step that happens completely or not at all**. Four ways to get that:

**1. Write the result under a name that follows from the input.** The result for `in/a.jsonl` always goes to `out/a.jsonl`. A second run replaces the file with the same content. Prefer this when you can. It fits most scoring jobs.

**2. Let the database refuse.** Take a key from the message, and make it unique:

```python
db.execute("CREATE TABLE charges (order_id TEXT PRIMARY KEY)")
...
db.execute("INSERT INTO charges VALUES (?) ON CONFLICT DO NOTHING", (order_id,))
```

The row *is* the charge and also the memory of it. If two workers insert at the same moment, one wins.

**3. Write only if nothing is there.** Many object stores can refuse to replace an object. [Project 9.18](18-project-batch-scoring.md) uses this.

**4. Pass the key on.** If another company makes the charge, send the key with the request, and let them refuse. Stripe, for example, returns the saved answer for a repeated [idempotency key](https://docs.stripe.com/api/idempotent_requests). Its older API forgets keys once they are at least 24 hours old.

**Which key?** One that names the *work*, such as the order number, or order and month for a monthly payment. Not the queue's message id: if the shop sends an order twice, those are two ids, and both would pass.

## 5. When the work keeps failing

### Wait longer each time

If a database is down, 50 workers that try again at once can keep it down. Lesson 1.29 (Calling an API that fails) builds the standard answer: a growing limit, and a random wait below it.

With a queue, the worker does not sleep. It sets the *hidden time* of the failed message and takes another one. With a base of 10 seconds, the limits are 10, 20, 40 and 80 seconds, together 150. The random wait is half of that on average, so four failures wait about 75 seconds. If your database needs five minutes to come back, that is not enough.

### Then put it aside

A message that can never work, such as an invalid file, is a **poison message**. After a set number of deliveries the queue moves it to a second queue, the **dead-letter queue**, where a person can read it. Three rules make it useful:

- **Watch its length.** On AWS, alarm on `ApproximateNumberOfMessagesVisible`. The metric for *sent* messages [does not count](https://docs.aws.amazon.com/AWSSimpleQueueService/latest/SQSDeveloperGuide/sqs-available-cloudwatch-metrics.html) the ones that were moved automatically.
- **Keep it longer than the main queue.** In a standard SQS queue the age counts [from the first send](https://docs.aws.amazon.com/AWSSimpleQueueService/latest/SQSDeveloperGuide/sqs-dead-letter-queues.html). If both queues keep messages for 4 days, and one fails after 3, you have one day to find it.
- **Fix, then send back.** Some of these messages may have succeeded, as in section 2, so this needs an idempotent consumer.

### One bad message in a batch

Say a function gets 10 messages in one call, and one is poison. If the function simply fails, all 10 come back. With 3 deliveries that is 30 runs, and then all 10 land in the dead-letter queue, 9 of them healthy. If it reports only the failed one, there are $9 + 3 = 12$ runs and one dead message. On AWS this is called `ReportBatchItemFailures`, and you must ask for it.

## 6. How many workers?

1,200 messages are waiting. Each takes 30 seconds, and you have 10 workers. Together they finish $10/30 = 0.333$ messages per second:

$$
\frac{1200}{0.333} = 3600 \text{ s} = 1 \text{ hour}
$$

But new messages keep coming, 0.2 per second. Only the difference works on the backlog:

$$
\frac{1200}{0.333 - 0.2} = 9000 \text{ s} = 2.5 \text{ hours}
$$

With 0.34 new messages per second, the queue never gets empty. The function `drain_seconds` does this sum. Two things follow:

- **Near the limit, small changes are large.** With 12 workers, 20% more, the part left for the backlog goes from 0.133 to 0.2, and the time falls to 6,000 seconds.
- **The length alone tells you little.** 1,200 messages of 10 milliseconds are nothing. Watch the **age of the oldest message**.

Lesson [9.21](21-autoscaling.md) turns this sum into automatic scaling.

## 7. Queue, topic or log?

| | Queue | Topic | Log |
|---|---|---|---|
| Who gets a message? | one worker | every subscriber gets a copy | every group reads at its own place |
| After reading | deleted | deleted, per subscriber | stays until its time is over |

- **Is it a task or a fact?** "Score this file" is a task: use a queue. "A file has arrived" is a fact for several programs: use a topic, with a queue behind it for each program.
- **Will you read it again?** To recompute last week you need a log. Lesson 3.38 (Windows, late events and state) works with streams.

"Exactly once" on a product page always has a border. An SQS FIFO queue drops a second *send* of the same message within [5 minutes](https://docs.aws.amazon.com/AWSSimpleQueueService/latest/SQSDeveloperGuide/FIFO-queues-exactly-once-processing.html). Google's Pub/Sub offers exactly-once delivery [within one region](https://docs.cloud.google.com/pubsub/docs/exactly-once-delivery). Neither knows whether your worker charged the customer before it crashed.

## 8. Functions

A **function** service runs your code when something happens. The platform starts copies, feeds them events and stops them. With a queue, it also does the receiving, hiding and deleting.

You pay for runs, and for memory times seconds. Lesson [9.28](../advanced/28-cloud-bills.md) shows when a machine becomes cheaper.

**Cold starts.** When no free copy exists, the platform must start one and load your code and model. Say that takes 4 seconds and the work 0.2. If 100 requests arrive at once after a quiet hour, the platform may start 100 copies, and *each* of the 100 users waits 4.2 seconds. Behind a queue nobody notices. Load the model outside the handler, so that a warm copy keeps it.

**Limits.** Look them up before you design. Many guides still give 15 minutes for AWS Lambda, and the [current page](https://docs.aws.amazon.com/lambda/latest/dg/gettingstarted-limits.html) says 30. For longer work, use a container job.

### A front door: the API gateway

A bucket or a queue can start a function. For callers on the internet you need a web address, and somebody at the door. An **API gateway** checks the login, refuses callers who send too much, and passes each path (`/score`, `/status`) to the right function or service.

How does "too much" work? Often as a **token bucket**. Say the bucket holds 20 tokens, and 10 new ones arrive per second. Each request takes one. If 50 requests come at once, 20 pass and 30 get status 429. One second later there is room for 10 more. AWS calls these numbers [targets, not hard limits](https://docs.aws.amazon.com/apigateway/latest/developerguide/http-api-throttling.html), so they do not cap your bill.

Two limits matter for models. AWS's HTTP API waits [at most 30 seconds, and takes at most 10 MB](https://docs.aws.amazon.com/apigateway/latest/developerguide/http-api-quotas.html). If scoring takes 50 seconds, the caller gets an error while your function still works and bills. So answer at once with status 202 and a job number, put the work in a queue, and offer `/status`.

And an API key is not a login. It says which customer is calling, for counting. AWS says [not to use it for access](https://docs.aws.amazon.com/apigateway/latest/developerguide/api-gateway-api-usage-plans.html). Use tokens or roles.

### Several steps that remember

One function reads a scan (40 seconds), the next scores it (60), a third writes the row (2). The database is away, and the third step fails. If all three are one function, a retry costs 102 seconds again. If each step's result is saved, it costs 2.

A **workflow service** does this saving. You write the steps, it calls them in order, stores each result, waits and tries again. On AWS it is Step Functions. One step looks like this:

```json
"Save": {"Type": "Task", "Resource": "arn:aws:states:::lambda:invoke",
  "Parameters": {"FunctionName": "save-row", "Payload.$": "$"},
  "Retry": [{"ErrorEquals": ["States.ALL"], "IntervalSeconds": 10, "MaxAttempts": 3, "BackoffRate": 2}],
  "Catch": [{"ErrorEquals": ["States.ALL"], "Next": "PutAside"}],
  "End": true}
```

It waits 10, 20 and 40 seconds between tries, then goes to `PutAside`, the dead-letter idea again. A workflow can also wait days for a person to approve something, while no function runs.

Azure's **Durable Functions** and AWS's [durable functions for Lambda](https://docs.aws.amazon.com/lambda/latest/dg/durable-functions.html) let you write the steps as normal code. After a stop, that code runs again *from the top*, and finished steps return their saved result. So the code between the steps must [do the same each time](https://learn.microsoft.com/en-us/azure/durable-task/common/durable-task-code-constraints): no clock and no random number there.

A step can still run twice, if it crashes after its work and before the save. Section 4 stays true. And steps cost money: \$0.000025 [for each](https://aws.amazon.com/step-functions/pricing/) in Virginia. A million files with 5 steps are $5{,}000{,}000 \times 0.000025 = 125$ dollars. For one step, a queue is enough. Lessons [9.33](../advanced/33-aws-for-ml.md), [9.34](../advanced/34-azure-for-ml.md) and [9.35](../advanced/35-google-cloud-for-ml.md) build such pipelines.

## 9. The same idea, three names

| | AWS | Azure | Google Cloud |
|---|---|---|---|
| Queue | SQS | Service Bus queue | Pub/Sub, one subscription |
| Topic | SNS, EventBridge | Service Bus topic, Event Grid | Pub/Sub topic |
| Log | Kinesis, managed Kafka | Event Hubs | managed Kafka |
| Hidden time | 30 s by default, up to 12 h | [1 minute, at most 5](https://learn.microsoft.com/en-us/azure/service-bus-messaging/message-transfers-locks-settlement), renewable | [10 s, at most 600](https://docs.cloud.google.com/pubsub/docs/subscription-properties), can be extended |
| Deliveries before the dead letter | [10 by default](https://docs.aws.amazon.com/AWSSimpleQueueService/latest/APIReference/API_SetQueueAttributes.html), once you connect a second queue | [10 by default](https://learn.microsoft.com/en-us/azure/service-bus-messaging/service-bus-dead-letter-queues), always on | [5 to 100](https://docs.cloud.google.com/pubsub/docs/dead-letter-topics), approximate, once you connect a topic |
| Function, longest run | Lambda, 30 minutes | Functions, [no fixed limit on Flex Consumption](https://learn.microsoft.com/en-us/azure/azure-functions/functions-scale) | Cloud Run functions, [60 minutes for HTTP, 10 for Pub/Sub events](https://docs.cloud.google.com/run/docs/configuring/request-timeout) |
| Front door | API Gateway | [API Management](https://learn.microsoft.com/en-us/azure/api-management/api-management-key-concepts) | [API Gateway](https://docs.cloud.google.com/api-gateway/docs/about-api-gateway) |
| Several steps | Step Functions, durable functions | [Durable Functions](https://learn.microsoft.com/en-us/azure/durable-task/durable-functions/durable-functions-overview) | [Workflows](https://docs.cloud.google.com/workflows/docs/overview) |

### Where they truly differ

**Pub/Sub is a topic first.** You publish to a topic, and each *subscription* gets its own copy and its own acknowledgments. On AWS you build this from two services: a topic, with a queue behind it for each reader.

**Azure splits tasks from streams.** Service Bus hands out single messages with a lock, a delete and a dead-letter queue. Event Hubs is a log: readers keep an offset, and nobody deletes one message.

## 10. Lab 1: crash the workers

> Run it yourself: `python code/queue_lab.py --lab`

The script simulates 200 orders, 5 workers and 20 to 40 seconds of work, with a fixed seed. It compares a naive consumer (the baseline) with an idempotent one in five settings: calm; workers that die after 10% of the charges; a hidden time of 25 seconds; one of 15; and 15 with a heartbeat every 5.

Predict "charged more" and "dead" for each setting, then read:

- **`never charged` must be 0 everywhere.**
- **`charged more`** is the damage. The naive consumer can be clean only where nothing crashes and nothing is late. The idempotent one must be clean everywhere.
- **`deliveries` above 200** is wasted work. The idempotent consumer does *not* reduce it. To reduce it, fix the hidden time.
- **`dead` above 0 while every order is charged** is the case from section 2: successful work in the list of failures.
- **The heartbeat row equals the calm row:** it did its job. It cannot help against crashes.

## 11. Lab 2: bucket, queue, function (AWS)

> **No cloud account?** Lab 1 is the important one, and it needs none. Read this one with one question: which line makes a second delivery harmless? Nothing later needs what it builds.

### What this can cost

- **While idle:** Lambda keeps asking the queue for messages. For example, 5 pollers that ask every 20 seconds make $5 \times 3 \times 43{,}200 = 648{,}000$ requests in 30 days, or \$0.26 at \$0.40 per million. The first million each month [is free](https://aws.amazon.com/sqs/pricing/).
- **Forgotten for 30 days:** less than one dollar, with the few files, runs and log lines. The real danger is a loop (section 12), so do not change the prefixes.

Set the budget alert from [9.10](../beginner/10-identity.md) first. The commands assume `us-east-1` and an administrator identity of your own.

### Set up

```bash
export AWS_REGION=us-east-1
export ACCOUNT=$(aws sts get-caller-identity --query Account --output text)
export BUCKET=queue-lab-${ACCOUNT}
export QUEUE_ARN=arn:aws:sqs:us-east-1:${ACCOUNT}:lab-work
export DEAD_ARN=arn:aws:sqs:us-east-1:${ACCOUNT}:lab-dead

aws s3api create-bucket --bucket $BUCKET
aws sqs create-queue --queue-name lab-dead --attributes MessageRetentionPeriod=1209600

cat > queue.json <<EOF
{"VisibilityTimeout": "60",
 "RedrivePolicy": "{\"deadLetterTargetArn\":\"$DEAD_ARN\",\"maxReceiveCount\":\"3\"}",
 "Policy": "{\"Version\":\"2012-10-17\",\"Statement\":[{\"Effect\":\"Allow\",\"Principal\":{\"Service\":\"s3.amazonaws.com\"},\"Action\":\"sqs:SendMessage\",\"Resource\":\"$QUEUE_ARN\",\"Condition\":{\"ArnLike\":{\"aws:SourceArn\":\"arn:aws:s3:::$BUCKET\"},\"StringEquals\":{\"aws:SourceAccount\":\"$ACCOUNT\"}}}]}"}
EOF
aws sqs create-queue --queue-name lab-work --attributes file://queue.json
export QUEUE_URL=$(aws sqs get-queue-url --queue-name lab-work --query QueueUrl --output text)
export DEAD_URL=$(aws sqs get-queue-url --queue-name lab-dead --query QueueUrl --output text)
```

The policy lets S3 send to the queue, for this bucket only. Save the function as `handler.py`:

```python
import json, logging, os, urllib.parse
import boto3

s3 = boto3.client("s3")          # outside the handler: a warm copy keeps it

def add_up(item, run_id):
    bucket = item["s3"]["bucket"]["name"]
    key = urllib.parse.unquote_plus(item["s3"]["object"]["key"])
    text = s3.get_object(Bucket=bucket, Key=key)["Body"].read().decode()
    total = sum(json.loads(line)["amount"] for line in text.splitlines())
    name = os.path.basename(key)
    if os.environ.get("NAIVE"):
        name = f"{run_id}-{name}"
    s3.put_object(Bucket=bucket, Key=f"out/{name}", Body=json.dumps({"total": total}))

def handler(event, context):
    failed = []
    for message in event["Records"]:
        try:
            for item in json.loads(message["body"]).get("Records", []):
                add_up(item, context.aws_request_id)
        except Exception:        # any failure: log it, and give back only this message
            logging.exception("message %s failed", message["messageId"])
            failed.append({"itemIdentifier": message["messageId"]})
    return {"batchItemFailures": failed}
```

S3 sends a [test message](https://docs.aws.amazon.com/AmazonS3/latest/userguide/how-to-enable-disable-notification-intro.html) without records when you connect it, so we use `.get("Records", [])`. It also sends names [URL encoded](https://docs.aws.amazon.com/AmazonS3/latest/userguide/notification-content-structure.html): without `unquote_plus`, only names with a space or a special sign fail.

```bash
cat > trust.json <<EOF
{"Version":"2012-10-17","Statement":[{"Effect":"Allow",
 "Principal":{"Service":"lambda.amazonaws.com"},"Action":"sts:AssumeRole"}]}
EOF
cat > files.json <<EOF
{"Version":"2012-10-17","Statement":[
 {"Effect":"Allow","Action":"s3:GetObject","Resource":"arn:aws:s3:::$BUCKET/in/*"},
 {"Effect":"Allow","Action":"s3:PutObject","Resource":"arn:aws:s3:::$BUCKET/out/*"}]}
EOF
aws iam create-role --role-name queue-lab --assume-role-policy-document file://trust.json
aws iam put-role-policy --role-name queue-lab --policy-name files --policy-document file://files.json
aws iam attach-role-policy --role-name queue-lab \
  --policy-arn arn:aws:iam::aws:policy/service-role/AWSLambdaSQSQueueExecutionRole
sleep 15     # a new role needs a moment

python3 -m zipfile -c handler.zip handler.py
aws lambda create-function --function-name queue-lab --runtime python3.14 \
  --handler handler.handler --zip-file fileb://handler.zip --timeout 10 --memory-size 256 \
  --role arn:aws:iam::${ACCOUNT}:role/queue-lab
aws lambda wait function-active-v2 --function-name queue-lab
aws lambda create-event-source-mapping --function-name queue-lab \
  --event-source-arn $QUEUE_ARN --batch-size 10 \
  --function-response-types ReportBatchItemFailures

cat > notify.json <<EOF
{"QueueConfigurations":[{"QueueArn":"$QUEUE_ARN","Events":["s3:ObjectCreated:*"],
 "Filter":{"Key":{"FilterRules":[{"Name":"prefix","Value":"in/"}]}}}]}
EOF
aws s3api put-bucket-notification-configuration --bucket $BUCKET \
  --notification-configuration file://notify.json
```

The function may run for 10 seconds, and the message is hidden for 60. AWS advises [six times](https://docs.aws.amazon.com/lambda/latest/dg/services-sqs-configure.html) the function's timeout. It also advises at least 5 deliveries. We use 3 to save time.

### Deliver the same message three times

```bash
printf '{"amount": 5}\n{"amount": 7}\n' | aws s3 cp - s3://$BUCKET/in/good.jsonl
sleep 30; aws s3 ls s3://$BUCKET/out/

BODY="{\"Records\":[{\"s3\":{\"bucket\":{\"name\":\"$BUCKET\"},\"object\":{\"key\":\"in/good.jsonl\"}}}]}"
for i in 1 2 3; do aws sqs send-message --queue-url $QUEUE_URL --message-body "$BODY"; done
sleep 30; aws s3 ls s3://$BUCKET/out/
```

Then switch to the naive version, the baseline, and send the three messages again:

```bash
aws lambda update-function-configuration --function-name queue-lab --environment "Variables={NAIVE=1}"
```

Idempotent means one file in `out/`, whatever you send. If the naive version adds fewer files than messages, several messages came in one batch and share one run id.

### Send poison and find it

```bash
echo 'this is not JSON' | aws s3 cp - s3://$BUCKET/in/bad.jsonl
```

It is delivered three times, about a minute apart. After four or five minutes:

```bash
aws sqs receive-message --queue-url $DEAD_URL --wait-time-seconds 10 --query 'Messages[].Body'
aws logs filter-log-events --log-group-name /aws/lambda/queue-lab \
  --filter-pattern JSONDecodeError --query 'events[].message'
```

You should find the message in one place and a JSON error in the other. The message tells you *which* file, the log tells you *why*.

To repair it, upload a good file under the same name, wait half a minute until the message is visible again, then run `aws sqs start-message-move-task --source-arn $DEAD_ARN`. The file is now added up twice, once for the upload and once for the old message.

### Delete everything

```bash
for id in $(aws lambda list-event-source-mappings --function-name queue-lab \
            --query 'EventSourceMappings[].UUID' --output text); do
  aws lambda delete-event-source-mapping --uuid $id
done
aws lambda delete-function --function-name queue-lab
aws s3 rm s3://$BUCKET --recursive
aws s3api delete-bucket --bucket $BUCKET
aws sqs delete-queue --queue-url $QUEUE_URL
aws sqs delete-queue --queue-url $DEAD_URL
aws iam delete-role-policy --role-name queue-lab --policy-name files
aws iam detach-role-policy --role-name queue-lab \
  --policy-arn arn:aws:iam::aws:policy/service-role/AWSLambdaSQSQueueExecutionRole
aws iam delete-role --role-name queue-lab
aws logs delete-log-group --log-group-name /aws/lambda/queue-lab
rm -f queue.json trust.json files.json notify.json handler.py handler.zip

aws sqs list-queues --queue-name-prefix lab-
aws lambda list-functions --query "Functions[?FunctionName=='queue-lab'].FunctionName"
aws s3api list-buckets --query "Buckets[?Name=='$BUCKET'].Name"
aws iam list-roles --query "Roles[?RoleName=='queue-lab'].RoleName"
```

All four must come back empty. A queue can need a minute.

### The same in the other two

**Azure.** The path is Blob Storage, Event Grid, a Service Bus queue, then a function with a Service Bus trigger:

```bash
az servicebus queue create --name work --namespace-name $NAMESPACE --resource-group rg-lab \
  --lock-duration PT1M --max-delivery-count 3
az eventgrid event-subscription create --name new-files --source-resource-id $STORAGE_ID \
  --included-event-types Microsoft.Storage.BlobCreated \
  --subject-begins-with /blobServices/default/containers/incoming/ \
  --endpoint-type servicebusqueue --endpoint $QUEUE_ID
```

The container is called `incoming` and not `in`, because Azure container names need [at least 3 characters](https://learn.microsoft.com/en-us/rest/api/storageservices/naming-and-referencing-containers--blobs--and-metadata).

*The trap:* the lock lasts 5 minutes at most. Longer work must renew it, and a renewal can fail.

**Google Cloud.** The bucket publishes to a topic, and the subscription holds the settings:

```bash
gcloud pubsub topics create work dead
gcloud pubsub subscriptions create dead-reader --topic=dead
gcloud pubsub subscriptions create work-sub --topic=work --ack-deadline=60 \
  --dead-letter-topic=dead --max-delivery-attempts=5
gcloud storage buckets notifications create gs://$BUCKET --topic=work \
  --event-types=OBJECT_FINALIZE --object-prefix=in/
```

*The trap:* a topic without a subscription keeps nothing. Without `dead-reader`, dead messages [are lost](https://docs.cloud.google.com/pubsub/docs/dead-letter-topics). The Pub/Sub service agent also needs the right to publish to `dead` and to read from `work-sub`.

Delete with `az group delete --name rg-lab`. On Google Cloud delete the subscriptions, the topics and the bucket.

## 12. Where it breaks

**1. A function that feeds itself.** The function writes its result into the folder that starts it. Each result starts the next run. If each run writes *two* files, 20 rounds later you have $2^{20}$, about a million, new files. Write to another bucket, or trigger only on a prefix that you never write to. AWS [stops some loops](https://docs.aws.amazon.com/lambda/latest/dg/invocation-recursion.html) after about 16 rounds, but only through certain services.

**2. Old news arrives last.** "Price is 12" may arrive after the newer "price is 15". Send a version number and ignore lower ones.

**3. A large thing in a small message.** SQS takes at most [1 MiB](https://docs.aws.amazon.com/AWSSimpleQueueService/latest/SQSDeveloperGuide/quotas-messages.html). Put the file in a bucket and its name in the message.

## Exercises

**1. By hand.** The work takes 200 seconds, the hidden time is 90, the queue gives up after 4 deliveries, and many workers are free. When does each worker start? How often does a naive consumer charge? Where does the message end?

*Answer: at 0, 90, 180 and 270. Every worker finishes and charges, so 4 times. The first finishes at 200, after the third delivery at 180, so its receipt is too old, and the same happens to the others. At 360 the message goes to the dead-letter queue.*

**2. By hand.** 3,000 messages wait, each takes 45 seconds, and 0.5 new ones arrive per second. How many workers empty the queue in 30 minutes?

*Answer: 98. The backlog needs 3,000 / 1,800 = 1.667 per second. With 0.5 for the new ones that is 2.167. Times 45 seconds is 97.5 workers.*

**3. Order of steps.** A worker saves a prediction in a database, sends an email, then deletes the message. What does a crash at each point do? Improve it.

*A crash after the save is harmless with a unique key. A crash after the email sends a second one. Write "email to send" in the same transaction as the prediction, and let one separate program send these rows, with a key if the email service accepts one.*

## Check yourself

<details>
<summary>The dead-letter queue has 40 messages. Did 40 pieces of work fail?</summary>

Not necessarily. If the hidden time is shorter than the work, successful work lands there too. Check the results first.
</details>

## Summary

- Messages arrive at least once. A slow worker looks like a dead one.
- Make the effect and its memory one step: a fixed output name, a unique key, a conditional write, or a key passed on.
- Give up after a counted number of deliveries, and watch the dead-letter queue.
- Never let a function write where its own trigger looks.

**Next: [9.17 From Commit to Production](17-from-commit-to-production.md).** You can now build a system from many small parts, and each change to it is typed by hand. Next, a change travels from a commit to production by itself, and stops when it should.

## Further reading

- [Lambda with SQS: handling errors](https://docs.aws.amazon.com/lambda/latest/dg/services-sqs-errorhandling.html).
- [Choosing between Event Grid, Event Hubs and Service Bus](https://learn.microsoft.com/en-us/azure/service-bus-messaging/compare-messaging-services).
