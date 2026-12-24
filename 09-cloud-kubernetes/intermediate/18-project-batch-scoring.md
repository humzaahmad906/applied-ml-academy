# 9.18 Project 3: Private Batch Scoring

Every night a script on one machine scores all new files. One night the ninth file is broken. The script stops there, and files 10 to 200 wait. Somebody restarts it in the morning, and it scores files 1 to 8 a second time.

In this project each file becomes a message of its own. A bad file hurts only itself, a killed worker loses nothing, and no worker has a path to the internet. You build it first in a folder on your laptop, then on AWS. At the end you compare it with the one machine, because sometimes the one machine is the better choice.

**You need:** the image from [9.8](../beginner/08-project-model-image.md), the ideas of [9.10](../beginner/10-identity.md), [9.13](13-private-networks.md) and [9.16](16-queues-and-functions.md), and Terraform from [9.11](../beginner/11-infrastructure-as-code.md). For part 1 you need only Python with `numpy`, `scikit-learn` and `pytest`. **Time:** about one day.

**What was tested and what was not.** The Python code passed its tests on toy files on a laptop. The worker image was **never built**. `main.tf` was **never applied, and not even checked with `terraform validate`**. It was written from the documentation, so expect to repair something, and read the plan before you apply it.

Cloud facts and prices were read on 23 December 2026, for Virginia.

## The task

**In:** files under `in/` in a bucket. Each line holds an `id` and 30 numbers.

**Out:** for each good file, one file under `out/<model version>/`, with one prediction per row. Bad files end in a dead-letter queue.

| Part | Job | It may |
|---|---|---|
| Bucket | holds input, model and results | send events to one queue |
| Queue | remembers which files are not done | |
| Starter role | pulls the image, writes the logs | read one image repository, write one log group |
| Worker role | scores | read `in/` and `models/`, write `out/`, take messages |
| Two alarms | start the workers, and stop them | set the number of workers |

## The pass mark

Write it down before you build:

1. Every row of every good file is scored exactly once in the output.
2. That stays true when a worker is killed and when a message arrives again.
3. A bad file reaches the dead-letter queue, and all other files finish.
4. The worker role is refused everything outside its three prefixes and its queue.
5. The slowest file takes less than half of the hidden time.
6. After the work, the number of workers returns to zero.
7. After `destroy`, the listings are empty.

## Part 1: On your laptop

The code is in [`code/project_batch/`](../code/project_batch/). The heart of `worker.py` is short:

```python
receipt, body = got
try:
    for key in keys_in(body):
        score_key(files, key, model_path, version, slow)
except Exception:       # whatever went wrong: keep the message, the queue counts the attempts
    log.exception("failed: %s", body[:500])
    return True
queue.delete(receipt)   # only after the result is safely stored
```

**The order is the design.** Store first, delete second. Walk through the places where a worker can die:

| It dies | What is left | The next worker |
|---|---|---|
| while scoring | the message, no result | does the work |
| after the write, before the delete | the message and the result | scores again, and its result is refused |
| after the delete | the result | has nothing to do |

No case loses a file. The second case works because of two rules from 9.16:

- **The name of the result follows from the input.** `in/a.jsonl` with model `v1` always becomes `out/v1/a.jsonl`.
- **The first writer wins.** On S3 the worker sends the header `If-None-Match: *`, and S3 refuses with [412 if the name exists](https://docs.aws.amazon.com/AmazonS3/latest/userguide/conditional-writes.html). In a local folder, `os.link` does the same job.

The file appears complete or not at all.

The model version is in the path for a reason. A new model writes beside the old results, so you can compare the two, and go back.

### Run it

> Run it yourself: `python -m pytest test_batch.py -v` (from `code/project_batch/`)

The tests use the `Queue` from 9.16 with a clock that moves only when the test says so. Two of them kill the worker, once before the write and once between write and delete. Another reads the worker's policy and asks `iam_lab.evaluate` for 14 decisions, 9 of which must be refusals.

As in 9.8, see the tests fail before you trust them. Delete the message *before* scoring, and "killed before the write" should fail. Let `publish` replace files, and "first writer wins" should fail. Undo both.

Then run the whole path with real files:

```bash
python files.py make data --files 20 --rows 500
mkdir -p data/models
MODEL_PATH=data/models/model.json python ../model_service/model.py
python worker.py --local data
python files.py check data
```

`make` also writes one bad file, with 3 numbers in place of 30. The log should show it failing three times and then being named as dead. `check` compares the ids of each input with the ids of its output. It lists every problem and ends with code 1 if there is one. **Baseline:** rename `bad.jsonl` so that it comes in the middle, and run `batch.py` over the files in a shell loop that stops at the first error. Count the files that are left.

## Part 2: The design on AWS

A new file under `in/` makes S3 send a message to the queue. An alarm sees a waiting message and starts the workers, which are containers on Fargate, a service that runs a container without a machine for you to manage.

### One policy, used twice

`worker_policy.json.tftpl` is a template. Terraform fills in the real names, and the test fills in toy names. So the policy you test is the policy you ship.

Two refusals deserve a look. The worker may not write to `in/`, because that would start a loop. And it may not write to `models/`, because a worker that can change the model can change every later result.

The worker also has no `s3:ListBucket`. So S3 answers 403, not 404, for a file that is missing. If you see "access denied" for a name under `in/`, check first whether the file is still there.

### No way out, and what that costs

The subnet has no NAT gateway and no route to the internet. But Fargate must pull the image, write logs, and the worker must reach the queue. A gateway endpoint for S3 is [free](https://docs.aws.amazon.com/vpc/latest/privatelink/vpc-endpoints-s3.html). It also carries the image layers, because ECR, the image registry, [keeps them in S3](https://docs.aws.amazon.com/AmazonECR/latest/userguide/vpc-endpoints.html). Four more doors are interface endpoints: `ecr.api`, `ecr.dkr`, `logs` and `sqs`. They bill [per hour and zone](https://aws.amazon.com/privatelink/pricing/), \$0.01 each.

For 30 days, which is 720 hours, in one zone:

| Way | Sum | 30 days | Per GB |
|---|---|---|---|
| Four endpoints | 4 x 720 x \$0.01 | \$28.80 | \$0.01 |
| One NAT gateway, with its public address | 720 x (\$0.045 + \$0.005) | \$36.00 | \$0.045 |

The endpoints are cheaper here, and nothing can leave through them to the open internet. But it is close. With five endpoints the two cost the same. In two zones the endpoints cost \$57.60, and one NAT gateway for both still costs \$36.00.

Now the uncomfortable part: **the workers scale to zero, and the doors do not.** This design costs \$28.80 a month even if no file ever arrives.

### From zero and back

The first alarm fires when at least one message waits, and sets the number of workers to `max_workers`. The second fires when nothing waits *and* nothing is hidden for ten minutes, and sets it to zero. If it looked only at waiting messages, it would stop workers that are busy with the last files.

**The start can be late.** SQS counts a queue as inactive after [more than six idle hours](https://docs.aws.amazon.com/AWSSimpleQueueService/latest/SQSDeveloperGuide/monitoring-using-cloudwatch.html). When it wakes up, its metrics can be delayed by up to 15 minutes. Our alarm reads those metrics. So the first file of the night may wait a quarter of an hour before any worker starts, although the message is safely there. For a nightly batch this is fine. If it is not fine for you, start the workers on a schedule just before the files come.

### Choose the hidden time

The worker has no heartbeat, so the hidden time must cover the slowest file. We use 300 seconds. The other side of this choice is the bad file. It is delivered at 0, 300 and 600 seconds, and moved aside at 900. During these 15 minutes it is hidden, so the second alarm stays quiet and the workers wait. Together with the ten quiet minutes, one bad file can keep the workers for 25 minutes. So prefer many small files and a short hidden time.

## Part 3: The lab

> **No cloud account?** Do parts 1 and 4, and read parts 2 and 3. Part 1 proves pass marks 1 to 3 with toy models and a fake clock, and checks the policy of mark 4 on paper. In your report write "not tested in a cloud" next to marks 4 to 7.

### What this can cost

- **While idle:** \$0.04 per hour for the four endpoints. Three alarms and a small image cost cents at most.
- **While working:** a worker with half a CPU and 1 GB costs $0.5 \times 0.04048 + 0.004445 = 0.0247$ dollars an hour at the [Fargate prices](https://aws.amazon.com/fargate/pricing/), from the start of the image download, with a minimum of one minute.
- **Forgotten for 30 days:** about \$29, nearly all of it for endpoints.

Set the budget alert from [9.10](../beginner/10-identity.md) first. It warns, and stops nothing. Plan to delete everything on the same day.

### Step 1: The image

`IMAGE` is the image from 9.8, with its digest. The registry from that project must still run. If you did not do [Project 1](../beginner/08-project-model-image.md), run its steps 1 and 2 now.

```bash
export AWS_REGION=us-east-1
export ACCOUNT=$(aws sts get-caller-identity --query Account --output text)
export REGISTRY=${ACCOUNT}.dkr.ecr.us-east-1.amazonaws.com

aws ecr create-repository --repository-name batch-worker --image-tag-mutability IMMUTABLE
aws ecr get-login-password | docker login --username AWS --password-stdin $REGISTRY
docker build --build-arg BASE=$IMAGE -t ${REGISTRY}/batch-worker:1 .
docker push ${REGISTRY}/batch-worker:1

export TF_VAR_image=$(docker image inspect --format '{{index .RepoDigests 0}}' ${REGISTRY}/batch-worker:1)
export TF_VAR_architecture=X86_64      # ARM64 if you built on an Arm computer
```

The repository is not in Terraform. It must exist before the first plan, and images should outlive the system that runs them. The wrong architecture shows up as a container that stops at once with `exec format error`.

### Step 2: Check, plan, apply

```bash
terraform init
terraform validate
terraform plan -out=batch.tfplan
terraform apply batch.tfplan
export BUCKET=$(terraform output -raw bucket)
export DEAD_URL=$(terraform output -raw dead_queue_url)
```

Nobody has run these commands on this file before you. In the first plan, everything must be an *add*. If you see a change or a destroy, stop.

### Step 3: Score

The model goes first. Without it, a worker cannot start.

```bash
aws s3 cp data/models/model.json s3://$BUCKET/models/model.json
aws s3 cp data/in s3://$BUCKET/in --recursive
aws logs tail /batch-lab/worker --follow
```

Each file writes one log line with its rows and seconds. When it is quiet, fetch the results. Remove the local ones first, or you check your laptop's work:

```bash
rm -rf data/out
aws s3 cp s3://$BUCKET/out data/out --recursive
python files.py check data
aws sqs receive-message --queue-url $DEAD_URL --query 'Messages[].Body'
```

- **`check` is satisfied and the bad file is in the dead-letter queue:** pass marks 1 and 3 hold.
- **No worker starts for 15 minutes:** this may be the slow metric. After that, look at the events with `aws ecs describe-services --cluster batch-lab --services worker --query 'services[0].events[:5]'`. A failed image pull usually means an endpoint, its security group or the starter role.
- **All files are in the dead-letter queue:** the workers run, but cannot work. Read the first error in the log.

### Step 4: Kill a worker

Wait until `aws ecs list-tasks --cluster batch-lab` is empty, so that no worker with the old settings takes the files.

`aws ecs stop-task` is polite. It sends SIGTERM, waits, and only then sends SIGKILL. Our worker finishes its file after a SIGTERM, so a plain stop tests nothing about crashes. To get a real kill, the file must take longer than the wait. So **`slow_seconds` must be above `stop_seconds`**:

```bash
terraform apply -var slow_seconds=90 -var stop_seconds=10
mkdir -p data/in/kill
cp data/in/part-0000.jsonl data/in/part-0001.jsonl data/in/kill/
aws s3 cp data/in/kill s3://$BUCKET/in/kill --recursive

# when a worker runs, and before 90 seconds have passed:
TASK=$(aws ecs list-tasks --cluster batch-lab --query 'taskArns[0]' --output text)
aws ecs stop-task --cluster batch-lab --task $TASK
```

The worker is killed 10 seconds later, before its write. The message comes back after 300 seconds, and a new worker takes it. Fetch the results again and run `check`.

- **The log shows no `stopped` line for that worker, and `check` is satisfied:** the crash was real and harmless.
- **You find a `stopped` line:** the worker ended politely, or it was between two files. Repeat it.

Then run `terraform apply` without the two values, to go back to the normal settings.

### Step 5: Repeat, and try what is forbidden

```bash
QUEUE_URL=$(aws sqs get-queue-url --queue-name batch-work --query QueueUrl --output text)
BODY='{"Records":[{"s3":{"object":{"key":"in/part-0000.jsonl"}}}]}'
for i in 1 2 3; do aws sqs send-message --queue-url $QUEUE_URL --message-body "$BODY"; done

aws iam simulate-principal-policy \
  --policy-source-arn arn:aws:iam::${ACCOUNT}:role/batch-worker \
  --action-names s3:GetObject s3:PutObject \
  --resource-arns arn:aws:s3:::$BUCKET/in/a.jsonl arn:aws:s3:::$BUCKET/out/v1/a.jsonl \
                  arn:aws:s3:::$BUCKET/private/a.jsonl \
  --query 'EvaluationResults[].ResourceSpecificResults[].[EvalResourceName,EvalResourceDecision]'
```

The three messages must appear in the log with `"new": false`, and the date of the result must not change. In the simulator, predict all six decisions first. Only two are allowed.

### Step 6: Delete everything

Use the same terminal, because Terraform asks for the image name again.

```bash
terraform destroy
aws ecr delete-repository --repository-name batch-worker --force
rm -rf data batch.tfplan

aws ec2 describe-vpc-endpoints --filters Name=tag:project,Values=batch-lab \
  --query 'VpcEndpoints[?State!=`deleted`].VpcEndpointId'
aws s3api list-buckets --query "Buckets[?Name=='$BUCKET'].Name"
aws sqs list-queues --queue-name-prefix batch-
aws ecs describe-clusters --clusters batch-lab --query "clusters[?status=='ACTIVE'].clusterName"
aws iam list-roles --query "Roles[?starts_with(RoleName, 'batch-')].RoleName"
aws ecr describe-repositories --query "repositories[?repositoryName=='batch-worker'].repositoryName"
```

All must come back empty. The first is the one that costs money. `destroy` also deletes the files in the bucket, because the lab sets `force_destroy`. Never copy that line to a bucket with real data.

## Part 4: Would one machine do?

The rival is one small VM with a timer. It has a public address and no way in. It runs `batch.py` on each new file, and writes with the same names and the same "first writer wins". So it survives a restart too.

Compare them for 10 million rows a month. As an **example**, not a measurement, say one worker scores 1,000 rows per second. That is 10,000 seconds, or 2.78 hours. The VM prices are those of [9.13](13-private-networks.md), and it runs all month:

| | Queue and containers | One VM |
|---|---|---|
| Fixed, 30 days | \$28.80 | 7.49 + 0.64 + 3.60 = \$11.73 |
| Compute for the rows | 2.78 x 0.0247 = \$0.07 | included |
| Total | \$28.87 | \$11.73 |
| Per million rows | \$2.89 | \$1.17 |

The scoring itself is almost free in both. You pay for the doors. More rows make both designs cheaper per million.

| Failure | Queue and containers | One VM |
|---|---|---|
| One bad file | put aside after three tries | stops the rest, unless you write the handling |
| The machine dies | another worker takes the file | nothing happens until somebody notices |
| Ten times more files | raise `max_workers` | the night gets too short |
| Updates of the system | Fargate's work | yours |

**The VM wins** if one machine finishes easily in its window, a late result hurts nobody, and somebody looks after it. Start there, keep the naming rule, and moving later is easy.

**The queue wins** if files arrive all day, if one bad file must not delay the others, if the load has high peaks, or if the rules demand a network without a way out. Projects that share one network also share the cost of the endpoints.

## The report

| | Value |
|---|---|
| Image, with digest | fill in |
| Accuracy, and the majority baseline | fill in |
| Files, rows and bad files sent | fill in |
| Problems that `check` found: normal, after the kill, after the repeat | fill in |
| Time from upload to the first log line | fill in |
| Slowest file, and its share of the hidden time | fill in |
| Time from the last result to zero workers | fill in |
| Fixed cost per month, from your own prices | fill in |
| Worker hours, and their cost | fill in |
| **Cost per million rows, for your own monthly rows** | fill in |
| The same for one VM | fill in |

$$
\text{cost per million rows} = \frac{\text{fixed cost} + \text{worker hours} \times \text{hourly price}}{\text{rows} / 1{,}000{,}000}
$$

Count the hours from the start of each container. Then write three sentences: which design you would choose for your own files, which number decided it, and what would change your mind.

## The same in the other two

| Part | AWS | Azure | Google Cloud |
|---|---|---|---|
| Event to queue | S3 to SQS | Event Grid to Service Bus | bucket notification to Pub/Sub |
| Worker | ECS on Fargate | [Container Apps job](https://learn.microsoft.com/en-us/azure/container-apps/jobs), started by messages | [Cloud Run worker pool](https://docs.cloud.google.com/run/docs/deploy-worker-pools) |
| Identity | task role | managed identity | service account |
| Private way to storage | gateway endpoint | private endpoint | [Private Google Access](https://docs.cloud.google.com/vpc/docs/private-google-access) |
| First writer wins | `If-None-Match: *` | `If-None-Match: *` | generation match 0 |

You replace two small classes, `Bucket` and `CloudQueue`. The rest of the worker stays.

## Where it breaks

- **You applied from your own computer.** For a system that others use, the pipeline of lesson [9.17](17-from-commit-to-production.md) does it.
- **A corrected file under the old name.** Somebody repairs `in/a.jsonl` and uploads it again. It is scored, and then the result is refused, because `out/v1/a.jsonl` exists. The log says `"new": false`, and nobody reads it. Rule: a corrected file gets a new name.
- **A new model needs a new start.** A worker loads the model once. Change the version *inside* the file each time, or the new results are refused as repeats of the old ones.
- **A dead-letter queue nobody reads.** The third alarm changes its state and tells no one. Connect it to a mail address before real use.

## Check yourself

<details>
<summary>Why does the worker not look for an existing result before it scores?</summary>

It would save work in rare cases, but it cannot replace the conditional write: two workers can both look before either writes. It would also need the right to read `out/`.
</details>

<details>
<summary>The workers are at zero all month. What do you still pay?</summary>

The four interface endpoints, \$28.80 in 30 days, and a little for storage and the image.
</details>

## Summary

- One message per file. Store the result under a fixed name, then delete the message.
- Test crashes on your laptop with a fake clock, then once for real, with a kill and not a polite stop.
- Without NAT you pay for each door by the hour, even at zero workers.
- Compare with one VM before you build. The queue buys isolation and scale, not a lower bill.

**Next: [9.19 Kubernetes Is a Loop](19-kubernetes-is-a-loop.md).** Here, alarms kept the number of workers right. Kubernetes does that kind of work for everything it runs.

## Further reading

- [ECR through private endpoints](https://docs.aws.amazon.com/AmazonECR/latest/userguide/vpc-endpoints.html), with the rules for Fargate.
- [Step scaling](https://docs.aws.amazon.com/autoscaling/application/userguide/step-scaling-policy-overview.html), which our two alarms use.
