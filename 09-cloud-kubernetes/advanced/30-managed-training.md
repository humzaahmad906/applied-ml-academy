# 9.30 Managed Training

On Friday afternoon you start a machine with a GPU, copy your code to it and start training. After 3 hours the model is done. Nobody looks until Monday morning. The machine ran for 60 hours, and the bill counts all of them.

The model needed 3 hours. You paid for 57 hours of an idle machine. A **managed training service** removes this mistake: it rents the machine when your job starts, and gives it back when your job ends. In return it charges more per hour, and your container must follow its rules.

By the end you will be able to:

- say what a managed training service does for you, and what it costs per hour
- prepare one image that trains on your laptop and in the cloud without a change
- choose between copying the data first and streaming it, with a short sum
- interrupt a job, resume it, and prove that nothing was lost
- decide when a plain machine or a cluster is the better choice

**You need:** [9.7](../beginner/07-running-a-service.md) for the shared model, [9.9](../beginner/09-renting-machines.md) for spot machines and checkpoints, and [9.10](../beginner/10-identity.md) for roles. **Time:** about 3 hours with the lab.

Cloud facts and prices were read on 23 December 2026. The lab is complete for AWS, where the service is called SageMaker AI.

## 1. What the service does

You hand over a description: this image, this type of machine, this many of them, this data, this role, at most this long. The service then

1. waits for a free machine and starts it
2. downloads your image, and your data if you ask for it
3. runs your container and copies its logs to a log service
4. copies checkpoints to a bucket while the job runs
5. copies the model to a bucket at the end
6. gives the machine back, also when your code crashes

The last step is the one that home-made scripts forget. If the script dies before it switches the machine off, the machine stays.

It does **not** save checkpoints that your code never writes.

## 2. What it costs

Take the machine with one L4 GPU from lesson 9.9. As a plain machine, `g6.xlarge` costs [\$0.8048 per hour](https://aws.amazon.com/ec2/pricing/on-demand/). As a training machine, `ml.g6.xlarge` costs [\$1.127](https://aws.amazon.com/sagemaker/ai/pricing/). Both prices are for Virginia.

| | Hours billed | Price | Cost |
|---|---|---|---|
| Plain machine, forgotten | 60 | \$0.8048 | \$48.29 |
| Managed job | 3 | \$1.127 | \$3.38 |
| Plain machine, stopped in time | 3 | \$0.8048 | \$2.41 |

A careful person pays less without the service. How careful must you be? Let $u$ be the share of the paid hours in which the plain machine really trains. One useful hour then costs $0.8048 / u$. The two are equal when

$$
\frac{0.8048}{u} = 1.127 \quad\Rightarrow\quad u = \frac{0.8048}{1.127} = 0.714
$$

**If the plain machine works more than 71% of the time you pay for it, it is cheaper. Below that, the managed job is.** The extra is not the same for all types. For eight H100 GPUs, the prices are \$55.04 and \$63.296, so the limit is $55.04 / 63.296 = 87\%$. Look up both prices for *your* type.

### What counts as billed time?

Not only the training. You are billed [from the start on the training machine to the end](https://docs.aws.amazon.com/sagemaker/latest/APIReference/API_DescribeTrainingJob.html), and the end comes after the model has been uploaded. The download of a large image and of the data is part of it. So small images (lesson 9.6) pay off here too. With several machines, multiply by their number.

## 3. The contract with the container

The service does not know your code. It puts things into some folders and collects things from others. This is the **container contract**. For [SageMaker AI](https://docs.aws.amazon.com/sagemaker/latest/dg/your-algorithms-training-algo-running-container.html) it looks like this:

| Path in the container | Who writes it | What it is |
|---|---|---|
| `/opt/ml/input/config/hyperparameters.json` | service | your settings, every value as text |
| `/opt/ml/input/data/<channel>` | service | one folder for each input |
| `/opt/ml/checkpoints` | your code | copied to the bucket during the job |
| `/opt/ml/model` | your code | packed into `model.tar.gz` at the end |
| `/opt/ml/output/failure` | your code | why it failed, shown in the job's status |

![The bucket stays. The machine and every folder that is not copied are thrown away](../images/job-folders.svg)

Three more rules:

- **The command.** The service runs your image [with the word `train`](https://docs.aws.amazon.com/sagemaker/latest/dg/your-algorithms-training-algo-dockerfile.html) behind its name. This replaces the image's `CMD`. So our image must contain a program called `train`.
- **The exit code.** 0 means success. Anything else means that the job failed.
- **Stopping.** When you stop a job or its time is over, the container gets SIGTERM, and SIGKILL after 120 seconds.

## 4. One image, both places

Our shared model (lesson 9.7) already reads its paths from the environment: `MODEL_PATH` and `CHECKPOINT_DIR`. We add a thin layer that translates between them and `/opt/ml`, in [`code/managed_training/`](../code/managed_training/). First the image:

```dockerfile
ARG BASE=model-service:v1
FROM ${BASE}
USER root
COPY --chmod=755 train.py /usr/local/bin/train
ENV PYTHONPATH=/app \
    MODEL_PATH=/opt/ml/model/model.json \
    CHECKPOINT_DIR=/opt/ml/checkpoints
CMD ["train"]
```

**Why `USER root`?** The shared image runs as a user without rights, which is safer. But the service mounts its own folders, and such a user may not be able to write into them. AWS says for its [serving containers](https://docs.aws.amazon.com/sagemaker/latest/dg/your-algorithms-inference-code.html): run them as root, or expect permission problems. A training job takes no requests from outside, so we accept it *for this image only*.

Now the command itself. This is the core of `train.py`:

```python
def main(argv=None):
    ...
    try:
        settings = {**read_settings(ROOT), **options}
        result = model.train(
            os.environ["MODEL_PATH"], checkpoint_dir=os.environ.get("CHECKPOINT_DIR") or None, **settings
        )
    except Exception as error:  # report every reason, then fail as before
        write_failure(ROOT, error)
        raise
```

Four details matter:

- **Settings arrive as text.** You send `epochs=60`, and the file says `"60"`. `read_settings` converts the values.
- **An unknown setting is an error.** With a typo such as `epoch`, a silent default would train the wrong model.
- **The reason is written down, and then the error is raised again.** Otherwise the exit code would be 0, and the service would call a broken job a success.
- **SIGTERM ends the program.** In the container our program is process 1, which ignores SIGTERM unless it has a handler (lesson 9.7). Checkpoints are already on disk, so there is nothing more to save.

### Rehearse for free

A mistake in the cloud costs money and a long wait. So [`local_runner.py`](../code/managed_training/local_runner.py) plays the service on your computer:

1. `prepare` makes a new empty folder tree, writes the settings, and copies old checkpoints in.
2. `run` starts the container with that tree at `/opt/ml`. With `--stop-after`, it sends the same stop signal as the service.
3. `collect` packs the model folder and copies the checkpoints to a folder called `store`, which plays the bucket.
4. The tree is deleted, as the rented machine would be.

Step 4 is the important one. A file in the wrong place is gone, as it will be in the cloud. One difference remains: the runner copies checkpoints once, at the end, and the real service copies them all the time. After a sudden loss of the machine, the last ones may be missing there.

## 5. How the data gets in

Our toy data sits inside scikit-learn. Real data does not, and there are [two main ways](https://docs.aws.amazon.com/sagemaker/latest/dg/model-access-training-data.html) to bring it in:

- **File mode** copies everything to the machine's disk. Training starts when the copy is complete. The disk must hold all of it.
- **Fast file mode** shows the bucket as a folder. Training starts at once, and each file is fetched when your code reads it.

### The first sum: waiting for the copy

You have 2 TB of data, the machine reads 1.25 GB per second, and it costs an example \$8 per hour.

$$
\frac{2000}{1.25} = 1600 \text{ s}, \qquad \frac{1600}{3600} \times 8 = 3.56 \text{ dollars}
$$

That is 27 minutes and \$3.56 before the first step, on every start.

### The second sum: streaming is not always better

Say the GPU needs 1,000 seconds of computing per epoch. So it wants the 2 TB at 2 GB per second. From the bucket it gets 1.25, so a streamed epoch takes 1,600 seconds: the GPU waits for data. Assume a local disk that is fast enough, and no cache between epochs. For $n$ epochs:

- File mode: $1600 + 1000\,n$ seconds
- Streaming: $1600\,n$ seconds

| Epochs | File mode | Streaming |
|---|---|---|
| 1 | 2,600 s | **1,600 s** |
| 2 | 3,600 s | **3,200 s** |
| 3 | **4,600 s** | 4,800 s |
| 10 | **11,600 s** | 16,000 s |

They meet at $n = 1600 / 600 = 2.7$ epochs. So stream when you read the data once or twice, and copy when you read it many times.

If the GPU needs 2,000 seconds per epoch, it wants only 1 GB per second. The bucket delivers that, the GPU never waits, and streaming always wins. If the data is a million small files, repair that first (lesson [9.14](../intermediate/14-storage.md)).

## 6. Spot machines, managed

Lesson 9.9 covered spot machines and how often to save. The service notices an interruption, waits for a new machine, brings the checkpoints back and starts your container again. You give it two times:

- `MaxRuntimeInSeconds`: how long the job may run
- `MaxWaitTimeInSeconds`: running *plus* waiting for spot machines. It must be at least as long as the first.

The [rules](https://docs.aws.amazon.com/sagemaker/latest/dg/model-managed-spot-training.html) have three consequences:

- **It never changes to a normal machine.** If no spot machine is free, the job waits until the second time is over, and stops.
- **Your code must do its half.** The service copies the folder. Reading the newest checkpoint at the start is your job. Our `model.train` does it.
- **The status shows the saving.** A job that worked for 500 seconds and was billed for 100 saved $1 - 100/500 = 80\%$. (An example from the page, not a promise.)

## 7. Several machines

Ask for four machines, and the service starts four copies of your container. Each finds the list of all of them, and its own name, in `/opt/ml/input/config/resourceconfig.json`. That is all. Splitting the work and joining the results is the job of your framework, see lesson 6.24 (Training on many GPUs in PyTorch). Lesson [9.22](../intermediate/22-batch-and-training.md) works out what the network costs.

All copies share one checkpoint place in the bucket. Let only one of them write, or give each its own file names, or they overwrite each other.

## 8. The same idea, three names

| Idea | AWS SageMaker AI | Azure Machine Learning | Google Cloud Agent Platform |
|---|---|---|---|
| The job | training job | command job | custom job (Serverless Training) |
| Input | `/opt/ml/input/data/...` | a path put into your command | buckets under `/gcs/...` |
| Model goes to | `/opt/ml/model` | an output folder that you name | a bucket path that you choose |
| Checkpoints | `/opt/ml/checkpoints` | an output folder | a bucket path |
| Spot | a switch and a waiting time | `job_tier: Spot` | `strategy: SPOT` |
| Between jobs | nothing exists | nothing, or a cluster that you keep | nothing exists |

### Where they truly differ

**Copied or mounted.** SageMaker AI copies: your program writes to a local disk, and the service uploads. Azure can [mount the output](https://learn.microsoft.com/en-us/azure/machine-learning/how-to-read-write-data-v2), and Google Cloud [mounts your buckets](https://docs.cloud.google.com/gemini-enterprise-agent-platform/machine-learning/training/code-requirements) as folders. But a mounted bucket is not a real disk. Google says that it does not follow all rules of a normal file system, so do not rely on a rename that happens in one instant.

**What is left when no job runs.** On Azure you may create a **compute cluster** with a minimum number of machines. With a minimum of 1, you have the forgotten machine from the start of this lesson again. Jobs without a cluster ([serverless compute](https://learn.microsoft.com/en-us/azure/machine-learning/how-to-use-serverless-compute)) do not have this trap.

**What an interruption costs.** SageMaker AI does not bill a stretch of work that is lost within its first hour. Azure, on a cluster, [bills every machine while it is on](https://learn.microsoft.com/en-us/azure/machine-learning/how-to-use-low-priority-batch), also one that was taken away before it finished anything. Google Cloud tries again [up to six times](https://docs.cloud.google.com/gemini-enterprise-agent-platform/machine-learning/training/use-spot-vms).

## 9. Lab: interrupt a job and lose nothing

> **No cloud account?** Part 1 needs only Docker, or only Python, and it proves the point of the lesson. Read part 2 and the rest.

We train the same model twice: once in one go, and once with a stop in the middle. If the checkpoints work, the two models are equal.

### Part 1: at home, free

You need Docker. Without it, add `--no-docker` to each `local_runner.py` line. This tests everything except the image.

```bash
docker build --platform linux/amd64 -t model-service:v1 code/model_service
docker build --platform linux/amd64 -t trainer:v1 code/managed_training
cd code/managed_training

python local_runner.py whole --epochs 600
python local_runner.py cut --epochs 600 --epoch-seconds 0.1 --stop-after 25 --checkpoints run-a
python local_runner.py resumed --epochs 600 --checkpoints run-a
python local_runner.py --compare whole resumed
```

`--epoch-seconds` only slows the training down, so that there is time to stop it. The cloud machine has an `amd64` processor.

How to read it:

- `cut` must end as *Stopped*, after some "saved checkpoint" lines. If there are none, it stopped too early: raise `--stop-after`.
- `resumed` must log "resuming after epoch ..." with the last number that `cut` saved.
- The difference must be 0 or tiny. If it is large, some state was not saved (lesson 5.6, Modules, data and the training loop).

**Now break it.** Repeat both without `--checkpoints`, under new names. The second run should also end as *Completed* with an equal model, because it simply starts again. Only the log can tell you. So "it worked in the end" does not prove that resuming works.

### Part 2: what the cloud part can cost

| | Price | This lab |
|---|---|---|
| `ml.m5.large`, training | [\$0.115 per hour](https://aws.amazon.com/sagemaker/ai/pricing/) | 3 jobs, each stopped after 30 minutes at the latest: at most \$0.18 |
| Image in the registry | [\$0.10 per GB-month](https://aws.amazon.com/ecr/pricing/) | \$0.10 a month for each GB |
| Bucket | \$0.023 per GB-month | far below one cent |

**While idle:** a finished job costs nothing. **Forgotten for 30 days:** about \$0.10 for each GB of image. The real risk is a job that never ends, so `submit.py` always sets a limit of 1,800 seconds. The default of the service is [one day](https://docs.aws.amazon.com/sagemaker/latest/APIReference/API_StoppingCondition.html).

Set a budget alert first, as in the [lab of lesson 9.10](../beginner/10-identity.md). It warns, it does not stop anything.

### Part 3: set up

**First the quota.** For many machine types, [training on `ml.m5.large` included](https://docs.aws.amazon.com/general/latest/gr/sagemaker.html), the listed default is **0**. So a new account may be refused even here.

```bash
export AWS_DEFAULT_REGION=us-east-1
aws service-quotas list-service-quotas --service-code sagemaker \
  --query "Quotas[?QuotaName=='ml.m5.large for training job usage'].[Value,QuotaCode]" --output text
# only if the value is below 2; put in the code that you just read
aws service-quotas request-service-quota-increase --service-code sagemaker \
  --quota-code <code> --desired-value 2
```

Then a bucket, a registry and a role with only the rights that the job needs:

```bash
export ACCOUNT=$(aws sts get-caller-identity --query Account --output text)
export BUCKET=ml-train-lab-${ACCOUNT}
export REGISTRY=${ACCOUNT}.dkr.ecr.us-east-1.amazonaws.com
export IMAGE=${REGISTRY}/trainer:v1
export ROLE=arn:aws:iam::${ACCOUNT}:role/train-lab

aws s3api create-bucket --bucket $BUCKET
aws ecr create-repository --repository-name trainer

cat > trust.json <<EOF
{"Version":"2012-10-17","Statement":[{"Effect":"Allow",
 "Principal":{"Service":"sagemaker.amazonaws.com"},"Action":"sts:AssumeRole"}]}
EOF
cat > job.json <<EOF
{"Version":"2012-10-17","Statement":[
 {"Effect":"Allow","Action":["s3:GetObject","s3:PutObject"],
  "Resource":["arn:aws:s3:::${BUCKET}/checkpoints/*","arn:aws:s3:::${BUCKET}/jobs/*"]},
 {"Effect":"Allow","Action":"s3:ListBucket","Resource":"arn:aws:s3:::${BUCKET}"},
 {"Effect":"Allow","Action":["ecr:BatchCheckLayerAvailability","ecr:GetDownloadUrlForLayer","ecr:BatchGetImage"],
  "Resource":"arn:aws:ecr:us-east-1:${ACCOUNT}:repository/trainer"},
 {"Effect":"Allow","Action":["ecr:GetAuthorizationToken","cloudwatch:PutMetricData","logs:CreateLogGroup",
  "logs:CreateLogStream","logs:DescribeLogStreams","logs:PutLogEvents"],"Resource":"*"}]}
EOF
aws iam create-role --role-name train-lab --assume-role-policy-document file://trust.json
aws iam put-role-policy --role-name train-lab --policy-name job --policy-document file://job.json

aws ecr get-login-password | docker login --username AWS --password-stdin $REGISTRY
docker tag trainer:v1 $IMAGE
docker push $IMAGE
uv pip install "sagemaker>=3,<4"
```

The policy follows [AWS's own list](https://docs.aws.amazon.com/sagemaker/latest/dg/sagemaker-roles.html) for training jobs, narrowed to this bucket and this image.

### Part 4: three jobs

[`submit.py`](../code/managed_training/submit.py) uses `ModelTrainer`, the class of version 3 of the package. Older examples use `Estimator`, which belongs to version 2. It gets no command and no source folder, so the service runs `train` in our image, as the runner did.

```bash
run() { python submit.py "$@" --image $IMAGE --role $ROLE --bucket $BUCKET --epochs 600 | tail -1; }
WHOLE=$(run whole)
CUT=$(run cut --epoch-seconds 1 --checkpoints run-a)

aws logs tail /aws/sagemaker/TrainingJobs --log-stream-name-prefix $CUT --follow
```

The log exists only after the machine has started, so repeat the last line until it works. Wait for a few "saved checkpoint" lines, press Ctrl+C and stop the job. This stands in for a spot interruption, which nobody can order.

```bash
aws sagemaker stop-training-job --training-job-name $CUT
aws sagemaker wait training-job-completed-or-stopped --training-job-name $CUT
aws s3 ls s3://$BUCKET/checkpoints/run-a/

RESUMED=$(run resumed --checkpoints run-a)
for J in $WHOLE $RESUMED; do
  aws sagemaker wait training-job-completed-or-stopped --training-job-name $J
  aws s3 cp s3://$BUCKET/jobs/$J/output/model.tar.gz store/$J/output/model.tar.gz
done
python local_runner.py --compare $WHOLE $RESUMED
```

Read the comparison as you did at home. Then look at the time:

```bash
aws sagemaker describe-training-job --training-job-name $RESUMED \
  --query '{Status:TrainingJobStatus,Trained:TrainingTimeInSeconds,Billed:BillableTimeInSeconds,Reason:FailureReason,Steps:SecondaryStatusTransitions[].[Status,StartTime,EndTime]}'
```

`Steps` shows each stage with its times. How much of the billed time was training? If it is a small part, your laptop is the better place for a job of this size. The service pays off when training is long, or needs a machine that you do not have.

Optional: add `--spot`, and compare `Billed` with `Trained`. Spot has its own quota.

### Delete everything

```bash
for J in $WHOLE $CUT $RESUMED; do aws sagemaker delete-training-job --training-job-name $J; done
aws s3 rm s3://$BUCKET --recursive
aws s3api delete-bucket --bucket $BUCKET
aws ecr delete-repository --repository-name trainer --force
aws iam delete-role-policy --role-name train-lab --policy-name job
aws iam delete-role --role-name train-lab
# only if you have no other training jobs in this account:
aws logs delete-log-group --log-group-name /aws/sagemaker/TrainingJobs
rm -rf store trust.json job.json

# All four must come back empty
aws sagemaker list-training-jobs --status-equals InProgress --query 'TrainingJobSummaries[].TrainingJobName'
aws s3api list-buckets --query "Buckets[?Name=='$BUCKET'].Name"
aws ecr describe-repositories --query "repositories[?repositoryName=='trainer'].repositoryName"
aws iam list-roles --query "Roles[?RoleName=='train-lab'].RoleName"
```

### The same in the other two

**Azure Machine Learning.** Push the image to the registry of your workspace. A job without `compute` runs on serverless compute, so nothing stays behind:

```yaml
$schema: https://azuremlschemas.azureedge.net/latest/commandJob.schema.json
type: command
command: >-
  MODEL_PATH=${{outputs.model}}/model.json
  CHECKPOINT_DIR=${{outputs.checkpoints}}
  train --epochs 600
environment:
  image: <registry>.azurecr.io/trainer:v1
outputs:
  model:
  checkpoints:
    mode: rw_mount
    path: azureml://datastores/workspaceblobstore/paths/run-a/
resources: {instance_type: Standard_F2s_v2, instance_count: 1}
queue_settings: {job_tier: Spot}
limits: {timeout: 1800}
```

Send it with `az ml job create --file job.yml`. *The trap:* without a fixed `path`, each job gets a new checkpoint folder. The next job then starts from zero, without an error.

**Google Cloud.** Buckets appear under `/gcs/`, so two settings are enough:

```yaml
workerPoolSpecs:
  - machineSpec: {machineType: e2-standard-4}
    replicaCount: 1
    containerSpec:
      imageUri: us-central1-docker.pkg.dev/<project>/lab/trainer:v1
      command: [train]
      args: ["--epochs", "600"]
      env:
        - {name: MODEL_PATH, value: /gcs/<bucket>/jobs/run-a/model.json}
        - {name: CHECKPOINT_DIR, value: /gcs/<bucket>/checkpoints/run-a}
scheduling: {strategy: SPOT, timeout: 1800s}
```

```bash
gcloud ai custom-jobs create --region=us-central1 --display-name=run-a --config=job.yaml
```

*The trap:* the service can also hand you the model folder in a variable, `AIP_MODEL_DIR`. Its value starts with `gs://`, which is not a file path. Replace `gs://` with `/gcs/` first.

In both clouds, delete the image and the bucket or workspace afterwards.

## 10. Machine, service or cluster?

| You have | Take | Because |
|---|---|---|
| One person, daily experiments, short runs | a plain machine that switches itself off | every managed job starts from nothing, and you would wait each time |
| A few long runs a month | the service | you pay only while it trains |
| Many teams, GPUs busy most of the day | a cluster with a queue ([9.22](../intermediate/22-batch-and-training.md)) | above the 71% or 87% of section 2, the extra price is wasted |

## 11. Where it breaks

**The checkpoint goes to a folder that nobody copies.** The log says "saved", and the job works until the first interruption. The rehearsal finds this for free.

**The role cannot write the output.** The upload comes last. A missing `s3:PutObject` can turn ten good hours into a failed job. Before a long run, send a single epoch through the whole path, with the same role and bucket.

**An old checkpoint is taken for a new one.** You change the learning rate and use the same checkpoint folder. The job resumes the *old* run. Our model refuses a checkpoint with another seed, but it does not check the learning rate. Use one folder per run.

**The job is green and the model is bad.** `Completed` means that the exit code was 0. It says nothing about accuracy. Lesson 10.16 (Is the new model good enough?) builds the gate.

## Exercises

**1. By hand.** A plain machine costs \$2.00 per hour, the managed one \$2.50. Your machine trains 5 hours a day and runs for 8. Which is cheaper per day? (Answer: plain $8 \times 2 = 16$ dollars, managed $5 \times 2.5 = 12.50$. The machine works 62.5% of the time, and the limit is $2 / 2.5 = 80\%$.)

**2. Copy or stream?** 600 GB, 0.5 GB per second from the bucket, 800 seconds of computing per epoch, a fast local disk. From how many epochs is copying faster? (Answer: the copy takes 1,200 s. Copying needs $1200 + 800n$ and streaming $1200n$. They are equal at $n = 3$, so from 4 epochs.)

**3. Find the silent failure.** Change `train.py` so that it catches the error, writes the failure file and does not raise. Run a job with `--seed 1` on a checkpoint of seed 0. What does the runner report, and why is that dangerous? (Answer: *Completed* with exit code 0, next to a reason for a failure. A pipeline that looks only at the status goes on without a model.)

**4. Harder.** In a copy of `model.py`, store the learning rate in the checkpoint and refuse to resume if it differs. Write three tests. (Answer: test that the same rate resumes, that another rate raises an error, and that an old checkpoint without the field raises one too. A missing field must not count as "equal".)

## Check yourself

<details>
<summary>Your job ran for 2 hours and was billed for 2 hours and 25 minutes. Where can the 25 minutes come from?</summary>

Downloading the image and the data at the start, and uploading the model at the end. The machine was yours during that time.
</details>

<details>
<summary>The spot job was interrupted and started again, but from epoch 1. Name three possible causes.</summary>

The job was given no place for checkpoints. The code writes them to another folder. The code never looks for one at the start.
</details>

## Summary

- A managed job rents a machine for the length of your training and always gives it back. You pay more per hour for that.
- The service and your container meet at folders. What is not in the agreed folders is lost.
- Put a thin command between the service and your model code. Then one image runs on the laptop and in the cloud.
- Copy the data when you read it many times, stream it when you read it once or when the bucket is faster than the GPU.
- Set a time limit, rehearse an interruption, and look for "resuming" in the log.

**Next: [9.31 Managed Endpoints](31-managed-endpoints.md).** The model is trained and waits in a bucket. Now it must answer requests, also when there are only ten a day.

## Further reading

- [How SageMaker AI runs your training image](https://docs.aws.amazon.com/sagemaker/latest/dg/your-algorithms-training-algo-dockerfile.html). The full contract, with the options for your own command.
- [Checkpoints in SageMaker AI](https://docs.aws.amazon.com/sagemaker/latest/dg/model-checkpoints.html). What is copied, and when.
- [Azure command job schema](https://learn.microsoft.com/en-us/azure/machine-learning/reference-yaml-job-command) and [Google Cloud training code requirements](https://docs.cloud.google.com/gemini-enterprise-agent-platform/machine-learning/training/code-requirements).
