# Homework: Module 27, AWS for ML Engineers

One block per lesson. Read the lesson first, then do the task.

## 01. AWS Overview, Console, and CLI

Lesson: [01-aws-overview.md](01-aws-overview.md)

Create a fresh AWS account, enable MFA on the root user, and create one IAM administrator identity for yourself. Install the AWS CLI v2, configure a named profile, and run `aws sts get-caller-identity`. Then, in three different Regions, run `aws ec2 describe-instance-type-offerings` filtered to GPU families (`p5.*`, `g6.*`, `trn2.*`) and note which accelerator instances are actually available where you are — this is the first real constraint you will design around.

## 02. IAM and Security Foundations

Lesson: [02-iam-and-security.md](02-iam-and-security.md)

Create a SageMaker execution role with a correct trust policy and a *scoped* permissions policy that allows read/write only to a single S3 bucket and prefix (not `AmazonSageMakerFullAccess`). Store a fake "model provider API key" in Secrets Manager. Then write a short boto3 snippet that assumes the role's perspective conceptually by fetching the secret and listing only the allowed prefix — and confirm that listing a *different* bucket returns `AccessDenied`. That denial is least privilege working as intended.

## 03. Compute: EC2 for ML

Lesson: [03-compute-ec2.md](03-compute-ec2.md)

Launch a `g6.2xlarge` (or `g5.2xlarge`) from a Deep Learning AMI, SSH in, and confirm the GPU with `nvidia-smi`. Run a tiny PyTorch training loop that writes a checkpoint every N steps to a local `gp3` volume. Then repeat the launch as a **Spot** request and simulate an interruption by terminating mid-run; relaunch and verify your loop resumes from the last checkpoint. You have just built the core resilience pattern that makes Spot training economical.

## 04. Storage: S3 (and EBS)

Lesson: [04-storage-s3.md](04-storage-s3.md)

Create a bucket, enable versioning, and upload a dataset directory with `aws s3 sync`. Overwrite one file and confirm both versions exist. Apply a lifecycle policy that transitions a `logs/` prefix to Standard-IA after 30 days and expires it after 90. Finally, compare `aws s3 cp` throughput of a multi-GB file into S3 Standard versus S3 Express One Zone and note the difference — that gap is why training data placement is an engineering decision, not an afterthought.

## 05. Networking: VPC Basics

Lesson: [05-networking-vpc.md](05-networking-vpc.md)

Build a VPC with one public and two private subnets across two AZs. Launch an EC2 instance in a private subnet and confirm it *cannot* reach the internet. Add an S3 gateway endpoint and verify the instance can now `aws s3 ls` your bucket with no NAT Gateway in the path. Then add an interface endpoint for a service like Secrets Manager and confirm a boto3 call succeeds from the private subnet. You have just built the private data plane that production ML platforms run on.

## 06. Containers: ECR, ECS, EKS, Fargate

Lesson: [06-containers-ecs-eks.md](06-containers-ecs-eks.md)

Containerize a small model server (FastAPI + your model) and push it to ECR. Deploy it two ways: first as a Fargate service on ECS behind an Application Load Balancer (CPU only), and confirm it autoscales on request count. Then define an ECS EC2-launch-type service on a `g5.xlarge` and run the same image with GPU inference enabled. Compare cold-start, latency, and cost between the two, and write down which serving path each of your real models would take.

## 07. Serverless: Lambda and API Gateway

Lesson: [07-serverless-lambda.md](07-serverless-lambda.md)

Build a Lambda function packaged as a container image that loads a small model from S3 into `/tmp` at cold start and serves predictions. Front it with an HTTP API in API Gateway and call it with `curl`. Measure cold-start versus warm latency, then enable provisioned concurrency and measure again. Finally, add an S3 event trigger so that uploading a file to a `raw/` prefix invokes a second Lambda that validates the file — confirming the event-driven ingestion pattern end to end.

## 08. Data Services

Lesson: [08-data-services.md](08-data-services.md)

Land a raw CSV dataset in S3, run a Glue crawler to catalog it, then query it with Athena. Convert it to partitioned Parquet with a Glue job and re-query, comparing bytes scanned and cost. Then define a feature group in SageMaker Feature Store, ingest records into it, and read the same features from both the offline store (for a training set) and the online store (for a simulated inference lookup). Confirm the values match — that consistency is the entire point of a feature store.

## 08b. Vector Search

Lesson: [08b-vector-search.md](08b-vector-search.md)

Chunk a handful of your own documents and generate embeddings with Titan Text Embeddings V2 via Bedrock. Load the same embeddings into two stores: a pgvector table on an Aurora Serverless v2 cluster and an S3 Vectors index. Run the same top-3 query against both, compare the returned chunks and latency, then check the day's cost for each (Aurora instance-hours vs. S3 Vectors storage + API calls). Finally, stand up a Bedrock Knowledge Base with "quick create" over the same S3 documents, call `retrieve`, and compare its results to your hand-built pipeline — noting where its default chunking differs from yours.

## 09. SageMaker AI: Training and Experiments

Lesson: [09-sagemaker-training.md](09-sagemaker-training.md)

Write a `train.py` for a small model and launch it as a SageMaker training job with `use_spot_instances=True` and a `checkpoint_s3_uri`. Run it once in File mode and once in FastFile mode over a multi-GB dataset and compare job start time. Log parameters and metrics to managed MLflow, then launch a second job with different hyperparameters and compare the two runs in the MLflow UI. Confirm the model artifact landed in your `output_path` in S3 — that artifact is what the next stage of the pipeline will consume.

## 10. SageMaker AI: Real-Time and Serverless Inference

Lesson: [10-sagemaker-inference.md](10-sagemaker-inference.md)

Deploy the same model three ways — a real-time endpoint, a serverless endpoint, and an asynchronous endpoint — and send each a burst of requests followed by an idle period. Compare latency, cold-start behavior, and cost. Then attach a target-tracking autoscaling policy to the real-time endpoint and drive load until it scales out. Finally, host two small models on a single multi-model endpoint and confirm both respond, observing how SageMaker loads each on demand.

## 11. Pipelines, Batch, and Orchestration

Lesson: [11-pipelines-and-batch.md](11-pipelines-and-batch.md)

Build a SageMaker Pipeline with train → evaluate → condition → register steps, where the model is only registered if validation accuracy clears a threshold. Run it and confirm a below-threshold model is *not* registered. Then wrap that pipeline in a Step Functions state machine that first runs a Glue job to prepare data, and schedule the state machine nightly with EventBridge. Finally, enable Model Monitor on a deployed endpoint, feed it drifted data, and confirm it raises a CloudWatch alarm — the trigger that would start the retraining loop.

## 12. Building an End-to-End ML System on AWS

Lesson: [12-end-to-end-ml-system.md](12-end-to-end-ml-system.md)

Draw the reference architecture for a real use case of your own, labeling every arrow with the AWS service that carries it. Then implement a thin vertical slice with the CDK: an S3 data bucket, a SageMaker execution role scoped to it, one endpoint, and an API Gateway + Lambda front door that calls the endpoint. Add a second Lambda route that calls Bedrock's Converse API for a generative response. Deploy with `cdk deploy`, exercise both routes, then `cdk destroy` — proving you can stand the whole environment up and tear it down as code.

## 12b. Terraform for AWS

Lesson: [12b-terraform-for-aws.md](12b-terraform-for-aws.md)

Provision lesson 12's thin vertical slice in Terraform instead of the CDK. Write a config with the `aws` provider (pinned), an **S3 backend** using `use_lockfile = true`, an encrypted versioned data bucket, a least-privilege SageMaker execution role scoped to that bucket, an ECR repo, and a SageMaker model + endpoint config + endpoint. Parameterize the environment with a `var.env` and a `dev.tfvars` file, and add an `output` for the endpoint name. Run `terraform init`, read the `terraform plan` output line by line, `apply`, invoke the endpoint, then `terraform destroy` to prove you can stand the environment up and tear it down as code. For extra credit, `tofu init` the same directory and confirm OpenTofu reads the identical state.

## 13. Cost, Monitoring, and the Well-Architected Mindset

Lesson: [13-cost-monitoring-mastery.md](13-cost-monitoring-mastery.md)

Build a CloudWatch dashboard for a deployed system showing endpoint invocations, latency, error rate, and GPU utilization, and set alarms on latency and error rate. Enable cost allocation tags, tag your ML resources by project, and use Cost Explorer to break down spend by tag. Then run a personal Well-Architected review of your end-to-end system from the previous work: write one concrete improvement for each of the six pillars. Implement the cheapest, highest-impact one — most often, switching an idle real-time endpoint to serverless or asynchronous inference.

## 14. Bedrock: Generative AI and Foundation Models

Lesson: [14-bedrock-generative-ai.md](14-bedrock-generative-ai.md)

Request access to two models in the console — one Amazon Nova and one Anthropic Claude. Call each with `aws bedrock-runtime converse` using the *identical* `--messages` payload and confirm the same code drives both (that is the point of Converse). Then create a Guardrail that denies a topic, re-run the call with `--guardrail-config`, and confirm the blocked-input message comes back. Finally, build a small Knowledge Base over a folder of S3 documents, run `retrieve-and-generate`, and verify the answer cites your sources — you have now stood up grounded, guarded generative inference entirely from the CLI.

## 15. Secrets and Keys: Secrets Manager, KMS, Parameter Store

Lesson: [15-secrets-and-keys.md](15-secrets-and-keys.md)

Create a customer-managed KMS key with an alias and enable rotation. Encrypt an S3 bucket with it (SSE-KMS, `BucketKeyEnabled`) and confirm objects written there are encrypted with your key. Store a fake model-provider API key in Secrets Manager encrypted with the same CMK, then write a boto3 snippet that fetches it once and caches it. Now remove `kms:Decrypt` from your role's access to the key (or revoke the grant) and confirm the fetch fails with `AccessDenied` — proving that KMS, not just the secret's own permissions, gates access. Finally, put a non-secret config value in Parameter Store and read a whole `/ml/prod` subtree with `--with-decryption`, seeing config and SecureString side by side.

## 16. Observability for ML: CloudWatch, Logs, X-Ray

Lesson: [16-observability-ml.md](16-observability-ml.md)

Deploy a small model behind a Lambda-fronted SageMaker endpoint and instrument the whole path. From the Lambda, emit an EMF log line on every request carrying `PredictionConfidence` and `InputTokens` in a custom namespace, and confirm the metrics appear in CloudWatch without any `put-metric-data` call. Set 90-day retention on the log group, then write a Logs Insights query that bins average latency and low-confidence call counts over 5-minute windows. Build a `put-dashboard` panel showing endpoint p99 `ModelLatency` next to `GPUUtilization` from the `/aws/sagemaker/Endpoints` namespace, and put a p99-latency static alarm and an anomaly-detection alarm on `OutputTokenCount` (or your confidence metric) with `datapoints-to-alarm` tuned to avoid single-spike pages. Finally, enable X-Ray on the Lambda and endpoint, send a burst of requests, and read `get-service-graph` to confirm you can see the latency split between the Lambda hop and the model hop — that split is the whole point.

## 17. Messaging and Streaming for ML Data

Lesson: [17-messaging-and-streaming.md](17-messaging-and-streaming.md)

Stand up the async-inference buffering pattern end to end. Create an SQS standard queue and a second queue to serve as its DLQ, then wire them together with a `RedrivePolicy` and `maxReceiveCount` of 3. Write a Lambda that reads a batch, treats messages whose body contains a `"fail"` flag as failures, and returns them via a partial batch response — then attach it with an event source mapping using `--function-response-types ReportBatchItemFailures`. Send a mix of good and bad messages, confirm the good ones are deleted and the bad ones land in the DLQ after three attempts. For the streaming half, create an on-demand Kinesis stream, `put-record` a few events with the same partition key, and read them back with a shard iterator to see that same-key ordering holds. Finally, point a Firehose delivery stream at an S3 bucket and confirm records land as objects in the lake — the moment streaming data becomes training data.

## 18. SageMaker Feature Store, Model Registry, and Model Monitor

Lesson: [18-feature-store-registry-monitor.md](18-feature-store-registry-monitor.md)

Create a feature group with both stores enabled, `put-record` a few entities, and confirm `get-record` returns the latest online values in milliseconds while the offline store populates in S3 within ~15 minutes. Train a model, register it to a model package group as `PendingManualApproval`, then flip it to `Approved` and confirm only the approved version is what your deployment step reads. Finally, deploy an endpoint with data capture enabled, attach a data-quality monitoring schedule with a baseline, send it deliberately drifted inputs, and confirm a CloudWatch metric records the violation — the exact signal that, wired to EventBridge, would kick off a retrain.

## 18b. GPU Capacity and Resilience

Lesson: [18b-gpu-capacity-and-resilience.md](18b-gpu-capacity-and-resilience.md)

Check your "Running On-Demand P instances" quota with `get-service-quota` and note it is in vCPUs — compute how many `p5.48xlarge` (192 vCPUs each) that allows, then file a `request-service-quota-increase` for a target you would actually train at. Run `describe-capacity-block-offerings` for a 16-instance window two weeks out and read the price back (do not purchase) to feel the real cost of reserved GPU time. Launch a small training job with `use_spot_instances=True` and a `checkpoint_s3_uri`, and confirm checkpoints land in S3 — the mechanism that makes an interruption survivable. Finally, sketch a one-page DR plan for a serving endpoint: state a target RTO and RPO, enable S3 CRR on a versioned artifact bucket, and describe which of the four DR strategies meets those numbers and why.
