# Homework: Course 30, GCP for ML Engineers

One block per lesson. Read the lesson first, then do the task.

## 01. GCP Overview, Console, and gcloud

Lesson: [01-gcp-overview.md](01-gcp-overview.md)

Create (or select) a project, then run this end-to-end setup and prove it worked:

1. `gcloud auth login` and `gcloud auth application-default login`.
2. `gcloud config set project <your-project>` and set a default region/zone.
3. Enable the ML-relevant APIs with a single `gcloud services enable ...` command.
4. Create a budget with an alert at 50% and 90% of a small monthly amount (via the Console's Billing → Budgets, or the `gcloud billing budgets` group).
5. Run `gcloud config list` and `gcloud services list --enabled --format="value(config.name)"` and confirm your project, region, and the enabled APIs are exactly what you expect. Then open Cloud Shell and re-run `gcloud config list` there to see how a pre-authenticated environment differs from your local one.

## 02. IAM and Security

Lesson: [02-iam-and-security.md](02-iam-and-security.md)

Set up production-grade identity for a training workflow with zero key files:

1. Create a dedicated `training-sa` service account.
2. Create a bucket and grant `training-sa` `roles/storage.objectAdmin` **on that bucket only** (not project-wide).
3. Store a dummy API key in Secret Manager and grant `training-sa` `secretAccessor` on just that secret.
4. Grant your own user `roles/iam.serviceAccountUser` on `training-sa`, then run a `gcloud storage` command with `--impersonate-service-account=training-sa@...` and confirm it works — proving you can act as the workload identity without ever downloading a key.
5. Try the same command against a *different* bucket the service account has no access to, and confirm it is denied — that denial is least privilege working as intended.

## 03. Compute: Compute Engine

Lesson: [03-compute-engine.md](03-compute-engine.md)

Practice right-sizing and cost-aware provisioning:

1. Launch an on-demand `g2-standard-8` (L4) VM from a Deep Learning image and confirm the GPU is visible with `nvidia-smi`.
2. Launch a second training-class VM (e.g. `a2-highgpu-1g`) with `--provisioning-model=SPOT` and `--instance-termination-action=STOP`, and note the price difference in the create output versus on-demand.
3. Write a tiny script on the spot VM that checkpoints a counter to a Cloud Storage bucket every few seconds, so you can see how a preemption-resilient job is structured.
4. Stop both VMs and confirm with `gcloud compute instances list` that they no longer bill for compute — then delete them. Reflect on which of these you would run on Vertex AI instead, and why.

## 04. Storage: Cloud Storage

Lesson: [04-cloud-storage.md](04-cloud-storage.md)

Build the storage layer an ML pipeline actually uses:

1. Create a regional bucket in your compute region with uniform bucket-level access, and a second bucket with Autoclass enabled.
2. Upload a small dataset with `gcloud storage cp -r` and confirm it with `ls`.
3. Apply a lifecycle rule that deletes anything under `tmp/` after 7 days and moves everything else to Nearline after 30.
4. Grant a `training-sa` service account `objectViewer` on the data bucket and `objectAdmin` on a separate models bucket, reflecting read-only data and read-write artifacts.
5. From Python, download an object with the client library, then generate a 1-hour signed URL for a different object and fetch it with `curl` to see time-limited access in action.

## 05. Networking: VPC Basics

Lesson: [05-networking-vpc.md](05-networking-vpc.md)

Build a locked-down training network and prove a private VM can still reach Cloud Storage:

1. Create a custom-mode VPC `ml-vpc` and a subnet with `--enable-private-ip-google-access`.
2. Create firewall rules: SSH from your IP only, plus an internal all-ports rule for the subnet.
3. Set up a Cloud Router and Cloud NAT on the subnet's region.
4. Create a Compute Engine VM in the subnet with `--no-address` (no external IP).
5. SSH in via Identity-Aware Proxy (`gcloud compute ssh <vm> --tunnel-through-iap`), then run `gcloud storage ls gs://<some-bucket>` and `pip install requests`. Confirm the first works via Private Google Access and the second via Cloud NAT — with the VM having no public IP at all.

## 06. Containers: Artifact Registry, Cloud Run, GKE

Lesson: [06-containers-cloud-run-gke.md](06-containers-cloud-run-gke.md)

Ship a containerized model three ways and compare:

1. Write a tiny FastAPI/Flask app that returns a prediction, containerize it, and push the image to an Artifact Registry Docker repo.
2. Deploy it to **Cloud Run** with `--min-instances=0`, hit the URL, then watch it scale to zero when idle (observe in the Console that no instances bill at rest).
3. Redeploy the same image to Cloud Run with a GPU (`--gpu=1 --gpu-type=nvidia-l4`) and note what changed in startup and cost.
4. Create a small **Autopilot** GKE cluster and deploy the same image as a Kubernetes `Deployment` + `Service`. Reflect on the operational difference versus Cloud Run — and when the extra control would be worth it.

## 07. Serverless: Cloud Functions

Lesson: [07-serverless-functions.md](07-serverless-functions.md)

Wire an event-driven reaction into a data pipeline:

1. Deploy a Cloud Storage-triggered `--gen2` function that logs the name of every new object in a data bucket and publishes a message to a Pub/Sub topic.
2. Upload a file to the bucket and confirm in Cloud Logging that the function fired and published.
3. Deploy a second, Pub/Sub-triggered function that consumes that topic and (for now) just logs the payload — you have now built a two-hop event chain.
4. Give both functions a dedicated service account with only the roles they need (`pubsub.publisher` for the first, `pubsub.subscriber`/invoker plumbing for the second), and confirm they still work — then try removing a role and observe the failure, seeing least privilege enforced end to end.

## 08. Data: BigQuery and Friends

Lesson: [08-data-bigquery.md](08-data-bigquery.md)

Build a small data plane and produce a training set:

1. Create a dataset and load a CSV/Parquet file from Cloud Storage into a partitioned, clustered BigQuery table.
2. Write a SQL query that assembles a labeled training table (joins, aggregates, a date filter) and observe the "bytes processed" estimate — then add a partition filter and watch it drop.
3. Train a `BOOSTED_TREE_CLASSIFIER` with BigQuery ML `CREATE MODEL` and run `ML.PREDICT` on a holdout slice.
4. Create a Pub/Sub topic with a direct BigQuery subscription, publish a few JSON messages with `gcloud pubsub topics publish`, and confirm they land in the table — you have now stood up streaming ingestion with zero pipeline code.

## 09. Vertex AI: Training and Pipelines

Lesson: [09-vertex-ai-training.md](09-vertex-ai-training.md)

Run a gated training pipeline:

1. Containerize a small training script, push it to Artifact Registry, and submit a `CustomContainerTrainingJob` on an A100 (or L4) — confirm it reads data from and writes a model to Cloud Storage.
2. Register the resulting model with `aiplatform.Model.upload` and assign it a `production` alias in the registry.
3. Write a two-component KFP pipeline (train → evaluate) with a `dsl.If` gate that only registers the model when the eval metric clears a threshold; compile and submit it as a `PipelineJob`.
4. Re-run the pipeline unchanged and observe **caching** skip the unchanged steps — then change a parameter and watch the affected steps re-execute.

## 10. Vertex AI: Prediction and Endpoints

Lesson: [10-vertex-ai-prediction.md](10-vertex-ai-prediction.md)

Serve one registered model two ways:

1. Deploy a model from the registry to an **Endpoint** with an L4 GPU, `min_replica_count=1`, `max_replica_count=3`, and call it with `endpoint.predict(...)`.
2. Deploy a *second* version of the model to the same endpoint with a small traffic percentage (a canary) and observe traffic splitting.
3. Run a **batch prediction** job over a BigQuery table with `model.batch_predict(...)`, writing results back to BigQuery, and query the output table.
4. Compare the two: note the always-on cost of the warm online endpoint versus the pay-per-job cost of batch, and decide which each of your use cases should use. Then delete the endpoint to stop it billing.

## 11. Vertex AI Generative AI and Gemini

Lesson: [11-vertex-generative-ai-gemini.md](11-vertex-generative-ai-gemini.md)

Build a grounded generative feature end to end:

1. `pip install google-genai`, then call `gemini-2.5-flash` via `genai.Client(vertexai=True, ...)` and print a response.
2. Add **grounding with Google Search** as a tool and compare the answer (and its citations) on a question about recent events.
3. Stand up a small **RAG** flow: put a few of your own documents in Cloud Storage, ingest them with the Vertex AI RAG Engine (or a simple embed-and-retrieve loop), and have the model answer strictly from that corpus.
4. Wrap the whole thing in a **Cloud Run** service with the API key in **Secret Manager** and authentication required, then hit it — you now have a deployed, grounded, secured generative endpoint that fits the rest of your system.

## 11b. Vertex AI Vector Search

Lesson: [11b-vertex-vector-search.md](11b-vertex-vector-search.md)

Build a retrieval layer end to end and feel the cost model:

1. Embed ~1,000 short documents with `text-embedding-005` (batch, `RETRIEVAL_DOCUMENT`) and write them as JSONL to Cloud Storage.
2. Create a **tree-AH** index and a small **brute-force** index over the same data; create a public index endpoint and deploy both.
3. Embed a handful of test questions (`RETRIEVAL_QUERY`) and call `find_neighbors` on both indexes. Compute **recall** of tree-AH against brute force, then raise `leaf_nodes_to_search_percent` and watch recall and latency both climb.
4. Wire the top-k results into a **Gemini** call (module 11's `google-genai` client) so the model answers strictly from the retrieved passages — a working RAG loop you built the retrieval half of yourself.
5. **`undeploy_index` and delete the endpoint when done** — then repeat the exercise using **pgvector on AlloyDB** and compare the effort, the query ergonomics (SQL filters!), and the cost of leaving each running.

## 12. Building an End-to-End ML System on GCP

Lesson: [12-end-to-end-ml-system.md](12-end-to-end-ml-system.md)

Assemble a minimal end-to-end slice:

1. In Terraform, provision the durable pieces: a data-lake bucket, a BigQuery dataset, a Pub/Sub topic with a BigQuery subscription, an Artifact Registry repo, and a least-privilege training service account. `terraform apply`.
2. Publish a few events to the topic and confirm they land in BigQuery; assemble a small training table with SQL.
3. Run a Vertex AI Pipeline that trains on that table, evaluates against a frozen set, and registers the model only if it passes — then deploy the registered version to an endpoint.
4. Add a Cloud Run service that calls Gemini with RAG over a couple of documents, and a Cloud Monitoring dashboard plus a Model Monitoring config on the endpoint. Step back and trace one request through every service — you have built the whole loop.

## 13. Cost, Monitoring, and Best Practices

Lesson: [13-cost-monitoring-mastery.md](13-cost-monitoring-mastery.md)

Close the loop on a system you have deployed:

1. Enable **billing export to BigQuery**, then run a query that breaks down the last 30 days of cost by your `component` label. Identify the single most expensive component.
2. Create a **budget** with alerts at 50/90/100% and, as a stretch, wire its Pub/Sub notification to a function that logs a warning.
3. Build a Cloud Monitoring **dashboard** for a serving endpoint showing request count, error rate, p95 latency, and GPU duty cycle, and add an **alerting policy** on p95 latency.
4. Enable **Vertex AI Model Monitoring** on a deployed model with your training data as the baseline, set a drift threshold on one feature, then send skewed inputs and confirm you get a drift alert. Reflect on what retraining trigger you would wire to that alert.

## 14. Secrets and Keys: Secret Manager and Cloud KMS

Lesson: [14-secrets-and-keys.md](14-secrets-and-keys.md)

Stand up the trust layer for the fraud-scoring serving path, keys and secrets both under your control:

1. Create a key ring `fraud-ring` in `us-central1`, then a symmetric `encryption` key `data-cmek` with a 90-day `--rotation-period`.
2. Grant the Cloud Storage service agent `roles/cloudkms.cryptoKeyEncrypterDecrypter` on `data-cmek`, then create a bucket `gs://myco-fraud-data` with `--default-encryption-key` pointing at it. Upload a file and confirm the object reports CMEK encryption.
3. Create a secret `fraud-provider-key` with `--replication-policy=user-managed --locations=us-central1`, add a value as version 1, then rotate by adding version 2. List versions and `access latest` to confirm it returns the new value; then `disable` version 1.
4. Grant `serving-sa` `roles/secretmanager.secretAccessor` on `fraud-provider-key` only, then deploy a Cloud Run service with `--set-secrets=/secrets/api-key=fraud-provider-key:latest` and confirm the container can read `/secrets/api-key` with no SDK call.
5. Schedule destruction of KMS key version 1, observe it enter `DESTROY_SCHEDULED`, then `restore` it within the window — proving the irreversibility only kicks in after the scheduled delay.

## 15. Observability: Cloud Monitoring, Logging, and Error Reporting

Lesson: [15-observability-monitoring-logging.md](15-observability-monitoring-logging.md)

Instrument the fraud-scoring endpoint end to end:

1. Add `google-cloud-logging` to the serving container and emit a structured `prediction` log per request with `latency_ms`, `model_version`, and `score` fields; deploy and confirm the fields appear as `jsonPayload` via `gcloud logging read`.
2. Create a distribution log-based metric over `jsonPayload.latency_ms` and a counter metric over `severity>=ERROR`, then build a dashboard from a config file charting p95 latency, error count, and the endpoint's `accelerator/duty_cycle`.
3. Create an email notification channel, then an alerting policy that fires when the error-count metric exceeds a threshold for five minutes — verify the policy references the channel id you just created.
4. Create a logging sink routing your `event="prediction"` logs to a BigQuery dataset, grant the sink's writer identity `bigquery.dataEditor`, and confirm rows land — this is the table module 13's Model Monitoring will read for drift.
5. Add an exclusion filter dropping `/healthz` logs, then open Error Reporting and confirm a deliberately-thrown exception in the container shows up as a single aggregated issue.

## 16. Streaming Data for ML: Pub/Sub and Dataflow

Lesson: [16-streaming-pubsub-dataflow.md](16-streaming-pubsub-dataflow.md)

Build a streaming feature pipeline for the fraud system:

1. Create a `transactions` topic and publish a handful of JSON transaction messages with `gcloud pubsub topics publish`, using `--ordering-key` set to the card id.
2. Add a **BigQuery subscription** (`--bigquery-table` + `--use-topic-schema`) and confirm raw events land in `fraud.raw_events` with zero code.
3. Write a small Beam pipeline that reads the topic, applies a **sliding window** (300s window, 60s period), counts transactions per card, and writes to a `fraud.card_velocity_5m` table; run it on Dataflow with `--enable-streaming-engine` and `--max-workers=5`.
4. Attach a **dead-letter topic** with `--max-delivery-attempts=5` to a pull subscription, publish a malformed message, and watch it land in the DLQ after retries.
5. Take a **snapshot**, publish more events, then `seek` back to the snapshot and confirm the events replay — you have just rebuilt features from history without re-emitting anything upstream. Finish by **draining** (not cancelling) the streaming job.

## 17. Vertex AI Feature Store, Experiments, and Metadata

Lesson: [17-vertex-feature-store-experiments.md](17-vertex-feature-store-experiments.md)

Wire feature management and tracking into the fraud pipeline:

1. Point a **feature group** at the `fraud.card_velocity_5m` BigQuery table (from module 16) with `FeatureGroup.create(source=FeatureGroupBigQuerySource(uri=..., entity_id_columns=["card"]))`, then register two features under it with `create_feature`.
2. Create a **Bigtable online store** with `create_bigtable_store`, create a **feature view** over the group with an hourly `sync_config` cron, run `fv.sync()`, and read a feature vector for one card with `fv.read([...])` (or `fetch_feature_values`).
3. Instrument a training run with **Vertex AI Experiments** — `log_params`, per-epoch `log_time_series_metrics`, final `log_metrics` — then run it twice with different hyperparameters and compare with `get_experiment_df`.
4. Run the training inside a **Vertex AI Pipeline** and inspect **ML Metadata lineage** to confirm the model version traces back to the BigQuery dataset that produced it.
5. Run a **Model Evaluation** on the registered version against a frozen eval file, add a **slice** by region, and wire the AUC into the pipeline's `dsl.If` promotion gate.

## 17b. GPU Capacity and Resilience

Lesson: [17b-gpu-capacity-and-resilience.md](17b-gpu-capacity-and-resilience.md)

Harden the fraud training and serving path against scarcity and outage:

1. Run `gcloud compute regions describe us-central1` and confirm your GPU and **Spot** quotas; identify one accelerator family from the 2026 list you'd actually have quota for.
2. Submit the fraud training `CustomJob` with `scheduling_strategy=FLEX_START` and observe it queue-then-run; compare against an on-demand submit in a busy region.
3. Add **SIGTERM-driven GCS checkpointing** and resume-on-start to the training code, switch the job to `SPOT`, and force-verify it resumes from a checkpoint after an interruption.
4. Recreate the model-artifact bucket as **dual-region** (`--location=nam4 --enable-turbo-replication`) and re-point the training output; note the RPO change.
5. Deploy the registered model to endpoints in **two regions** and sketch an **active-passive** vs **active-active** router in front of them — write down the RTO/RPO and monthly cost you're buying with each.
