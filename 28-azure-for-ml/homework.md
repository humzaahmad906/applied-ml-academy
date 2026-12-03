# Homework: Module 28, Azure for ML Engineers

One block per lesson. Read the lesson first, then do the task.

## 01. Azure Overview, Portal, and CLI

Lesson: [01-azure-overview.md](01-azure-overview.md)

Install the `az` CLI, run `az login`, and set your default subscription. Then, in one shell session: create a resource group named `rg-azureml-101` in `eastus2` with tags `project=learning` and `env=sandbox`; list the `Standard_NC` VM sizes available in that region and your current GPU core quota; and finally delete the resource group with `az group delete --name rg-azureml-101 --yes --no-wait`. You have now provisioned and torn down real Azure infrastructure entirely from the command line — the loop you will repeat thousands of times.

## 02. Identity and RBAC (Entra ID)

Lesson: [02-identity-and-rbac.md](02-identity-and-rbac.md)

Create a user-assigned managed identity `id-mlplatform` and a storage account. Assign the identity **Storage Blob Data Reader** scoped to that storage account, then try to assign it **only** Reader on the resource group and observe that it can *see* the account but not *read* the blobs — proving the control-plane/data-plane distinction to yourself. Finally, create an RBAC-mode Key Vault, store a secret, grant the identity `Key Vault Secrets User`, and confirm you did all of this without ever copying an access key into a file.

## 03. Compute: VMs and Scale Sets

Lesson: [03-compute-vms.md](03-compute-vms.md)

Check GPU quota in two regions with `az vm list-usage` and note where you actually have capacity. Then create an Azure Machine Learning compute cluster on an NC A100 SKU with `--min-instances 0 --max-instances 2 --tier LowPriority`, list it, and confirm it reports zero running nodes (and therefore near-zero cost) while idle. Bonus: read three real SKU strings such as `Standard_ND96isr_H100_v5`, `Standard_NC24ads_A100_v4`, and `Standard_NV36ads_A10_v5`, and write down what each letter and number means before checking your answer.

## 04. Storage: Blob and Data Lake

Lesson: [04-storage-blob-datalake.md](04-storage-blob-datalake.md)

Create a StorageV2 account with hierarchical namespace enabled. Create containers named `raw`, `curated`, and `datasets`, upload a small Parquet file to `datasets/demo/`, and set its tier to Cool. Then write and apply a lifecycle policy that tiers anything under `raw/` to Cool after 30 days and Archive after 180. Finally, grant your managed identity `Storage Blob Data Reader` on just the `datasets` container and read the Parquet file back with `DefaultAzureCredential` — confirming the whole path works with zero keys in your code.

## 05. Networking: VNet Basics

Lesson: [05-networking-vnet.md](05-networking-vnet.md)

Create a VNet with a `snet-compute` and a `snet-pe` subnet. Add a private endpoint for an existing storage account into `snet-pe` with `--group-id blob`, link a `privatelink.blob.core.windows.net` Private DNS Zone to the VNet, then set the account's public network access to Disabled. From a VM inside the VNet, resolve the blob endpoint name and confirm it returns the *private* IP and that data access still works — then try from outside the VNet and confirm it now fails. That contrast is the whole point of network isolation.

## 06. Containers: ACR, ACI, AKS

Lesson: [06-containers-aks.md](06-containers-aks.md)

Create a Standard ACR with the admin user disabled. Build a small serving image with `az acr build` from a simple `Dockerfile` (Python + your model-loading code). Grant your managed identity `AcrPull`, then run the image once on ACI as a smoke test and hit its endpoint. As a stretch goal, create an AKS cluster with a scale-to-zero GPU node pool (`--min-count 0`) plus a GPU taint, and confirm the pool shows zero nodes while idle — the same cost discipline you applied to training clusters, now for serving.

## 07. Serverless: Azure Functions

Lesson: [07-serverless-functions.md](07-serverless-functions.md)

Create a Flex Consumption Function app on Python with the platform managed identity attached. Write two functions: a blob-triggered one that logs the name and size of any file dropped under `scoring/inputs/` and writes a stub result to `scoring/outputs/`, and an HTTP-triggered one that accepts a JSON body and returns a canned prediction. Upload a test blob and confirm the trigger fires end to end. Then reason about which parts of your eventual ML system should be Functions (reactive glue) versus Azure ML compute (heavy lifting) — and write that boundary down.

## 08. Data Services

Lesson: [08-data-services.md](08-data-services.md)

Stand up the streaming front door and an online-lookup store: create an Event Hubs namespace with a `transactions` hub (8 partitions), and a Cosmos DB account with a `features/user` container. Write a tiny producer that pushes a few JSON events to the hub, and a reader that fetches a feature document from Cosmos by user id with `DefaultAzureCredential`. Then sketch, on paper, how a streamed transaction would flow from Event Hubs → bronze → Fabric feature pipeline → gold → Cosmos online store → a scoring endpoint. That flow is the data spine of the system you will assemble later.

## 09. Azure Machine Learning: Training

Lesson: [09-azure-ml-training.md](09-azure-ml-training.md)

Create a workspace and a scale-to-zero GPU compute cluster on an NC A100 SKU. Register a small versioned data asset pointing at a folder in your lake, define a curated-image environment, and submit a `command` job that trains a tiny model on that data with `mlflow.autolog()` enabled. Open the returned `studio_url`, watch the metrics stream, then register the resulting model to the registry and confirm you can trace it back to the job, environment, and data version that produced it.

## 10. Azure Machine Learning: Deployment

Lesson: [10-azure-ml-deployment.md](10-azure-ml-deployment.md)

Take the model you registered previously and deploy it as a `blue` managed online deployment with 100% traffic; invoke it with a sample request and confirm a prediction comes back. Then register a second model version, create a `green` deployment, and shift the traffic split to `{blue: 90, green: 10}` — a live canary — before rolling forward to 100% green or back to blue. Separately, create a batch endpoint over the same model and invoke it against a folder of inputs in your lake, confirming the outputs land in storage. You have now shipped the same model as both a real-time and a batch service.

## 11. Azure AI Foundry, OpenAI, and AI Services

Lesson: [11-azure-openai-ai-services.md](11-azure-openai-ai-services.md)

Create a Foundry resource and deploy both a chat model and an embedding model. Using the Azure AI Projects SDK with `DefaultAzureCredential`, send a chat completion and confirm it works with zero API keys. Then build a minimal RAG loop: create an Azure AI Search index, embed and index three short documents, and at query time retrieve the top matches and pass them as context to the chat model — observing how grounding changes the answer. Finally, decide for one task in your domain whether you would use a foundation model here or train a custom model on the Azure ML path, and justify the choice.

## 12. Building an End-to-End ML System on Azure

Lesson: [12-end-to-end-ml-system.md](12-end-to-end-ml-system.md)

Write a Bicep (or Terraform) template that provisions the platform foundation: a shared user-assigned managed identity, an HNS-enabled storage account with public access disabled, a Premium ACR, an RBAC-mode Key Vault, and an Azure ML workspace with managed-VNet isolation, plus a role assignment granting the identity Storage Blob Data Contributor. Deploy it to a `dev` resource group, then deploy the *same* template with `env=prod` parameters to a second group — proving reproducibility. Finally, draw the full reference architecture on one page and annotate each arrow with the service and the auth method (managed identity vs. Key Vault secret) it uses. If you can build and explain that diagram, you can build the system.

## 13. Cost, Monitoring, and Governance

Lesson: [13-cost-governance-mastery.md](13-cost-governance-mastery.md)

Instrument the platform you have been building. Create a metric alert on your online endpoint's latency and a monthly budget on its resource group with alerts at 80% and 100%. Set up an Azure ML model-monitoring schedule that compares live inputs to the training baseline and alerts on data drift. Write and assign an Azure Policy requiring a `project` tag on all resources, then try to create an untagged resource and watch it be denied. Finally, run through the mastery checklist against your own platform and write down every box you cannot yet tick — that list is your roadmap from working to mastered.

## 14. Secrets: Key Vault and Managed Identities

Lesson: [14-secrets-key-vault.md](14-secrets-key-vault.md)

Create an RBAC-mode vault with purge protection enabled. Store a secret, a key, and a self-signed certificate. Grant your managed identity **Key Vault Secrets User** (only), then read the secret back with `DefaultAzureCredential` and confirm you *cannot* read it after removing the role — proving data-plane RBAC works independently of any Owner/Contributor grant you hold. Delete the secret, then `recover` it from soft-delete. Finally, add a private endpoint and set public access to Disabled, and confirm a reader inside the VNet still works while an outside caller now fails.

## 15. Observability: Azure Monitor, Log Analytics, Application Insights

Lesson: [15-observability-monitor.md](15-observability-monitor.md)

Create a Log Analytics workspace and a workspace-based Application Insights. Add a diagnostic setting routing your online endpoint's logs and metrics into the workspace, send it some traffic, then write a KQL query that reports p95 latency in 5-minute buckets and another that counts errors by deployment. Create an action group with your email, a metric alert on latency > 500 ms, and a scheduled-query alert on an error spike — then trigger each and confirm you get notified. Finally, sketch how a single incident (latency spike) would be diagnosed by joining infra metrics, an App Insights trace, and a drift signal in the one workspace.

## 16. Messaging and Streaming: Event Hubs, Service Bus, Event Grid

Lesson: [16-messaging-streaming.md](16-messaging-streaming.md)

Stand up all three. Create an Event Hubs namespace with a `transactions` hub (8 partitions) and a `features-pipeline` consumer group. Create a Service Bus namespace with a `scoring-jobs` queue that has dead-lettering enabled and a 5-minute lock. Create an Event Grid system topic on your storage account and subscribe `BlobCreated` events under `datasets/` to deliver into the `scoring-jobs` queue. Now trace the flow: drop a blob under `datasets/`, watch Event Grid route the event into the Service Bus queue, and (bonus) wire a Functions Service Bus trigger that consumes it. Then write down, for three parts of your own ML system, which of the three services each event should use and why.

## 17. Azure ML Feature Store, Registry, and Data Assets

Lesson: [17-azure-ml-feature-store.md](17-azure-ml-feature-store.md)

Register the curated container as an identity-based datastore, then create a versioned `uri_folder` data asset over a training folder and confirm registering a new version leaves the old one intact. Stand up a feature store, define a `user` entity and a `user-txn` feature set, and backfill its offline store over a date window. Register a model from a prior job's output into the workspace registry, then create a shared registry and promote that exact artifact into it — and confirm a (second) workspace can reference `registry:reg-mlx-shared/models/fraud-detector:1`. Finally, trace one registered model back through its lineage to the feature-set versions and data-asset versions that produced it — that trace is what "reproducible ML" actually means.

## 17b. GPU Capacity and Resilience

Lesson: [17b-gpu-capacity-and-resilience.md](17b-gpu-capacity-and-resilience.md)

Run `az vm list-usage` in two regions and find the current limit and usage for one ND or NC family — note whether it is zero. File a quota-increase request for a GPU family (even a small one) and time how long approval takes. Create a capacity reservation group and a small reservation for a GPU size you have quota for, confirm it succeeds (or read the failure if capacity is unavailable), then **delete it immediately** so it stops billing. Stand up a Spot-tier compute cluster with `min-instances 0`, and sketch the checkpoint-and-resume logic your training script would need: where it writes checkpoints, how it finds the latest on restart, and what state (weights, optimizer, step, RNG) must be in the checkpoint for a resumed run to match an uninterrupted one. Finally, for one real endpoint, write down its target RTO and RPO, then decide whether it justifies active-passive or active-active behind Traffic Manager — and price the difference.
