# Course 9 build plan: Cloud and Kubernetes

Read `docs/agents/writer-rules.md` in full first. Then do only the lessons of your letter. Nothing in this course has been run, and writers do not run it either.

**No outputs in any lesson.** Each lab below becomes `> Run it yourself: <command>`, with what to look at and how to read each result, including the one where the method does not help. Hand sums and exercise answers stay.

## 1. Goal and size

At the end, the reader can take a trained model from a laptop to a cloud: package it, give it the smallest identity it needs, put it on a private network, run it on a managed service and on Kubernetes with GPUs, build everything from code, predict the bill, and delete it all.

**27 lessons, 4 of them projects**, from about 80 old ones: A. One machine (9.1 to 9.7), B. Cloud building blocks (9.8 to 9.16), C. Kubernetes (9.17 to 9.23), D. Managed ML (9.24 to 9.27).

### Decision: one cloud in full per lab, and the cloud changes

Three full versions of each lab made the old courses repeat. One cloud alone would hide the real differences. So:

- Each cloud lesson teaches the idea once, without a brand, then has a table **"Same idea, three names"** and a paragraph **"Where they truly differ"**.
- Each lab is complete in one cloud. The other two get a section **"The same in the other two"** of at most 350 words: the commands that change, and the one trap.
- **AWS** is full for the building blocks, project 2 and managed training: its parts are the most separate, so each idea is visible. **Azure** is full for managed endpoints (9.25), where endpoint and deployment are separate objects. **Google Cloud** is full for the optional cluster in 9.23 and the final project.
- One account is enough for every lab, through the short sections. With no account, the reader can still do every from-scratch script, 9.7, and 9.23 on a local `kind` cluster.

### Dropped, and why

Console tours, CLI cheat sheets and three "end to end" lessons (one final project instead). Warehouses, Glue, Dataflow, Data Factory, Fabric, Kinesis and Kafka in depth (Course 3). Vector search per cloud (7.6). Bedrock, Foundry and Gemini lessons (one section in 9.26; agent runtimes in Course 8). Feature stores, registries, drift monitors, pipelines (Course 10). Multi-region, disaggregated LLM serving (Course 11). Basic shell commands (Course 1).

## 2. Writers

All start at once and nobody waits. Projects rely on section 4, not on finished files.

A: 9.1, 9.2, 9.3. B: 9.4, 9.5. C: 9.6, 9.7. D: 9.8, 9.15. E: 9.9, 9.12. F: 9.10, 9.11. G: 9.13, 9.16. H: 9.14, 9.26. I: 9.17, 9.18. J: 9.19, 9.21. K: 9.20, 9.22. L: 9.24, 9.25. M: 9.23, 9.27.

## 3. Which lesson owns which idea

|Idea|Owner|
|---|---|
|Modes, processes, signals|9.1|
|SSH, tmux, systemd, disks|9.2|
|CIDR, routes, ports, DNS, TLS|9.3|
|Namespaces, cgroups, layers|9.4|
|Build cache, image size, GPU images, registries|9.5|
|Volumes, Compose, draining, workers|9.6|
|Regions, quotas, spot, GPU capacity|9.8|
|Policies, roles, trust, temporary credentials|9.9|
|Subnets, security groups, NAT, private endpoints|9.10|
|Storage types, classes, loading speed|9.11|
|Secrets, keys, workload identity|9.12|
|Queues, idempotency, events, functions|9.13|
|State, plan, apply, infrastructure drift|9.14|
|Price units, commitments, budgets, break-even|9.15|
|Control loop, core objects, rolling update|9.17|
|Requests, packing, taints, DRA, MIG, gangs|9.18|
|HPA, KEDA, node scaling, cold starts|9.19|
|Jobs, Kueue, TrainJob, all-reduce cost|9.20|
|Cluster probes, Gateway API, KServe, vLLM|9.21|
|Logs, metrics, traces, GPU metrics|9.22|
|Managed training, managed endpoints|9.24, 9.25|
|Managed or self-run, hosted models, renames|9.26|

**Owned elsewhere, link only:** KV cache, batching, cost per request (7.26); vector indexes (7.6); agent sandboxing (Course 8); Spark and streaming (Course 3); DDP and FSDP in PyTorch (Course 5); canary and shadow **as a decision**, model drift, CI/CD, incidents (Course 10); reliability, multi-region, strategy (Course 11). Here 9.17, 9.21 and 9.25 show only how traffic is split.

## 4. Shared code

All files live in `09-cloud-kubernetes/code/`. Importing one must never start work.

### `model_service/` (writer C, used by 9.16, 9.20, 9.21, 9.23, 9.24, 9.25, 9.27)

Logistic regression in NumPy on scikit-learn's bundled breast cancer data (569 rows, 30 features, no download). The infrastructure is the subject, so the model stays tiny. The baseline is the majority class.

|File|Contract|
|---|---|
|`model.py`|`train(out_path: str, epochs: int = 200, seed: int = 0, checkpoint_dir: str \| None = None) -> dict` writes the model as JSON and returns `{"accuracy": float, "baseline": float, "epochs_done": int}` on a held-out split. If `checkpoint_dir` holds a checkpoint, it resumes.|
||`load(path: str) -> dict` returns `{"weights": list, "bias": float, "mean": list, "scale": list, "version": str}`. JSON, not pickle: loading a pickle can run code.|
||`predict(model: dict, rows: list[list[float]]) -> list[float]` returns one probability per row.|
|`app.py`|FastAPI. `GET /live` returns 200 while the process runs. `GET /ready` returns 200 only after the model is loaded, else 503. `POST /predict` takes `{"rows": [[...30 numbers...]]}` and returns `{"predictions": [...], "version": "v1"}`.|
|`batch.py`|`score_file(model_path: str, in_path: str, out_path: str) -> int` reads JSON lines with `id` and `row`, writes `id` and `prediction`, returns the row count. Writes to a temporary name, then renames.|
|`Dockerfile`|One image. Default command serves on `PORT` (8080). `python model.py` and `python batch.py` also work in it. Runs as a non-root user.|

Settings come from the environment: `MODEL_PATH`, `MODEL_VERSION`, `PORT`, `CHECKPOINT_DIR`. Example: `predict(load("model.json"), [[0.0] * 30])`.

### Functions

|File (writer)|Function|Example|
|---|---|---|
|`iam_lab.py` (E)|`evaluate(policies: list[dict], action: str, resource: str, context: dict \| None = None) -> str`. Policies use the AWS JSON shape. Returns `"allow"`, `"explicit deny"` or `"implicit deny"`.|`evaluate([p], "s3:GetObject", "arn:aws:s3:::ml-data/a.csv")`|
|`cost_lab.py` (D)|`monthly_cost(items: list[dict]) -> dict`. Each item has `name`, `unit_price`, `units`. Returns cost per name plus `"total"`. Prices are always inputs.|`monthly_cost([{"name": "vm", "unit_price": 1.2, "units": 730}])` gives total 876.0|
||`break_even_requests(hourly: float, per_request: float, hours: float = 730) -> float`|`break_even_requests(1.2, 0.0004)` gives 2,190,000|
|`queue_lab.py` (G)|`class Queue(visibility: float, max_receives: int)` with `send(body, now)`, `receive(now) -> tuple[str, str] \| None` (receipt, body), `delete(receipt, now) -> bool`, and the list `dead`|`Queue(60, 3).receive(now=0)`|
|`scheduler_lab.py` (I)|`schedule(pods: list[dict], nodes: list[dict], policy: str = "pack", gang: bool = False) -> dict[str, str \| None]`. A pod has `name`, `cpu`, `gpu`, `group`. A node has `name`, `cpu`, `gpu`. Returns pod name to node name, or `None` if it waits.|`schedule(pods, nodes, "spread")`|
|`autoscaler_lab.py` (J)|`desired_replicas(current: int, metric: float, target: float, low: int, high: int, tolerance: float = 0.1) -> int`|`desired_replicas(4, 90, 60, 1, 20)` gives 6|

Only 9.16, 9.23 and 9.27 import Python functions across lessons. The others use only the image or the scripts of `model_service/`.

## 5. The lessons

Every cloud lab opens with **"What this can cost"**: what bills while idle, today's price with link and date, the cost if forgotten for 30 days, and a budget alert set first. It ends with **"Delete everything"**: commands in dependency order, then a listing that must come back empty.

### Part A. One machine

**9.1 Linux on a server**, `01-linux-on-a-server.md`, `code/permissions_lab.py`, 25/01, 25/02
- Open: a training job dies with "Permission denied" although the file is readable by "everyone", because a parent directory lacks `x`.
- Cover: users and ids, file and directory modes, umask, processes, signals, exit codes, open file limits.
- By hand: umask 027 turns 666 into 640 and 777 into 750. Then mode 0477: the owner can read but not write, although others can, because only the first matching class counts.
- Code: `can_access(uid, gids, path_entries, want)` that walks a path of toy inodes.
- Lab: a process that catches SIGTERM and saves state, then SIGKILL.
- Breaks: root ignores most mode checks.
- Done when: reader explains any refusal by walking the path.

**9.2 Remote work that survives**, `02-remote-work.md`, `code/sync_lab.py`, 25/03b
- Open: the laptop closes and a six-hour run ends. SIGHUP explains it.
- Cover: SSH keys, port forwarding, tmux against systemd, unit files, journald, timers, adding a disk safely, `nvidia-smi`.
- By hand: 200 GB at 100 Mbit/s is 16,000 s, about 4.4 hours. If 4 GB changed, 320 s.
- Code: block-wise sync in plain Python: hash fixed blocks, send changed ones. Then insert one byte at the front and see why rsync needs a rolling checksum.
- Lab: a systemd unit that fails at start. Predict the number of restarts from its settings, then check.
- Breaks: `mkfs` on the wrong disk, a bad `fstab` line, high GPU-Util with a slow job.
- Done when: a run survives a lost connection and a reboot.

**9.3 Networks**, `03-networks.md`, `code/network_lab.py`, 25/05, theory from 28/05
- Open: the service works with `curl localhost` and fails from outside. Test in order: listening address, firewall, route, name.
- Cover: CIDR, private ranges, routing by longest prefix, ports, TCP, DNS and TTL, TLS certificates, timeout against "refused".
- By hand: with routes 10.0.0.0/16, 10.0.1.64/26 and 0.0.0.0/0, address 10.0.1.77 takes the /26 (64 to 127) and 10.0.1.130 takes the /16. Then latency: at 80 ms round trip, a new TCP plus TLS 1.3 connection and one request take 3 trips, 240 ms, and a reused one 80 ms.
- Code: `route(address, table)` with bit masks, checked against `ipaddress`; a small DNS cache with TTL.
- Lab: break each layer and diagnose it.
- Done when: reader names the failing layer from the error.

**9.4 A container from Linux parts**, `04-container-from-scratch.md`, `code/mini_container.py`, `code/layers_lab.py`, 26/01, 26/02
- Open: "a container is a light virtual machine" cannot explain why `ps` on the host shows the container's process.
- Cover: namespaces (pid, mount, network, uts, user), cgroups v2, changing the root, copy-on-write layers, the shared kernel and what it means for safety.
- By hand: `cpu.max` of 50,000 in 100,000 µs. One thread with 200 ms of work runs 50 ms per period and finishes at 350 ms, not 200. Then layers: adding a 300 MB file and deleting it in the next layer leaves the image 300 MB bigger.
- Code: `mini_container.py` uses `os.unshare` (Python 3.12+, Linux only) and writes a cgroup limit. It needs a disposable Linux VM and is not a safe sandbox: say so. `layers_lab.py` runs anywhere: merge, whiteouts, copy on write.
- Breaks: memory limit and OOM kill, PID 1 ignoring signals.
- Done when: each common `docker run` flag maps to a kernel part.

**9.5 Images that build fast and stay small**, `05-images.md`, `code/build_cache_lab.py`, 26/03, 26/06b, 26/07
- Open: one changed line of Python rebuilds everything.
- Cover: Dockerfile, cache keys, `.dockerignore`, multi-stage builds, tags against digests, registries, CPU architecture (a Mac image on an x86 server), GPU images: the driver stays on the host, libraries in the image.
- By hand, example values: install 180 s, copy 2 s. Twenty edits cost 3,640 s in the wrong order and 40 s in the right one. Sizes: base 75, packages 900, compilers 600, app 5 MB gives 1,580 MB in one stage and 980 MB in two.
- Code: a build cache: each step's key hashes the parent key, the instruction and the copied files.
- Real tool: BuildKit, `docker history`, a CPU and a GPU Dockerfile (see section 6, items 1 and 2).
- Lab: compare three Dockerfiles on size, cold build and rebuild.
- Breaks: secrets left in a layer, `latest`, CUDA in the base image **and** in the wheels.
- Done when: reader predicts which steps rerun.

**9.6 Running a model service**, `06-running-a-service.md`, `code/model_service/`, 26/04, 26/05, 26/06
- Open: a deploy drops requests although each container is healthy.
- Cover: published ports and `0.0.0.0`, volumes, Compose, live against ready, workers, SIGTERM and draining, limits.
- By hand: 10 requests per second at 2 s each means 20 in flight, so the drain must allow for 20. Memory: 4 workers at 1.5 GB each plus 0.5 GB shared is 6.5 GB and dies at a 6 GB limit; 3 workers need 5 GB.
- Code: the shared service, file by file.
- Lab: load test with 1, 2 and 4 workers and a stop in the middle. Count failures with and without draining. Baseline: one worker.
- Breaks: a shell-form command that hides signals, writes inside the container, a pickle from a stranger.
- Done when: every lost request is explained.

**9.7 Project 1: ship one model as an image**, `07-project-model-image.md`, `code/project_image/`, 26/06, 26/homework
- Task: build, test, tag by digest, and run the shared service with Compose, with the model mounted, not baked in.
- Tests: starts without network, answers `/ready` only when loaded, same predictions as `model.predict`, stops cleanly, non-root, wrong input gives 422.
- Pass mark: every test passes from a clean clone. A blank form takes size, start time, and accuracy next to the majority baseline.

### Part B. Cloud building blocks

**9.8 Renting machines**, `08-renting-machines.md`, `code/spot_lab.py`, 25/03, 28/01, 28/03, 28/18b, 29/01, 29/03, 29/17b, 30/01, 30/03, 30/17b
- Open: a new account asks for one GPU machine and is refused. Quota, capacity and price are three different walls.
- Cover: regions, zones, accounts and projects; reading an instance name; GPU memory and network; on-demand, spot, reservations, scheduled capacity.
- By hand: a 10-hour job, 2 minutes per checkpoint, 5 interruptions, 6 minutes per restart, half an interval lost each time. Every 10 min: 12.9 h. Every 30 min: 12.4 h. Every 120 min: 15.7 h. At example prices of $4 and $1.20 per hour, the middle one costs $14.90 against $40. Young's rule with 120 minutes between interruptions, the square root of 2 x 2 x 120, says 22 minutes.
- Code: simulate random interruptions with a fixed seed and search for the best interval.
- Lab (AWS): one small CPU VM with a budget, no public SSH, stop and terminate, find what still bills.
- Differ: notice time before a spot stop, how quota is counted, Capacity Blocks against Dynamic Workload Scheduler.
- Breaks: spot for a long job without checkpoints may never finish.
- Done when: reader knows which wall refused them.

**9.9 Who may do what**, `09-identity.md`, `code/iam_lab.py`, 25/06, 28/02, 29/02, 30/02
- Open: `AccessDenied` in the cloud for code that works on the laptop, because the identity is different.
- Cover: principal, action, resource, condition; trust; temporary credentials; resource policies; organisation limits; cross-account.
- By hand: allow `s3:GetObject` on `ml-data/*`, deny on `ml-data/private/*`. Requests: `train/a.csv` is allowed, `private/b.csv` explicitly denied, `s3:ListBucket` implicitly denied: nothing allows it, and it needs the bucket's own ARN.
- Code: the evaluator with wildcards, deny first, a small set of conditions.
- Lab (AWS): give a job read on one prefix, test with the policy simulator, then find unused rights.
- Differ: AWS joins JSON policies; Azure assigns a role at a scope that is inherited; Google Cloud binds roles down a hierarchy, with separate deny policies.
- Breaks: a wide trust policy, `PassRole`, copying "FullAccess".
- Done when: reader predicts ten decisions.

**9.10 Private networks**, `10-private-networks.md`, `code/vpc_lab.py`, 28/05, 29/05, 30/05
- Open: a training job in a private subnet hangs on its first download.
- Cover: public and private subnets, stateful rules, NAT, private access to storage, private endpoints and their DNS, egress.
- By hand: 10.0.0.0/24 gives four /26 blocks of 64. AWS and Azure keep 5 addresses in each, so 59 remain. Google Cloud keeps 4, so 60. Then NAT: 10 TB at an example $0.045 per GB is $450, and four uncached epochs $1,800.
- Code: `can_connect(source, target, port, network)` that returns the first rule or route that blocks.
- Lab (AWS): private subnet, S3 gateway endpoint, no NAT. Prove the path.
- Differ: Google VPCs are global with regional subnets; AWS subnets live in one zone; Azure subnets span zones.
- Breaks: private endpoint without private DNS, too few addresses for pods.
- Done when: one packet is traced from job to bucket.

**9.11 Storage that feeds a GPU**, `11-storage.md`, `code/storage_lab.py`, 25/04, 28/04, 29/04, 30/04, 27/07
- Open: a GPU waits while a million small files arrive.
- Cover: object, block, file; flat keys; replace instead of edit; multipart; conditional writes; classes, versioning, lifecycle; durability against backup; packing, caches, FUSE mounts.
- By hand: 1,000,000 files of 100 KB, 20 ms each, 64 in parallel, 1 GB/s. Waiting is 312.5 s plus 100 s transfer. In 1,000 shards of 100 MB, waiting is 0.3 s.
- Code: a mini object store on disk with etags, versions and compare-and-write, plus the loading model above.
- Lab (AWS): files against shards from a VM in the same region. Keep the second epoch apart, because of caching.
- Differ: Azure's hierarchical namespace has real directories.
- Breaks: old versions and unfinished uploads still bill.
- Done when: reader can say when packing helps.

**9.12 Secrets and keys**, `12-secrets-and-keys.md`, `code/envelope_lab.py`, 28/15, 29/14, 30/14, 27/07
- Open: a deleted key is still in git history and in an image layer.
- Cover: no secret at all first (workload identity, OIDC), then a secrets manager, rotation with two valid versions, envelope encryption, audit.
- By hand: 1,000 objects, 100 GB in total. Changing the master key means wrapping 1,000 data keys of 32 bytes again, 32 KB of key material, not 100 GB.
- Code: envelope encryption with AES-GCM from the `cryptography` package. No homemade cipher. Add key ids and rotation.
- Lab (AWS): a CI job gets a short-lived role with no stored key; then narrow the trust condition to one repository and branch.
- Differ: what a "vault" holds, soft delete, how versions are named.
- Breaks: a base64 Kubernetes Secret, caching a rotated secret, deleting a key with data still under it.
- Done when: no long-lived key is left.

**9.13 Queues, events and functions**, `13-queues-and-functions.md`, `code/queue_lab.py`, 28/07, 28/17, 29/07, 29/16, 30/07, 30/16
- Open: a customer is billed twice, because a message arrived twice.
- Cover: why at-least-once is normal, visibility, retries with backoff and jitter, dead letters, idempotency, queue against topic against log, functions, cold starts, limits.
- By hand: work takes 90 s and visibility is 60 s, so a second worker can start the same message at 60 s. Then drain time: 1,200 waiting, 30 s each, 10 workers is 3,600 s; with 0.2 new per second it is 9,000 s.
- Code: `Queue` with time passed in, and an idempotent consumer.
- Lab (AWS): bucket event to queue to function; send a poison message and find it.
- Differ: Pub/Sub acknowledges per subscription; Service Bus against Event Hubs; function time limits.
- Breaks: a loop where a function writes to the bucket that triggers it.
- Done when: one delivery or five give the same end state.

**9.14 Infrastructure as code**, `14-infrastructure-as-code.md`, `code/mini_terraform.py`, 28/12b, 29/12, 30/12
- Open: nobody can rebuild the test setup, because it was made by hand.
- Cover: desired state, state file, plan, dependency graph, remote state and locking, modules, drift, import, secrets in state.
- By hand: state has a bucket and a role; the code has the bucket with a new tag, and a queue. The plan is one change, one add, one destroy.
- Code: plan and apply over a fake cloud, with topological order. Kill apply halfway and rerun.
- Lab (AWS): Terraform or OpenTofu for a bucket, role and budget; change it by hand and see whether the plan notices. Others: provider blocks only.
- Breaks: a rename that means destroy and create, a lost state file.
- Done when: reader spots a destroy in a plan.

**9.15 Reading a cloud bill**, `15-cloud-bills.md`, `code/cost_lab.py`, 25/07, 28/13, 29/13, 30/13
- Open: a small test left a surprising bill. Find it line by line.
- Cover: hours, GB-months, requests, egress; idle cost; tags; budgets that warn but do not stop; commitments; cost per useful unit.
- By hand: $1.20 per hour for 730 hours is $876. At $0.0004 per request, break-even is 2.19 million a month, about 0.83 per second. A commitment 40% cheaper pays only above 60% use.
- Code: the calculator, a sensitivity function, an anomaly rule on daily cost.
- Lab: fill it with today's official prices for one design in three clouds.
- Breaks: average use hides peaks.
- Done when: reader names a design's largest line.

**9.16 Project 2: private batch scoring**, `16-project-batch-scoring.md`, `code/project_batch/`, 28/11, 28/12, 28/12b
- Task (AWS, Terraform): files land in a bucket, a queue holds the work, containers score with `batch.score_file`, results land in another prefix. Private subnet, no NAT, one role per part, scale to zero.
- Local version first, with `Queue` and folders. Policies checked with `iam_lab.evaluate`.
- Without NAT, the image registry, logs and queue need private endpoints. These bill by the hour: compare with NAT.
- Tests: every row scored once in the output, even when a worker is killed or a message repeats; a bad file goes to the dead list; the role cannot read other prefixes.
- Compare with one plain VM and a cron job, on cost and failure. Say when that wins. Blank form: cost per million rows. Others: a mapping table.

### Part C. Kubernetes

**9.17 Kubernetes is a loop**, `17-kubernetes-is-a-loop.md`, `code/reconcile_lab.py`, 27/01
- Open: delete a pod and it returns. A start script cannot do that.
- Cover: the parts of a cluster; spec against status; labels; Pod, Deployment, Service, Namespace, ConfigMap; when not to use a cluster.
- By hand: 4 replicas, `maxSurge` 1, `maxUnavailable` 0. Never more than 5 pods, never fewer than 4 available.
- Code: controllers over an in-memory store; kill pods, change the image, let it converge. A missed event must do no harm.
- Lab: `kind` on a laptop, same steps with `kubectl`.
- Breaks: labels that match two Deployments; an image that never becomes ready.
- Done when: reader names the controller behind each change.

**9.18 Scheduling and GPUs**, `18-scheduling-and-gpus.md`, `code/scheduler_lab.py`, 27/02, 27/03, 27/04
- Open: 6 GPUs are free and a 4-GPU pod waits.
- Cover: requests against limits, filter and score, packing against spreading, taints, affinity, device plugin, GPU Operator, MIG and time slicing, DRA.
- By hand: two nodes with 4 GPUs; pods need 1, 1 and 4. Spreading leaves 3 and 3, so the last waits. Packing leaves 2 and 4, so it fits. Then gangs: two jobs of 6 one-GPU pods on 8 GPUs, placed in turns, hold 4 each and both wait forever.
- Code: the scheduler with both policies and all-or-nothing groups.
- Real tool: GPU pod spec, taints. Kubernetes' own gang scheduling is beta and opt-in in v1.38.
- Lab: fake GPU capacity on `kind` nodes, so no GPU is needed.
- Breaks: a taint keeps others out but does not pull GPU pods in; time slicing gives no memory protection.
- Done when: reader explains a Pending pod.

**9.19 Scaling up and down**, `19-autoscaling.md`, `code/autoscaler_lab.py`, 27/03
- Open: traffic doubles, CPU looks calm, the queue explodes.
- Cover: the HPA formula, tolerance, stabilization, choosing a metric, KEDA, scaling to zero, Cluster Autoscaler and Karpenter, what a cold start is made of.
- By hand: 4 replicas at 90 with target 60 gives 6. 6 at 30 gives 3. 4 at 63 stays 4, because 1.05 is inside the 0.1 tolerance. Cold start with example times: node 240 s, image 90 s, model 60 s is 390 s; at 20 requests per second over capacity, 7,800 wait.
- Code: a loop with delay. Compare CPU, queue length and requests in flight on the same traffic trace. Baseline: fixed replicas at the same cost.
- Lab: HPA on `kind` with the metrics server.
- Breaks: swinging, scaling on GPU utilisation, a maximum above the quota.
- Done when: reader can defend a metric.

**9.20 Batch jobs and training on a cluster**, `20-batch-and-training.md`, `code/kueue_lab.py`, 27/04, 27/05, 27/07
- Open: one person submits 50 jobs on Monday and everyone else waits.
- Cover: indexed Jobs, retries, suspension, borrowing and reclaim, priority, TrainJob against RayJob, `/dev/shm`, volumes for checkpoints, fast networks.
- By hand: teams A and B own 8 GPUs each. A runs three 4-GPU jobs (12, so 4 borrowed). B asks for 6; only 4 are free, so one whole job of A stops. Then all-reduce: 1 GB of gradients over 4 workers sends 1.5 GB each in a ring: 1.2 s at 10 Gbit/s, 0.12 s at 100. With 0.5 s of compute, efficiency is 29% or 81%.
- Code: admission with quota, borrowing and reclaim. Baseline: first come, first served.
- Lab: Kueue on `kind` with CPU quotas and the shared `model.py`; kill a pod and check that it resumes.
- Breaks: a job admitted while its nodes do not exist; retries that hide a bug.
- Done when: reader knows who gets the next GPU.

**9.21 Serving on Kubernetes**, `21-serving-on-kubernetes.md`, `code/probes_lab.py`, 27/06
- Open: a large model restarts forever: loading takes 150 s and liveness gives up after 3 x 10 s.
- Cover: the three probes; disruption budgets; Gateway API (not ingress-nginx, section 7) and split traffic; model files; KServe; vLLM; when a plain Deployment is enough.
- By hand: a startup probe of 30 x 10 s allows 300 s, enough for 150 s.
- Code: simulate probes, loading and a rolling update; count lost requests under four settings.
- Lab: shared service on `kind`, a broken version, `rollout undo`. A GPU version with vLLM as an optional part.
- Breaks: liveness that checks a database restarts everything at once.
- Done when: probes follow from the load time.

**9.22 Seeing what runs**, `22-logs-metrics-traces.md`, `code/metrics_lab.py`, 27/07, 28/16, 29/15, 30/15
- Open: the dashboard says p95 is 550 ms. No user had that.
- Cover: logs, metrics, traces, one request id; counters, histograms, labels and their cost; Prometheus, OpenTelemetry; GPU metrics with DCGM; alerts on symptoms; `kubectl` debugging order.
- By hand: replica A serves 900 requests at 100 ms, B 100 at 1,000 ms. The mean of the two p95 values is 550 ms; the true p95 is 1,000 ms. Then a histogram of 100 requests with 60, 90 and 98 at or under 0.1, 0.25 and 0.5 s: p95 is 0.25 + 0.25 x 5/8 = 0.406 s.
- Code: a histogram, merge, quantile, a burn-rate alert.
- Lab: break the service in four ways, find each from signals only.
- Breaks: a user id as a label; logs that cost more than the service.
- Done when: all four faults are found from signals.

**9.23 Project 3: train and serve on Kubernetes**, `23-project-train-and-serve.md`, `code/project_k8s/`, 27/08
- Main path on `kind`, CPU only: queued training Job writes a checkpoint and model to a volume; Deployment serves; HPA scales; second version gets part of the traffic; roll back.
- Before applying, predict placement with `schedule` and replicas with `desired_replicas`.
- Tests: kill training halfway and it resumes; kill a serving pod under load; bad image never takes traffic; quota holds.
- Optional cloud path: GKE with one small spot GPU pool, minimum zero. EKS and AKS as a table.
- Pass mark: no failed request in a rolling update under the stated load. Blank form for predicted and actual values.

### Part D. Managed ML

**9.24 Managed training**, `24-managed-training.md`, `code/managed_training/`, 28/09, 28/18b, 29/09, 30/09
- Open: a GPU VM trained for 3 hours and billed for 60.
- Cover: what the service adds, container contract, input modes, spot with checkpoints, several machines, when a VM or cluster is better.
- By hand: 2 TB at 1.25 GB/s takes 1,600 s; on an example $8 per hour machine that is $3.56 before the first step.
- Code: a local runner with the same folders and variables as the service, so the container is tested before paying.
- Lab (AWS): SageMaker AI with `ModelTrainer`, small CPU instance, shared image, one interrupted run. Azure Machine Learning command job and Agent Platform Serverless Training short.
- Differ: folder contract, scale to zero, how spot is asked for.
- Breaks: checkpoints saved to a local path that vanishes; a role that cannot write the output.
- Done when: one image trains in both places unchanged.

**9.25 Managed endpoints**, `25-managed-endpoints.md`, `code/endpoint_lab.py`, 28/10, 29/10, 30/10
- Open: a model used ten times a day bills for 24 hours.
- Cover: online, serverless, asynchronous, batch; endpoint against deployment; traffic split mechanism; authentication; timeouts and payload limits; scaling to zero.
- By hand: 50 requests per second at 0.12 s is 6 at once. At 4 per instance and 60% target, 6 / 2.4 is 2.5, so 3 instances. Azure quota: 10 instances of 4 cores need ceil(1.2 x 10) x 4 = 48 cores for some sizes.
- Code: simulate the four shapes on three traffic patterns; compute waiting time and cost with prices as inputs.
- Lab (Azure): managed online endpoint, blue and green, 10% to green, back again, delete. SageMaker AI and Agent Platform short.
- Differ: SageMaker AI real-time endpoints reach zero instances only with inference components, and cannot answer until one is back; check the other two.
- Breaks: deleting only part of the endpoint and deployment pair.
- Done when: each traffic pattern has a shape and an idle cost.

**9.26 Managed or your own, and which cloud?**, `26-choosing.md`, no script, 25/07, 28/06, 28/14, 29/06, 29/11, 30/06, 30/11
- Open: a team of three runs a cluster for one model.
- Cover: the ladder from function to container service (ECS, Container Apps, Cloud Run) to managed endpoint to cluster; hosted foundation models (Amazon Bedrock, Microsoft Foundry, Agent Platform); where the data already is; exit cost; skills.
- Worked decision with example numbers: managed costs $0.18 per hour more on 3 instances, $394.20 a month. Running it yourself takes 6 hours at $80, $480. Managed wins until about 3.7 instances, so from 4 the sum flips.
- Three cases: a nightly batch, a small API with rare traffic, twelve teams sharing GPUs. One must end with "stay where you are".
- A dated table of current names (from section 7), as the course's one place for renames.
- Done when: each case names the fact that would change it.

**9.27 Final project: one model, two ways**, `27-final-project.md`, `code/final_project/`, 28/12, 29/12, 30/12
- Task (Google Cloud, Terraform): the shared model on Cloud Run **and** either GKE or an Agent Platform endpoint. Same image, private storage, own service account, keyless CI login, budget.
- Predict first, in writing: cost with `monthly_cost`, replicas with `desired_replicas`. Then measure and explain the gap.
- Tests: identity cannot read other data; killed instance; idle hour; rebuild from nothing with one command; destroy leaves nothing behind.
- Pass mark: identical predictions on both, all tests pass, a cost report with formulas, a one-page choice. AWS and Azure as a mapping table.

## 6. Mistakes in the old material

1. `26/06b` full Dockerfile: the CUDA image has no Python, so `uv venv` uses an interpreter that uv downloads outside `/opt/venv`. Only the environment is copied, so its Python link breaks. The health check also needs `curl`, which nobody installs.
2. `26/06b`: says the base image's CUDA must match PyTorch. The usual Linux wheels bring their own CUDA libraries. The host driver is what must be new enough.
3. `26/06b`: "6.8GB" in a fake output block and "45 to 60%" smaller have no source.
4. `25/02`: says `Ctrl+C` sends the same signal as `kill`. It sends SIGINT; `kill` sends SIGTERM.
5. `25/04`: `cloud storage cp s3://...` is not a real command.
6. `27/02`: says managed clouds taint GPU nodes automatically. Check each cloud.
7. `27/03`: HPA "cannot scale to zero". Beta since Kubernetes 1.37.
8. `27/04`: a Pending pod "holds a scheduling slot". It reserves no node resources. The Kueue examples use the old `v1beta1` API.
9. `27/08`: serves a fine-tuned language model with KServe's `pytorch` format. Use a language model runtime. Its price of $25 to $30 per hour for 8 H100s has no source.
10. `27/07`: "35% utilized" and "$40k/month" are invented examples.
11. `28/09`, `28/11`, `28/18b`: `Estimator` and `PyTorch(...)` are from SageMaker Python SDK v2. Version 3 uses `ModelTrainer` and `ModelBuilder`.
12. `28/11`, `28/12`, `28/13`, `28/18`: build on Model Monitor and Clarify, now closed to new customers. `28/14`: Bedrock Agents is now "Classic" and closed to new customers.
13. `29/03`, `29/09`, `29/13`, `29/17b`: `LowPriority` clusters. Low-priority VMs in Azure Machine Learning were retired in March 2026. `Standard_NCADSH100v5` in `29/17b` does not look like a valid size name; check the size list.
14. `29/11`: "Azure AI Foundry" is now Microsoft Foundry.
15. Course 30: "Vertex AI" names changed in April 2026. `30/17` imports a `preview` SDK module; check it against SDK 2.x.
16. All three clouds: "up to 90% cheaper" for spot, with no source or date.

## 7. Facts to check

Looked up on 2026-12-23. "Search" means only a search result was read, so open the page. Open every page again when you write.

|Fact|Page|
|---|---|
|Kubernetes v1.38 released 16 December 2026. DRA partitionable devices stable. Gang scheduling beta since 1.37, opt-in|kubernetes.io/blog/2026/12/16/kubernetes-v1-38-release/|
|HPA scale to zero: beta in 1.37 (only the post title was seen)|kubernetes.io/blog|
|ingress-nginx: maintenance until March 2026, Gateway API advised (search)|kubernetes.io/blog/2025/11/11/ingress-nginx-retirement/|
|Kueue `v1beta2` served and stored since 0.16 (search)|kueue.sigs.k8s.io/docs/reference/kueue.v1beta2/|
|Kubeflow Trainer 2.2; TrainJob at `trainer.kubeflow.org/v1alpha1` (search)|trainer.kubeflow.org|
|AWS: Model Monitor, Clarify, Debugger, Ground Truth, Bedrock Agents Classic and Kendra closed to new customers from 30 July 2026|aws.amazon.com/about-aws/whats-new/2026/06/aws-service-availability/|
|App Runner closed to new customers; ECS Express Mode is the advised path (search)|docs.aws.amazon.com/apprunner/latest/dg/apprunner-availability-change.html|
|SageMaker Python SDK v3 classes (search). Check imports, spot and checkpoint arguments|sagemaker.readthedocs.io|
|Real-time endpoints to zero need inference components (search)|docs.aws.amazon.com/sagemaker/latest/dg/endpoint-auto-scaling-zero-instances.html|
|Azure Machine Learning keeps its name. Managed online endpoints are current; 20% extra quota for some sizes|learn.microsoft.com/azure/machine-learning/concept-endpoints-online|
|Azure ML SDK v1 support ended 30 June 2026; prompt flow ends 20 April 2027; low-priority retired 31 March 2026 (search, from copies of the notices)|learn.microsoft.com|
|Azure AI Foundry is now Microsoft Foundry (search)|learn.microsoft.com/azure/foundry/what-is-foundry|
|Linux Consumption plan for Functions retires 30 September 2028; use Flex Consumption (search)|learn.microsoft.com/azure/azure-functions/consumption-plan|
|Google: Vertex AI is now **Agent Platform** (full name Gemini Enterprise Agent Platform). Training: Agent Platform Serverless Training, Managed Training Clusters. Prediction: Agent Platform Inference and Endpoints.|docs.cloud.google.com/gemini-enterprise-agent-platform/release-notes|

Not checked, so each writer must: every price; quota defaults; spot notice times; NAT and private endpoint prices; reserved addresses per subnet; function time limits; whether Agent Platform and Azure managed endpoints can reach zero; Cloud Run GPU types; cluster fees of EKS, AKS and GKE; Terraform and OpenTofu licences; Capacity Blocks and Dynamic Workload Scheduler rules; whether S3 bucket names are still always global; Container Toolkit and GPU Operator install steps; KServe and vLLM versions and runtimes; `os.unshare` in current Python.
