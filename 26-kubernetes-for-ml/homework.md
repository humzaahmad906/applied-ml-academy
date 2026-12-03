# Homework: Module 26, Kubernetes for ML

One block per lesson. Read the lesson first, then do the task.

## 01. Kubernetes Fundamentals for ML

Lesson: [01-kubernetes-fundamentals-for-ml.md](01-kubernetes-fundamentals-for-ml.md)

1. Create a small cluster (GKE Autopilot, EKS, or a local `kind`/`minikube` cluster) and run `kubectl get nodes` to confirm `kubectl` is wired up.
2. Write a Deployment for any HTTP container (even `nginx`) with `replicas: 3`, apply it, and watch the three pods appear with `kubectl get pods -w`.
3. Delete one pod with `kubectl delete pod <name>` and watch the Deployment controller immediately recreate a replacement — self-healing in action.
4. Add a `Service` in front of it and, from another pod (`kubectl run tmp --rm -it --image=busybox -- sh`), `wget -qO- http://<service-name>` to confirm service discovery by name works.
5. Create a `team-a` namespace, attach a `ResourceQuota` capping it at 2 CPUs, and try to deploy something that requests 4 — watch the pod fail to schedule, and read the reason in `kubectl describe`.

## 02. GPUs on Kubernetes

Lesson: [02-gpus-on-kubernetes.md](02-gpus-on-kubernetes.md)

1. On a cluster with at least one GPU node, run the `kubectl get nodes -o custom-columns=...nvidia\.com/gpu` command to confirm GPUs are advertised. If they are not, the device plugin or GPU Operator is not installed.
2. Submit the `gpu-train` pod above (swap in a container that runs `nvidia-smi`), then `kubectl logs gpu-train` to confirm the GPU is visible inside the container.
3. Request `nvidia.com/gpu: 8` on a cluster that only has single-GPU nodes and watch the pod sit `Pending`; run `kubectl describe pod` and read the "insufficient nvidia.com/gpu" event.
4. Enable time-slicing with a ConfigMap advertising `replicas: 2`, then schedule two GPU pods onto a single physical GPU and confirm both run (and note there is no memory isolation between them).
5. Create an autoscaling GPU node pool with `--min-nodes=0`, submit one GPU job, watch a node appear; delete the job and watch the pool scale back to zero.

## 03. Scheduling and Autoscaling

Lesson: [03-scheduling-and-autoscaling.md](03-scheduling-and-autoscaling.md)

1. Deploy a CPU-bound HTTP service, attach the CPU-based HPA above, then drive load (`hey` or `ab`) and watch `kubectl get hpa -w` add replicas, then scale back down when load stops.
2. Set a pod's memory limit deliberately low, run a workload that exceeds it, and observe the `OOMKilled` status in `kubectl describe pod`. Then do the same for CPU and observe throttling instead of a kill.
3. Stand up a KEDA `ScaledObject` with `minReplicaCount: 0` against a queue, push messages, and watch pods scale from zero; drain the queue and watch them return to zero.
4. Enable node autoscaling with a floor of zero on a GPU pool, submit a GPU job, and time how long a node takes to appear — that number is your cold-start budget.
5. Compare: expose vLLM's `num_requests_waiting` metric to HPA and scale on it; note how much better it tracks real load than CPU utilization does.

## 04. Batch Training and Queues

Lesson: [04-batch-training-and-queues.md](04-batch-training-and-queues.md)

1. Submit an indexed Job with `completions: 10, parallelism: 3` that prints `$JOB_COMPLETION_INDEX`, and confirm each pod processes a distinct shard.
2. Install Kueue, define a ClusterQueue with a small GPU quota, and submit more GPU jobs than the quota allows — watch some get `Admitted` and others wait `Suspended` in `kubectl get workloads`.
3. Create two ClusterQueues in a cohort, leave one idle, and submit a large job to the other; confirm it *borrows* the idle quota. Then submit to the idle queue and watch preemption reclaim it.
4. Reproduce the gang deadlock: on a 4-GPU cluster, submit two 3-GPU distributed jobs with the default scheduler and watch both stick partially scheduled. Then reschedule them through Volcano with `minAvailable` and confirm the deadlock is gone.
5. Add a high-priority `PriorityClass` to an interactive job and a low one to a batch sweep; fill the cluster with the sweep, submit the interactive job, and watch preemption make room.

## 05. Distributed Training

Lesson: [05-distributed-training.md](05-distributed-training.md)

1. Install Kubeflow Trainer, apply a small 2-node `TrainJob` running a toy DDP script, and confirm from the logs that all ranks join and the world size matches `numNodes * numProcPerNode`.
2. Break gang scheduling on purpose: request more GPUs than the cluster has for a 4-worker job and watch it hang partially scheduled. Then route it through Kueue/Volcano and confirm all-or-nothing admission.
3. Set `NCCL_DEBUG=INFO` on a multi-node run and read which transport NCCL selects between pods — identify whether it is using the fast fabric or falling back to sockets.
4. Reproduce the `/dev/shm` failure: run a DataLoader with many workers without the tmpfs mount, watch it hang or error, then add the `emptyDir: {medium: Memory}` mount and confirm it fixes it.
5. Convert the same training to a KubeRay `RayJob` with `shutdownAfterJobFinishes: true` and compare the developer experience against the TrainJob version.

## 06. Serving Models

Lesson: [06-serving-models.md](06-serving-models.md)

1. Serve a small model as a raw Deployment + Service with both a startupProbe and readinessProbe. Deliberately omit the startupProbe on a slow-loading model and watch the liveness-probe kill loop; add it back and confirm the pod stabilizes.
2. Install KServe and deploy the same model as an `InferenceService`; compare how much YAML you wrote versus the manual version, and hit the standard prediction endpoint.
3. Deploy an LLM with a vLLM runtime under KServe, then load-test it and expose vLLM's `num_requests_waiting` metric to the autoscaler; confirm replicas track queue depth, not GPU-util.
4. Do a canary: deploy v2 with `canaryTrafficPercent: 20`, send traffic, verify roughly 20% hits v2, then promote to 100% — and practice an instant rollback by setting it back to 0.
5. Read the KServe serverless vs raw-mode docs and decide, for one small model and one LLM, which mode each should use and why.

## 07. Storage, Data, and Observability

Lesson: [07-storage-data-and-observability.md](07-storage-data-and-observability.md)

1. Create a `ReadWriteOnce` PVC, mount it in a Job that writes a checkpoint file, delete the Job, and confirm a new pod can re-read the file — then try to mount it from pods on two different nodes and observe the RWO restriction.
2. Mount an S3 or GCS bucket via the CSI driver into a pod, `ls` the dataset from inside the container without copying it, and note the mount options for the local cache.
3. Store a token in a Secret, consume it as an env var, then reconfigure the pod to use workload identity instead and confirm it authenticates with no stored key.
4. Install `kube-prometheus-stack`, open Grafana, and find the built-in cluster dashboards — note that none of them show GPU utilization.
5. Deploy the DCGM exporter (or confirm the GPU Operator did), import a DCGM Grafana dashboard, run a GPU job, and watch SM activity and memory climb. Leave a GPU node idle and confirm the dashboard shows the waste.

## 08. Project: Train and Serve on Kubernetes

Lesson: [08-project-train-and-serve-on-k8s.md](08-project-train-and-serve-on-k8s.md)

1. Stand up the cluster foundation (three node pools, GPU Operator, namespace + quota) and confirm `kubectl get nodes` shows the pools and the H100 pool at zero nodes.
2. Run the full fine-tune as a queued TrainJob; watch Kueue admit it, the H100 pool scale up, checkpoints appear in the bucket, and the pool drain back to zero when done.
3. Serve the checkpoint via KServe with a warm floor, hit the endpoint, then load-test it and confirm the serving pool autoscales.
4. Train a v2, canary 10% of traffic to it, compare metrics, and practice both a promotion and a rollback.
5. Build the GPU-utilization-vs-cost Grafana dashboard and use it to answer: did the training pool stay busy, does serving track load, and is any GPU idle or erroring? Write down one optimization the dashboard reveals.
