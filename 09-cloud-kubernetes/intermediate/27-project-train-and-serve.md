# 9.27 Project 4: Train and Serve on Kubernetes

It is easy to put a model on Kubernetes and see it answer once. Then somebody deploys version two during the day, and a few users get errors. A node restarts, and six hours of training start again from zero.

None of this shows in a demo. It shows when something is stopped, killed or replaced while the system is busy. In this project you build the whole path, from a queued training job to two versions behind one door. Then you break it on purpose, under traffic, and count what was lost.

**You need:** lessons 9.7 and 9.19 to 9.26, Docker, `kubectl`, [`kind`](https://kind.sigs.k8s.io/docs/user/quick-start/), and Python with `pytest`. **Time:** about a day. **Cost:** none. The main path runs on your own computer, without a GPU. An optional part at the end uses Google Cloud and costs money.

The code is in [`code/project_k8s/`](../code/project_k8s/). **No part of it has touched a cluster yet.** The Python was tried on toy input only. So the report at the end is a blank form.

## The task

| Part | What you build | Lesson |
|---|---|---|
| Train | two queued jobs that write checkpoints and models to a volume | [9.22](22-batch-and-training.md) |
| Serve | one Deployment per version, with probes and a drain | [9.23](23-serving-on-kubernetes.md) |
| Scale | an autoscaler on processor use | [9.21](21-autoscaling.md) |
| Split | one gateway that sends a share of the traffic to version two | [9.23](23-serving-on-kubernetes.md) |

The model is the small one from [lesson 9.7](../beginner/07-running-a-service.md), in one image.

## The pass mark

The **stated load** is 20 requests per second, sent on a fixed schedule, without retries. Write the bar down before you build:

| Check | Bar |
|---|---|
| Quota | two training jobs never run at the same time |
| Stopped training | continues from a checkpoint, and ends with exactly the same model |
| Rolling update under load | **0** failed requests of 3,600 |
| Image that does not exist | gets no traffic, 0 failed requests |
| One serving pod deleted under load | 0 failed requests |
| One serving pod crashes under load | losses end within 10 seconds |
| 10% of the traffic to v2, then back | the share fits 10%, and after the return v2 gets nothing |

Only a crash may lose requests. Step 5 explains why.

## Step 1: Start the cluster

```bash
docker build -t model-service:1.0.0 code/model_service
cd code/project_k8s
mkdir -p shared
kind create cluster --config cluster.yaml
kind load docker-image model-service:1.0.0 --name ama
```

`cluster.yaml` asks for one control plane and two workers. Each is a container. Give Docker about 4 processors and 8 GB of memory.

Next come a queue, a source of processor numbers for the autoscaler, and a gateway.

```bash
kubectl config use-context kind-ama
GH=https://github.com
kubectl apply --server-side -f $GH/kubernetes-sigs/kueue/releases/download/v0.21.2/manifests.yaml
kubectl apply -f $GH/kubernetes-sigs/metrics-server/releases/download/v0.9.2/components.yaml
kubectl apply --server-side -f $GH/envoyproxy/gateway/releases/download/v1.10.1/install.yaml

kubectl patch -n kube-system deployment metrics-server --type=json \
  -p '[{"op":"add","path":"/spec/template/spec/containers/0/args/-","value":"--kubelet-insecure-tls"}]'

for d in kueue-system/kueue-controller-manager kube-system/metrics-server envoy-gateway-system/envoy-gateway; do
  kubectl wait -n ${d%/*} deployment/${d#*/} --for=condition=Available --timeout=5m
done
```

The versions are the current ones on 23 December 2026. `kind` 0.33 starts Kubernetes 1.37, which all three support. The patch tells the metrics server not to check the certificates of the nodes. Its own page allows this [for testing only](https://github.com/kubernetes-sigs/metrics-server).

**The shared folder.** Both workers mount the folder `shared/` of your computer, and `base.yaml` offers it to the pods as a volume. So a pod finds the model on either node. A real cluster needs a file share or a bucket, as in lesson 9.14.

## Step 2: Predict

Do this before you apply anything.

### How many pods?

Every request burns 50 ms of processor time (`WORK_MS`), so 20 requests per second need

$$
20 \times 0.050 = 1.0 \text{ core}
$$

Each pod asks for 0.5 core, and the autoscaler aims at 60% of that. It starts at 2 pods. Each then uses 0.5 core, which is 100%:

$$
\left\lceil 2 \times \frac{100}{60} \right\rceil = \lceil 3.33 \rceil = 4
$$

With 4 pods, each is at 50%. The ratio $50/60 = 0.83$ is outside the tolerance of 0.1, so the rule is asked again: $\lceil 4 \times 0.83 \rceil = 4$. It stays. **Prediction: 4 pods.**

How sure is that? The web server needs processor time too. Suppose that a request costs 62 ms in total. That is 1.24 cores, or 124% for each of 2 pods, and $\lceil 2 \times 124/60 \rceil = \lceil 4.13 \rceil = 5$. But if 4 pods were already running, each would be at 62%, inside the tolerance, and nothing would change. Above 60 and up to 66 ms, both 4 and 5 are stable, and the past decides which one you see.

```bash
python predict.py --rate 20 --cost-ms 50
python predict.py --rate 20 --cost-ms 62
```

`settle` repeats `desired_replicas` from lesson 9.21 until the number stops changing.

### Which node?

`predict.py --cluster` reads your nodes, subtracts what running pods have requested, and hands the rest to `schedule` from lesson 9.20 with the policy "spread".

By hand, with example values: worker A has 3.4 cores free and worker B has 4.0. Each new pod goes where it leaves the node less full.

| Pod | A would be | B would be | Goes to |
|---|---|---|---|
| 1 | 0.5 / 3.4 = 15% | 0.5 / 4.0 = 13% | B |
| 2 | 15% | 1.0 / 4.0 = 25% | A |
| 3 | 1.0 / 3.4 = 29% | 25% | B |
| 4 | 29% | 1.5 / 4.0 = 38% | A |

Two on each. Compare only the **number per node**, not the names. The real scheduler has more rules than ours. For example, it [spreads the pods of one Deployment](https://kubernetes.io/docs/concepts/scheduling-eviction/topology-spread-constraints/) by default.

One warning about `kind`: each worker reports *all* processors of your computer as its own. With 4 processors, the cluster believes that it has 8, so everything fits on paper while the pods share the same 4.

## Step 3: Train through the queue

`base.yaml` creates a queue with room for 1 CPU, and each training job asks for exactly 1. So the second job has to wait. Three details in `train.yaml` matter:

```yaml
metadata:
  labels:
    kueue.x-k8s.io/queue-name: training
spec:
  backoffLimit: 4
  podReplacementPolicy: Failed
```

**The label** hands the job to Kueue. [Kueue then suspends it](https://kueue.sigs.k8s.io/docs/tasks/run/jobs/) and starts it when there is room. Without the label, the job starts at once and ignores your quota, and nothing warns you.

**`podReplacementPolicy: Failed`** prevents an ugly race. By default, a Job [creates the new pod as soon as the old one begins to stop](https://kubernetes.io/docs/concepts/workloads/controllers/job/#pod-replacement-policy). For a while, two pods would train on the same checkpoint file. With `Failed`, the new one waits until the old one is gone.

**`backoffLimit: 4`**: a deleted pod counts as a failure. On spot machines, a small number can end a healthy job.

### What should a stop cost?

`model.py` writes a checkpoint every 10 epochs. In the test, an epoch takes about 0.5 s. A stop just before the next checkpoint loses 9 finished epochs, so $9 \times 0.5 = 4.5$ s of work, plus the time to start a new pod. Without checkpoints, a stop at epoch 190 would lose $190 \times 0.5 = 95$ s.

"It resumed" is not enough. The test trains a **twin** with the same seed and no stop, and demands the same file, number for number. This model can promise that: each step depends only on the weights, and JSON keeps every digit of them. If your own training uses momentum or a learning rate schedule, those belong in the checkpoint too. The twin test finds out if you forgot one.

## Step 4: Serve, and open one door

```bash
python lab.py up
python lab.py load 20 30
```

`up` applies the base, trains both versions and starts them. `load` sends traffic from *inside* the cluster and shows a summary: sent, lost, the reasons, and how many answers came from each version. From outside, `kubectl port-forward` could add losses of its own.

In `serve.yaml`, these numbers must fit together:

| Setting | Value | Why |
|---|---|---|
| `maxUnavailable` | 0 | never fewer ready pods than wanted |
| `startupProbe` | 60 tries, 1 s apart | up to 60 s to load before a restart |
| `DRAIN_SECONDS` | 10 | keep answering until the gateway knows |
| `terminationGracePeriodSeconds` | 30 | more than the drain plus the longest request |

There is no `replicas` line. If the file said 2, every `kubectl apply` would push the number back to 2, against the autoscaler.

`gateway.yaml` holds the door. The route has two targets with weights, 100 and 0 at the start. Its policy sets two more things:

```yaml
retry: {numRetries: 0}
timeout:
  http: {connectionIdleTimeout: 2s}
```

**No retries**, because a gateway that quietly tries again would hide the losses that we want to count. **The idle time** solves a problem named in lesson 9.7: Uvicorn closes a quiet connection after 5 seconds, while the gateway [would keep it for an hour](https://gateway.envoyproxy.io/docs/api/extension_types/#httptimeout). A request sent at that moment is lost. So the gateway must let go first.

## Step 5: Break it

> Run it yourself: `python -m pytest test_cluster.py -v -s` (from `code/project_k8s/`)

The tests train again and then attack the service while traffic runs. Each one checks that the traffic lasted longer than the experiment. Otherwise "0 lost" could mean that nobody was asking.

**Rolling update.** The load runs for 180 seconds, so $20 \times 180 = 3{,}600$ requests, while every pod of v1 is replaced. If some are lost, look at the reason and the time:

- *"status 503" while a pod stops:* the gateway still sent to a pod that was closing. The drain is too short.
- *Losses when a new pod appears:* it said "ready" too early.
- *Single losses at random times, also without an update:* suspect the idle connections.

**An image that does not exist.** The Deployment starts one extra pod, the image is missing, and the pod never becomes ready. With `maxUnavailable: 0`, no old pod may leave before that. So the update hangs, and users notice nothing. `kubectl rollout undo` ends it.

**A deleted pod and a crashed pod** sound alike and are not. With `kubectl delete pod`, the program gets SIGTERM, and the cluster tells the gateway at the same moment. The pod answers for 10 more seconds, so nothing should be lost. For the crash, `lab.crash` kills the container on its node without a warning. Now somebody has to *notice*. With 4 pods, each gets $20/4 = 5$ requests per second. If it takes 2 seconds (an example) until the gateway stops sending there, about $5 \times 2 = 10$ requests fail, plus those that were inside. No drain can help a dead program. Only a retry can. A prediction is safe to repeat, so in production you would turn retries on.

**The split.** Of 1,200 requests, 10% should reach v2: 120. The gateway picks at random for each request, so the count varies. Its standard deviation is

$$
\sqrt{1200 \times 0.1 \times 0.9} = \sqrt{108} = 10.4
$$

Three of those are 31, so the test accepts 89 to 151. This shows that the *split* works. It does not show that v2 is *better*. Lesson 10.22 (A canary with a stop rule) makes that decision.

### The baseline

Compare with the simple way: in a copy of `serve.yaml`, set `DRAIN_SECONDS` to 0 and point the readiness probe at `/live`. Run the rolling update test again, five times. If it still loses nothing, then your cluster is too fast or your load too small to show the difference, and you cannot claim that the settings helped.

## Step 6: Write the report

| | Predicted | Actual |
|---|---|---|
| Pods of v1 at 20 requests per second | fill in | fill in |
| Processor time per request, ms | 50 plus: fill in | fill in |
| Serving pods on each worker | fill in | fill in |
| Epochs lost by the stop | fill in | fill in |
| Failed requests: rolling update | 0 | fill in |
| Failed requests: deleted pod | 0 | fill in |
| Failed requests: crash, and for how long | fill in | fill in |
| Answers from v2 at 10% of 1,200 | 89 to 151 | fill in |
| Failed requests: update without drain, five runs | fill in | fill in |

Get the real processor use with `kubectl top pod -n ama`, divided by the requests per second of that pod. Then explain the largest gap, and name what you could not test on one computer.

## Optional: a GPU pool that costs nothing while idle

### What this can cost

Prices for `us-central1`, read on 23 December 2026:

| Part | Price | Forgotten for 30 days (720 h) |
|---|---|---|
| [Cluster fee](https://cloud.google.com/kubernetes-engine/pricing) | \$0.10 per hour | \$72.00 |
| [`e2-standard-2`](https://cloud.google.com/products/compute/pricing/general-purpose), for system pods | \$0.06701 per hour | \$48.25 |
| [`g2-standard-4` spot](https://cloud.google.com/spot-vms/pricing) with one L4 GPU | \$0.42302 per hour | \$304.57 if it never scales down |

Disks and traffic come on top. A credit of \$74.40 a month covers the fee of one zonal cluster. **Set a budget alert first** (lesson [9.10](../beginner/10-identity.md)), and check your GPU quota (lesson 9.9). `kubectl` reaches GKE only with a [small plugin](https://docs.cloud.google.com/kubernetes-engine/docs/how-to/cluster-access-for-kubectl): `gcloud components install gke-gcloud-auth-plugin`.

```bash
gcloud container clusters create ama-gpu --location=us-central1-a \
  --machine-type=e2-standard-2 --num-nodes=1
gcloud container node-pools create gpu --cluster=ama-gpu --location=us-central1-a \
  --machine-type=g2-standard-4 --accelerator=type=nvidia-l4,count=1,gpu-driver-version=default \
  --spot --num-nodes=0 --enable-autoscaling --min-nodes=0 --max-nodes=1
kubectl config current-context
```

The last line must name the new cluster. Now ask for one GPU and watch the pool:

```bash
kubectl apply -f - <<'EOF'
apiVersion: batch/v1
kind: Job
metadata: {name: gpu-hello}
spec:
  backoffLimit: 2
  template:
    spec:
      restartPolicy: Never
      containers:
        - name: hello
          image: ubuntu:24.04
          command: ["/usr/local/nvidia/bin/nvidia-smi"]
          env: [{name: LD_LIBRARY_PATH, value: /usr/local/nvidia/lib64}]
          resources: {limits: {nvidia.com/gpu: 1}}
EOF
kubectl get nodes --watch
```

How to read it: the pod is Pending, a node appears, the pod runs, and later the node goes away. The time from "apply" to "running" is the cold start of lesson 9.21. If no node comes, `kubectl describe pod` tells you whether quota or missing spot capacity stopped it. If the node stays, find the system pod that landed on it. GKE [adds a taint to GPU nodes](https://docs.cloud.google.com/kubernetes-engine/docs/how-to/gpus) to prevent that, but only when the cluster also has a pool without GPUs.

### The same in the other two

| | GKE | EKS | AKS |
|---|---|---|---|
| Fee per hour | \$0.10 | [\$0.10](https://aws.amazon.com/eks/pricing/), \$0.60 for old versions | a [free tier](https://azure.microsoft.com/en-us/pricing/details/kubernetes-service/) exists |
| GPU driver on the node | installed | in the [accelerated images](https://docs.aws.amazon.com/eks/latest/userguide/ml-eks-optimized-ami.html) | [installed](https://learn.microsoft.com/en-us/azure/aks/use-nvidia-gpu) |
| Device plugin | included | not in the Amazon Linux image, but in Bottlerocket | included in AKS-managed GPU pools, otherwise yours |
| The trap | a pool of spot GPUs may get no machine at all | pod says "insufficient `nvidia.com/gpu`" on a GPU node: the plugin is missing | the taint on GPU nodes is yours to set |

## Delete everything

The cloud part first, because only that one bills:

```bash
kubectl delete job gpu-hello
gcloud container clusters delete ama-gpu --location=us-central1-a
gcloud container clusters list
gcloud compute instances list
gcloud compute disks list
```

The three lists must show nothing from this lesson. Then your own computer:

```bash
docker exec ama-worker sh -c 'rm -rf /shared/*'
kind delete cluster --name ama
kind get clusters
rm -rf shared
```

## Where it breaks

- **Two owners of one number.** `replicas` in a file and an autoscaler, or weights in git and `lab.py split`. The one that writes last wins.
- **The model on the volume is replaced.** `kubectl rollout undo` brings back the old pod template, not the old file. That is why each version has its own folder and nobody overwrites `v1/model.json`.
- **The rollback has no room.** Version 1 was scaled down to 2 pods while version 2 took all the traffic. Scale first, then move the weights.

## Go further

1. **By hand.** The load grows to 40 requests per second at 50 ms each. How many pods does the rule want, and what does the limit in `serve.yaml` do?
2. **Quota.** Give the queue 2 CPU. Which test fails, and is that a bug?
3. **A failing version.** Start a v3 with a wrong `MODEL_PATH`. Which probe catches it, and what does the pod do after 60 seconds?
4. **A fault that you do not know.** Plant one with the script of lesson [9.26](26-find-the-fault.md) (it needs the image under the name `model-service:v1`), or change one line of `serve.yaml` with closed eyes, and find it.

<details>
<summary>Answers</summary>

1. 2.0 cores. From 4 pods at 100%: $\lceil 4 \times 100/60 \rceil = 7$. The maximum is 6, so each pod runs at $2.0 / (6 \times 0.5) = 67\%$ of its request. That is above the target but still works. There is no room left to grow.
2. `test_quota_holds`, because both jobs now fit. It is no bug: the test states the old rule.
3. The startup probe. `/live` would be fine, `/ready` never is. After 60 failed tries the container is restarted, again and again. No traffic arrives there in the meantime.
</details>

## Summary

- A queue label, a checkpoint and `podReplacementPolicy: Failed` make training safe to stop. A twin run proves it.
- No loss in an update needs four things together: real readiness, no missing pods, a drain, and enough grace.
- A deleted pod says goodbye. A crashed pod does not, and only a retry can hide that.
- A split that works says nothing about which version is better.

**Next: [9.28 Reading a Cloud Bill](../advanced/28-cloud-bills.md).** You can now run a model on a cluster, change it without losing a request, and find out what is wrong when it stops. You may stop here, or go on to Advanced, where the questions are what it costs, how much is enough, and who decides.

## Further reading

All pages opened on 2026-12-23.

- [Kubernetes: Jobs](https://kubernetes.io/docs/concepts/workloads/controllers/job/), the parts on failures and pod replacement.
- [Kubernetes: Horizontal Pod Autoscaling](https://kubernetes.io/docs/concepts/workloads/autoscaling/horizontal-pod-autoscale/), with the rule and all its exceptions.
- [Gateway API: traffic splitting](https://gateway-api.sigs.k8s.io/guides/user-guides/traffic-splitting/).
- [Kueue: installation](https://kueue.sigs.k8s.io/docs/getting-started/installation/) and [Envoy Gateway: compatibility](https://gateway.envoyproxy.io/news/releases/matrix/), before you change a version.
