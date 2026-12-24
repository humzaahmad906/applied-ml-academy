# 9.21 Scaling Up and Down

Traffic doubles. The processor graph looks calm. The queue explodes, and the autoscaler does nothing. It is not broken. It was told to watch the wrong number.

By the end you will be able to:

- work out by hand how many replicas Kubernetes will ask for
- choose a metric for your service, and defend the choice with a sum
- work out how late a new pod is, and how much spare room covers that time
- say when scaling to zero is safe, and when a request would be lost

**You need:** lesson [9.7](../beginner/07-running-a-service.md) (Little's law, workers), [9.19](19-kubernetes-is-a-loop.md) (Deployments) and [9.20](20-scheduling-and-gpus.md) (requests, Pending pods). For the lab: Docker, `kubectl`, [`kind`](https://kind.sigs.k8s.io/docs/user/quick-start/) and four free CPU cores. **Time:** about 3 hours with the lab.

The code is in [`code/autoscaler_lab.py`](../code/autoscaler_lab.py). Its functions were checked on toy input. The simulation was also run in full. The cluster lab has not been run. Sources were read on 23 December 2026.

## 1. The problem

We follow one example service, with invented numbers that keep the sums easy:

- A pod works on **4 requests at once**. These are its 4 slots.
- A request takes **0.5 s**. Most of that time it waits for something else, such as a GPU.
- Only **0.05 s** of it uses the processor.
- Each pod requests one CPU core.

One pod can finish $4 / 0.5 = 8$ requests per second. At that speed it uses $8 \times 0.05 = 0.4$ of a core. So a pod that is **completely full shows 40% CPU**.

We run 4 pods, and tell Kubernetes to keep the CPU near 60%, a number copied from some other service. Traffic goes from 24 to 48 requests per second. The 4 pods can do 32. So the queue grows by 16 every second. After five minutes, $16 \times 300 = 4{,}800$ requests wait.

What does the autoscaler see? CPU at 40%, below its target of 60%. It concludes that there are too many pods.

## 2. The rule

The **HorizontalPodAutoscaler** (HPA) is one more control loop, like those in lesson 9.19. By default it looks [every 15 seconds](https://kubernetes.io/docs/concepts/workloads/autoscaling/horizontal-pod-autoscale/). It compares a metric with your target and writes a new number of replicas into the Deployment. "Horizontal" means more pods, not bigger ones.

The rule is a proportion:

$$
\text{wanted} = \left\lceil \text{current} \times \frac{\text{metric}}{\text{target}} \right\rceil
$$

The brackets mean "round up". **Why this formula?** With $n$ pods at $m$ each, the total load is $n \times m$. If $n'$ pods share the same load and each should get $t$, then $n' \times t = n \times m$. Solve for $n'$.

So the rule makes two quiet assumptions: the metric **goes down when pods are added**, in proportion, and it shows the **whole** load.

Worked by hand, with a target of 60:

| Pods | Metric | Sum | Wanted |
|---|---|---|---|
| 4 | 90 | $4 \times 90/60 = 6$ | 6 |
| 6 | 30 | $6 \times 30/60 = 3$ | 3 |
| 4 | 63 | $63/60 = 1.05$ | 4, no change |
| 4 | 40 | $4 \times 40/60 = 2.67$ | 3 |

The third row would give 5 pods, but the HPA ignores differences up to 10%, the **tolerance**.

The last row is our service. Its queue is growing, and the HPA wants to go from 4 pods to 3.

In code:

```python
def desired_replicas(current, metric, target, low, high, tolerance=0.1):
    ratio = metric / target
    wanted = current if abs(ratio - 1) <= tolerance + 1e-9 else math.ceil(current * ratio - 1e-9)
    return max(low, min(high, wanted))
```

`low` and `high` are your `minReplicas` and `maxReplicas`. The two tiny numbers protect us from rounding.

### Fast up, slow down

Being short of pods hurts users. Having one too many costs a little money. So the defaults differ:

- **Up:** at once, but at most 4 pods or 100% more every 15 seconds, whichever is larger.
- **Down:** the HPA remembers what it wanted during the last 5 minutes and goes only to the **highest** of those numbers. This is the **stabilization window**.

If the rule asked for 8, 5, 7, 5 and 5 in five minutes, the HPA stays at 8. When the 8 is too old, it goes to 7. A short dip no longer costs you the pods that you need a minute later.

You can change both under `behavior`. With several metrics, the HPA takes the largest answer.

## 3. Choose the metric

### CPU

CPU works well when the processor runs out first, as for small models on the CPU. It fails for our service, because it **stops rising when the pod is full**. That gives two problems.

**The target may be out of reach.** Full is 40%. With a target of 60%, no amount of traffic ever adds a pod. First find what the metric shows when a pod is full, then set the target clearly below that.

**Even a good target sees only part of the load.** Set it to 25%. With 4 full pods the ratio is $0.40/0.25 = 1.6$, and it can never be higher. It is 1.6 for 33 requests per second and 1.6 for 3,300. Say that traffic jumps to 96, which needs $96/8 = 12$ pods:

- Round one: $4 \times 1.6 = 6.4$, so 7 pods.
- Round two starts only when those 7 pods run and are full: $7 \times 1.6 = 11.2$, so 12 pods.

### Queue length

The queue does show the missing part. But look at it on a good day. Six pods can do exactly 48 requests per second. Traffic is a little under 48, the queue is empty, and the metric is 0. The rule says: wanted is $6 \times 0 = 0$, so go down to the minimum.

Then the queue comes back. An empty queue cannot tell "just enough" from "far too many". And it asks for help only when users already wait.

### Requests in flight

Count the requests that wait **plus** those being worked on. Little's law (lesson 9.7) says what this is on a calm day: arrivals per second times seconds per request.

- 24 per second: $24 \times 0.5 = 12$ in flight
- 48 per second: $48 \times 0.5 = 24$ in flight

A pod has 4 slots. We aim for 3 busy ones, which is 75%:

$$
\frac{12}{3} = 4 \text{ pods}
\qquad\qquad
\frac{24}{3} = 8 \text{ pods}
$$

This number falls with the traffic, and keeps rising when pods are full. Both assumptions hold.

Its weak side is a long backlog. With 7,800 requests waiting, the rule asks for $7{,}800/3 = 2{,}600$ pods. The direction is right and the size is nonsense, because a backlog is a pile and not a rate. So choose `maxReplicas` with care.

### GPU utilisation

Lesson [9.3](../beginner/03-remote-work.md) showed what this number means: the share of time in which *something* ran on the GPU. One request can bring it near 100%, and so can fifty. The proportion breaks.

For language models, ask the server. vLLM reports `vllm:num_requests_running` and `vllm:num_requests_waiting` ([source](https://github.com/vllm-project/vllm/blob/main/vllm/v1/metrics/loggers.py)). Add them, and you have requests in flight. The number of slots is not fixed there, because long prompts need more memory (lesson [7.18](../../07-llm-applications/intermediate/18-serving-and-cost.md)). Find the target with a load test.

### Four questions for any metric

1. Does it fall when I add pods?
2. Does it keep rising when the pods are full?
3. Can it tell "just enough" from "far too many"?
4. Can it be read when no pod is running?

| Metric | 1 | 2 | 3 | 4 |
|---|---|---|---|---|
| CPU | yes | no | yes | no |
| Queue length | yes | yes | no | yes, if the queue is outside the pods |
| In flight | yes | yes | yes | only if something outside the pods counts |
| GPU utilisation | not reliably | no | no | no |

Waiting time stays flat for long and then jumps, so the proportion fails: see lesson 11.5 (Why busy systems get slow). Use it for alerts.

## 4. A new pod is late

The HPA changes a number at once. The capacity comes after four waits:

![While a new pod starts, requests pile up](../images/cold-start.svg)

1. **Notice.** The metric has some age, and the HPA looks every 15 seconds.
2. **Node.** If no machine has room, the pod is Pending until a new one joins the cluster.
3. **Image.** The new machine has an empty image cache.
4. **Model.** The weights are read and moved to the GPU. Then the readiness check passes.

This sum is the **cold start**. With example times of 240 s for the node, 90 s for the image and 60 s for the model:

$$
240 + 90 + 60 = 390 \text{ s}
$$

If 20 requests per second more arrive than you can serve, then $390 \times 20 = 7{,}800$ are waiting when the pod is ready. If the new pods can do 20 per second more than what arrives, they need another $7{,}800/20 = 390$ s to clear the pile. The trouble lasts 13 minutes.

Measure your own four numbers. They tell you what to repair:

| Large part | What helps |
|---|---|
| Node | keep one spare node, or a warm pool |
| Image | a smaller image (lesson [9.6](../beginner/06-images.md)), or images already on the node |
| Model | faster storage, fewer and larger files (lesson [9.14](14-storage.md)) |

### How much spare room?

Your spare room must cover the growth *during* the cold start. If traffic grows by $g$ requests per second, every second, and the cold start takes $d$ seconds, then you need

$$
\text{spare room} = g \times d
$$

**By hand.** Traffic climbs from 24 to 48 over ten minutes. That is $g = 24/600 = 0.04$. With $d = 390$, we need $0.04 \times 390 = 15.6$ requests per second to spare. One pod does 8, so we need 2 spare pods.

Our target of 3 slots out of 4 leaves a quarter free. With 4 pods that is $32 - 24 = 8$ requests per second, enough for $8/0.04 = 200$ seconds of growth. The cold start is longer, so this target is **too high for this service**. Lower it, make the start faster, or raise the minimum.

If traffic doubles within seconds, no autoscaler helps. Only spare pods do, or a queue that may wait.

## 5. Down to zero

A GPU pod that waits for work costs the same as a busy one. At an example price of \$4 per hour, a month is $4 \times 730 = \$2{,}920$. If there is work for only two hours a day, that is about 61 hours a month, or $4 \times 61 = \$244$.

Three things must be true.

**The signal must live outside the pods.** With no pods there is no CPU to measure, so nothing could ask for the first pod. A queue's length still exists.

**The work must be able to wait somewhere.** A Kubernetes Service [does not hold requests](https://kubernetes.io/blog/2026/09/02/kubernetes-v1-37-hpa-scale-to-zero-beta/) while no pod is ready. A message in a queue waits 390 seconds without trouble. An HTTP request fails, unless another part holds it. KEDA has an [HTTP add-on](https://github.com/kedacore/http-add-on) for that, still in beta.

**The first user must accept the cold start.** A nightly scoring worker is a good case. A shop's search box is not.

### Two ways to do it

**The HPA itself.** Since Kubernetes 1.37, `minReplicas: 0` is [beta and on by default](https://kubernetes.io/blog/2026/09/02/kubernetes-v1-37-hpa-scale-to-zero-beta/), for metrics from outside the pods. One trap: if *you* set the Deployment to zero, the HPA reads this as "paused" and will not wake it.

**[KEDA](https://keda.sh/docs/latest/concepts/)** is an add-on that connects many outside sources, such as cloud queues and Prometheus. It moves a workload between 0 and 1 itself, and creates an HPA for everything above.

```yaml
apiVersion: keda.sh/v1alpha1
kind: ScaledObject
metadata: {name: scorer}
spec:
  scaleTargetRef: {name: scorer}
  minReplicaCount: 0
  maxReplicaCount: 20
  triggers:
    - type: aws-sqs-queue
      metadata:
        queueURL: https://sqs.eu-west-1.amazonaws.com/123456789012/scoring
        awsRegion: eu-west-1
        queueLength: "10"
```

(KEDA also needs a `TriggerAuthentication` to read the queue.)

**Where does the 10 come from?** Suppose a message takes 30 seconds and may wait up to 5 minutes. One pod does $300/30 = 10$ in that time, so each pod may have 10 in front of it. KEDA's [SQS scaler](https://keda.sh/docs/latest/scalers/aws-sqs/) counts messages in progress as well by default. Without them, an empty queue would remove busy workers.

By [default](https://keda.sh/docs/latest/reference/scaledobject-spec/), KEDA looks every 30 seconds while there are zero pods, and waits 5 minutes after the last work before it goes back to zero.

## 6. Pods need machines

The HPA creates pods. If they do not fit, they stay Pending. A **node autoscaler** watches for that and rents a machine. Two are [sponsored by the Kubernetes project](https://kubernetes.io/docs/concepts/cluster-administration/node-autoscaling/):

- **Cluster Autoscaler** adds one more machine to a group that you defined. All machines in a group are equal.
- **Karpenter** gets rules from you (allowed types, limits, zones) and picks a machine type that fits the waiting pods. That helps when needs vary, for example with many GPU types.

Three facts to know:

- **They read requests, not use.** A pod that requests 8 cores and uses one still fills 8 cores.
- **They differ in patience.** By default, Cluster Autoscaler removes a machine after [10 minutes](https://github.com/kubernetes-sigs/cluster-autoscaler/blob/main/pkg/FAQ.md) without need. Karpenter's [`consolidateAfter`](https://karpenter.sh/docs/concepts/disruption/) is 0 seconds: cheaper, and more cold starts.
- **They move running pods.** To empty a half-used machine, they stop its pods and let them start elsewhere. Lesson [9.23](23-serving-on-kubernetes.md) covers the budget that limits it.

![Two scaling loops: one turns a metric into more pods, the other rents a machine when pods find no room](../images/two-loops.svg)

The loops never talk to each other: the only message between them is a Pending pod.

### The chain of maximums

`maxReplicas` is only the first limit. Your quota (lesson [9.9](../beginner/09-renting-machines.md)) is another. With 16 vCPUs and one GPU per machine, a quota of 64 vCPUs allows $64/16 = 4$ machines, so 4 pods. With `maxReplicas: 20`, 16 pods can wait forever.

The smallest of `maxReplicas`, node limit, quota and budget is your real maximum. Set `maxReplicas` to it, with an alert.

## 7. The experiment: three metrics, one traffic trace

`simulate` plays one trace of requests, second by second, against a model of our service. Every 15 seconds it applies `desired_replicas`. New pods start working only after `delay` seconds, but cost money from the first. The docstring lists what this model leaves out.

The traffic is calm, doubles for 20 minutes, is calm again, and has one spike of a minute. Three things keep the test honest:

- **All rules see the same traces**: 20 random versions of the same plan, with fixed seeds.
- **Several targets for each metric.** A bad target can make any metric lose.
- **A baseline with the same bill.** For each run, the script works out how many fixed pods could be paid with the same pod-hours, rounds *up*, and plays the same trace with them.

The score is the share of **late** requests: those that waited more than 2 seconds for a slot, or never got one. Read it together with the pod-hours, since anybody can buy less lateness.

> Run it yourself: `python code/autoscaler_lab.py`, then again with `--cold-start 390`

How to read it:

- **CPU with target 0.6** should be far behind the other CPU targets. Section 1 says why.
- **Compare rows with similar pod-hours.** A row that is less late *and* cheaper wins.
- **"Not better in"** counts the traces in which the fixed pods were at least as good.
- **Expect the fixed pods to win on this traffic, for nearly every rule.** It only doubles, so fixed pods are rarely idle, and they are never late to start. A low CPU target may also do as well as "in flight" here.
- **Now make the quiet time long.** Set `TRAFFIC = [(14400, 8), (3600, 64), (3600, 8)]`: four quiet hours, then eight times more (the run takes about a minute). The same bill now buys too few fixed pods for the peak, and "in flight" should lead. Autoscaling pays when the load changes a lot and stays changed.
- **With the long cold start**, nearly every rule gets worse. Then buy spare pods or a faster start, not a better metric.
- **Look at "most pods".** A rule that reaches the maximum of 30 reacted to the pile and not to the traffic. Try `--max 12`.
- **Try `--window 0`.** If a metric gets much worse, the window was hiding its swings.

We made up the traffic, and you have just seen the ranking change with it. Test with your own.

## 8. The lab: a real HPA on your laptop

**What this can cost:** nothing. It runs in Docker on your computer. Check that `kubectl config current-context` says `kind-scale`, not a cloud cluster.

Build the image from lesson 9.7 and create a cluster with one open port:

```bash
docker build -t model-service:dev code/model_service

cat > kind.yaml <<'EOF'
kind: Cluster
apiVersion: kind.x-k8s.io/v1alpha4
nodes:
  - role: control-plane
    extraPortMappings:
      - {containerPort: 30080, hostPort: 8081, listenAddress: "127.0.0.1"}
EOF
kind create cluster --name scale --config kind.yaml
kind load docker-image model-service:dev --name scale
```

CPU numbers come from the [metrics server](https://github.com/kubernetes-sigs/metrics-server), an add-on. In `kind` it must skip one certificate check, which you should not do on a real cluster.

```bash
kubectl apply -f https://github.com/kubernetes-sigs/metrics-server/releases/latest/download/components.yaml
kubectl patch deployment metrics-server -n kube-system --type=json \
  -p '[{"op":"add","path":"/spec/template/spec/containers/0/args/-","value":"--kubelet-insecure-tls"}]'
```

Save this as `scale.yaml`:

```yaml
apiVersion: apps/v1
kind: Deployment
metadata: {name: shop}
spec:
  selector: {matchLabels: {app: shop}}
  template:
    metadata: {labels: {app: shop}}
    spec:
      volumes: [{name: model, emptyDir: {}}]
      initContainers:
        - name: train          # lab shortcut: every pod trains the same tiny model
          image: model-service:dev
          command: ["python", "model.py"]
          volumeMounts: [{name: model, mountPath: /model}]
      containers:
        - name: service
          image: model-service:dev
          env: [{name: WORK_MS, value: "50"}, {name: DRAIN_SECONDS, value: "5"}]
          resources:
            requests: {cpu: 500m, memory: 256Mi}
            limits: {memory: 512Mi}
          readinessProbe:
            httpGet: {path: /ready, port: 8080}
            periodSeconds: 2
          volumeMounts: [{name: model, mountPath: /model, readOnly: true}]
---
apiVersion: v1
kind: Service
metadata: {name: shop}
spec:
  type: NodePort
  selector: {app: shop}
  ports: [{port: 80, targetPort: 8080, nodePort: 30080}]
---
apiVersion: autoscaling/v2
kind: HorizontalPodAutoscaler
metadata: {name: shop}
spec:
  scaleTargetRef: {apiVersion: apps/v1, kind: Deployment, name: shop}
  minReplicas: 1
  maxReplicas: 6
  metrics:
    - type: Resource
      resource: {name: cpu, target: {type: Utilization, averageUtilization: 60}}
```

### Part one: work that uses the CPU

Each request burns 50 ms. We send 20 per second, so the total is $20 \times 0.05 = 1$ core. A pod requests half a core, and 60% of that is 0.3. **Predict:** $\lceil 1/0.3 \rceil = 4$ pods.

> Run it yourself: `kubectl apply -f scale.yaml`, wait until `kubectl get hpa shop` shows a number and not `<unknown>`, then `python code/model_service/load_test.py --targets shop=8081 --rate 20 --seconds 240`

Watch `kubectl get hpa shop --watch` in a second window.

- **It settles at 4:** as predicted. When the load stops, time how long it takes to go down.
- **It settles at 5 or 6:** look at the metric it shows. The web server itself also needs CPU, which our sum left out.
- **`<unknown>` stays:** the metrics server is not ready, or a container has no CPU request to take a percentage of.

### Part two: work that waits

Now a request waits 2 seconds without using the CPU, like a call to a GPU. The service handles it in a pool of [40 threads](https://anyio.readthedocs.io/en/stable/threads.html) by default, so a pod has 40 slots and does $40/2 = 20$ requests per second. We send 30.

**Predict** three numbers before you start: how fast the queue grows, what the CPU shows, and what the HPA does.

> Run it yourself: `kubectl set env deployment/shop -c service WORK_MS=0 WAIT_MS=2000`, wait for `kubectl rollout status deployment/shop` and until one replica is left, then `python code/model_service/load_test.py --targets shop=8081 --rate 30 --seconds 90`

If the replicas stay at 1 while p95 climbs and timeouts appear, you have rebuilt section 1. If they go up, look at the CPU number: accepting connections also costs CPU.

Now help by hand with `kubectl scale deployment/shop --replicas=2`. Expect the HPA to take your pod away soon. The window does not protect it, because it holds only the HPA's own wishes, and those were all 1.

### Delete everything

```bash
kind delete cluster --name scale
kind get clusters
```

The list must not contain `scale`.

## 9. Where it breaks

**Two masters.** The HPA writes `replicas`. If your YAML also has a `replicas: 2`, every `kubectl apply` sets it back to 2, in the middle of the busiest hour. Leave the line out, as our lab does. The Kubernetes page explains [how to remove it](https://kubernetes.io/docs/concepts/workloads/autoscaling/horizontal-pod-autoscale/) safely.

**The metric disappears.** If the metric source is down, the HPA cannot decide and keeps the current number. Alert on that. `kubectl describe hpa` shows the reason.

## Exercises

**1. By hand.** A pod has 8 slots and a request takes 2 s. You aim for 6 busy slots. Traffic is 45 per second. How many pods? What share of the slots is busy?

**2. Read the signs.** `kubectl get hpa` shows 12 of 12 replicas. `kubectl get pods` shows 5 Running and 7 Pending. Users wait. Name two places to look, in order.

**3. Build.** Add a metric `"rate"` to the simulation: requests per second that *arrive*, per pod. Which of the four questions does it pass? What happens to it when a request suddenly takes twice as long?

<details>
<summary>Answers</summary>

1. In flight: $45 \times 2 = 90$. $90/6 = 15$ pods. They have 120 slots, so 75% are busy.

2. First `kubectl describe pod` on a Pending pod: it says what does not fit. Then the node autoscaler and the quota: why does no new machine come? The HPA has done its job.

3. It falls when pods are added, keeps rising when they are full, and can tell "enough" from "too many". The router can count it without pods, so it passes all four. But it does not notice when requests get slower: the rate stays the same and each pod can do half as much. In flight notices, because it contains the time.
</details>

## Check yourself

<details>
<summary>Your pods are full at 45% CPU and the target is 50%. What happens when traffic triples?</summary>

Nothing. The metric can never reach the target, so no pod is added, whatever the queue does.
</details>

<details>
<summary>Why is queue length alone a poor metric for going down?</summary>

An empty queue looks the same with just enough pods and with ten times too many. The rule sees zero and goes to the minimum.
</details>

## Summary

- The HPA rule is a proportion: current pods times metric over target, rounded up. It works only if the metric falls when pods are added and shows the whole load.
- CPU stops rising when a pod is full. An empty queue hides spare pods. Requests in flight, waiting plus running, have neither problem.
- New capacity comes late. Add up notice, node, image and model, and keep $g \times d$ of spare room.
- Zero replicas need a signal and a waiting place outside the pods, and a first user who can wait.

**Next: [9.22 Batch Jobs and Training on a Cluster](22-batch-and-training.md).** Services grow and shrink. Training jobs wait in line. We decide who gets the next GPU.

## Further reading

- [Horizontal Pod Autoscaling](https://kubernetes.io/docs/concepts/workloads/autoscaling/horizontal-pod-autoscale/). "Algorithm details" covers pods that are not ready and missing metrics.
