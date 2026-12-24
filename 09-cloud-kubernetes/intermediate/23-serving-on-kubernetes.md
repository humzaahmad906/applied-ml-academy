# 9.23 Serving on Kubernetes

A new model is larger than the last one. The pod starts, loads for half a minute, and is killed. It starts again, and is killed again. There is no error in the log, because nothing went wrong in the program. Kubernetes lost its patience, as it was told to.

By the end you will be able to:

- set the three probes from one number: how long your model takes to load
- replace every pod under traffic and explain each request that is lost
- protect a service from maintenance without blocking the maintenance
- send a small share of the traffic to a second version
- say when a plain Deployment is enough, and when KServe or vLLM earn their place

**You need:** lesson [9.7](../beginner/07-running-a-service.md) (ready, alive, draining), [9.19](19-kubernetes-is-a-loop.md) (Deployments, rolling updates) and [9.20](20-scheduling-and-gpus.md) (GPUs). For the lab: Docker, `kubectl` and [`kind`](https://kind.sigs.k8s.io/docs/user/quick-start/). **Time:** about 3 hours with the lab.

The code is in [`code/probes_lab.py`](../code/probes_lab.py). The simulation was run in full. The cluster lab has not been run. Sources were read on 23 December 2026.

## 1. The problem

The server needs 150 seconds to load its model. During that time it does not answer. The pod has a **liveness probe**: every 10 seconds Kubernetes asks "are you alive?", and after 3 failures in a row it restarts the container. Those are the default numbers.

$$
3 \times 10 = 30 \text{ s} \quad < \quad 150 \text{ s}
$$

The container is killed after about 30 seconds, one fifth of the way. The restart begins again from zero. Then Kubernetes waits before each new try: 10 seconds, 20, 40, up to 5 minutes. `kubectl get pods` shows `CrashLoopBackOff`. The words say "crash", so people search for a bug in the program.

The old model loaded in 20 seconds. Nobody changed the probe, and nobody saw that it had a limit.

## 2. Three questions, three probes

A **probe** is a small check that Kubernetes runs against your container, for example an HTTP request. There are [three](https://kubernetes.io/docs/concepts/workloads/pods/probes/), and they differ in what happens after a "no":

| Probe | Question | After enough failures |
|---|---|---|
| Startup | Have you finished starting? | restart the container |
| Readiness | Should you get traffic now? | take it out of the Service, keep it running |
| Liveness | Are you broken for good? | restart the container |

While a startup probe has not passed, the other two do not run. After it passes once, it never runs again.

![Without a startup probe, liveness kills the container while it loads](../images/probes.svg)

So you can be patient at the start and strict later. A single liveness probe cannot be both. If you give it 300 seconds of patience for loading, a server that hangs at noon stays broken for 300 seconds too.

### From the load time to the settings

A startup probe with `periodSeconds: 10` and `failureThreshold: 30` allows

$$
30 \times 10 = 300 \text{ s}
$$

That is enough for 150. But look closer. If the first check falls right at the start, the checks are at 0, 10, 20 and so on, and the 30th failure comes at 290. So plan with the smaller number:

$$
\text{guaranteed time} = (\text{failures} - 1) \times \text{period}
$$

For our liveness probe that is $2 \times 10 = 20$ seconds, not 30. It explains why a model that loads in 25 seconds starts on some days and not on others.

Which load time should you use? The slowest one, not the usual one: a new machine, an empty cache, and ten pods that read from storage at once. Measure that, then double it. A large number costs little. If the model loads in 40 seconds, the probe passes at about 40, whatever the limit is. You pay only when a pod is truly stuck: it takes longer until anyone notices.

### What should each probe ask?

Our service from lesson 9.7 has two pages. `/live` says that the process answers. `/ready` says that the model is loaded and the pod is not being stopped.

- **Startup:** `/ready`
- **Readiness:** `/ready`
- **Liveness:** `/live`

Our server answers `/live` even while it loads, so it would survive without a startup probe. Many servers are not like that: they open the port only when the model is in memory. Test yours. With a startup probe, you are safe in both cases.

**Liveness must only ask about things that a restart repairs.** Suppose that `/live` also checks the database, and the database is away for 40 seconds. *Every* pod fails in the same half minute, and Kubernetes restarts all of them. The database returns after 40 seconds. Your service returns after the 150 seconds that all pods need to load. You turned a small fault into a large one.

**A busy pod is not a dead pod.** A probe has 1 second to answer by default (`timeoutSeconds`). A server under full load may be slower. Then liveness kills it, its traffic moves to the others, and they become slower too. Give liveness more time and more failures than readiness.

If your process ends by itself when something is wrong, you may not need a liveness probe at all. Kubernetes restarts a container that exits.

## 3. Replacing pods without losing requests

A rolling update (lesson 9.19) obeys two limits. `maxSurge` is how many pods may exist above the wanted number. `maxUnavailable` is how many may be missing. With 4 replicas, `maxSurge: 1` and `maxUnavailable: 0`, Kubernetes adds one new pod, waits until it is **ready**, stops an old one, and repeats.

Everything hangs on the word ready. Without a readiness probe, Kubernetes [treats the answer as yes](https://kubernetes.io/docs/concepts/workloads/pods/probes/). All 4 old pods are then replaced within seconds by pods that still load. For most of 150 seconds nobody answers. At 50 requests per second, that is about $150 \times 50 = 7{,}500$ lost requests, and `kubectl` calls the update a success.

### The other end: stopping

When a pod is deleted, two things happen [at the same time](https://kubernetes.io/docs/concepts/workloads/pods/pod-termination/):

1. The machine sends SIGTERM to the container.
2. The control plane marks the pod as "do not send traffic", and this news travels to every router.

Nobody waits for anybody. If the server closes its port on SIGTERM, some routers still have the old news.

**By hand.** 4 old pods and 1 new one share 50 requests per second, so each gets 10. Say that the news needs 2 seconds. Each stopped pod loses $10 \times 2 = 20$. The update stops 4 pods:

$$
4 \times 20 = 80 \text{ lost requests}
$$

The readiness probe does not help here. The pod is already being removed.

The cure is the **draining** from lesson 9.7: after SIGTERM, keep serving for a few seconds, then close. Our app does it with `DRAIN_SECONDS`. If you cannot change the program, Kubernetes can wait for you, before it sends SIGTERM:

```yaml
lifecycle:
  preStop:
    sleep: {seconds: 5}
```

The waiting times must fit into `terminationGracePeriodSeconds`, 30 by default. The `preStop` time counts too. After it, whatever runs is killed:

$$
\text{grace} > \text{drain} + \text{longest request}
$$

A language model may write one answer for 60 seconds. With 5 seconds of draining you need more than 65, so set 90.

### How much load can the rest carry?

Lesson 9.19 showed that without a spare GPU you need `maxSurge: 0` and `maxUnavailable: 1`: one pod leaves before the new one comes. During the update 3 pods carry the load of 4, a third more for each. That works at 60% load, since $60 \times 4/3 = 80$. It does not work at 80%, since that gives 107%.

One pod after the other at 150 seconds takes $4 \times 150 = 600$ seconds. If no pod makes progress for [10 minutes](https://kubernetes.io/docs/concepts/workloads/controllers/deployment/) (`progressDeadlineSeconds`), the Deployment reports a failure. It only reports. It does not go back by itself.

## 4. When somebody else stops your pods

Machines need updates, and the node autoscaler empties half-used ones. Both **evict** pods: they ask politely for them to be stopped. A **PodDisruptionBudget** (PDB) lets you say how many may be away at once:

```yaml
apiVersion: policy/v1
kind: PodDisruptionBudget
metadata: {name: shop}
spec:
  minAvailable: 3
  selector: {matchLabels: {app: shop}}
```

With 4 ready pods, one eviction is allowed. The next must wait until a replacement is ready. If all 4 sit on machines that must be emptied, that takes at least $4 \times 150 = 600$ seconds. Slow loading makes your maintenance slow too.

Two limits:

- **One replica with `minAvailable: 1` allows nothing.** The machine can never be emptied, and somebody will delete your pod by force at night. Run two replicas, or accept a short gap.
- **It covers polite requests only.** A machine that dies does not ask. Neither does a rolling update: that follows its own two limits.

A PDB has one more trap. By default, a pod that runs but never becomes ready can [block the emptying of its machine](https://kubernetes.io/docs/tasks/run-application/configure-pdb/). `unhealthyPodEvictionPolicy: AlwaysAllow` avoids that.

## 5. Two versions at once

Whether to trust a new model is a decision for lesson 10.22 (A canary with a stop rule). Here we only split the traffic.

**With replicas.** Two Deployments share one label, and one Service selects both. With 9 old pods and 1 new pod, about 10% goes to the new one. You need no new parts, but the share is tied to the number of pods. For 1% you would need 100 pods. And the autoscaler changes your split.

**With weights.** The **Gateway API** is the current standard for traffic that enters a cluster. A `Gateway` is the entrance. An `HTTPRoute` says where requests go:

```yaml
apiVersion: gateway.networking.k8s.io/v1
kind: HTTPRoute
metadata: {name: shop}
spec:
  parentRefs: [{name: entrance}]
  rules:
    - backendRefs:
        - {name: shop-v1, port: 80, weight: 90}
        - {name: shop-v2, port: 80, weight: 10}
```

Now 1% is one number, whatever the number of pods. Going back means setting a weight to 0, which takes no loading time as long as the old pods still run. Each version is a Deployment with its own Service.

The API is only the form. Something must carry it out, a **controller**, and you choose one. Your cloud's managed cluster may offer its own. Older guides use `ingress-nginx`. It was [retired in March 2026](https://kubernetes.io/blog/2025/11/11/ingress-nginx-retirement/) and gets no more security fixes, so do not start with it.

<details>
<summary>Go deeper: the size of the small side</summary>

Mind the size of the small side. If v2 gets 10% of 50 requests per second, that is 5 per second. One pod may be enough, but then one restart removes the whole version.
</details>

### Who changes the weight? GitOps

Somebody must turn 10 into 50. With `kubectl edit` from a laptop, it works, and no file says so. The next person who applies the old file turns it back.

**GitOps** repairs this. A program *inside* the cluster reads a git repository, compares it with the cluster, and closes the gap. It is the control loop of lesson 9.19 once more, with git as the place that says what is wanted. No outside system needs a key to the cluster. **Argo CD** and [**Flux**](https://fluxcd.io/flux/concepts/) are the two common tools. In Argo CD, two switches are [off unless you set them](https://argo-cd.readthedocs.io/en/stable/user-guide/auto_sync/): `selfHeal` undoes changes made by hand, and `prune` deletes what is no longer in git. Without `prune`, a Deployment that you removed from the repository keeps its GPUs.

Two things go wrong at first. Git says `replicas: 4`, the autoscaler says 9, and self-heal puts it back: [leave `replicas` out](https://argo-cd.readthedocs.io/en/stable/user-guide/best_practices/) of the file. And with the tag `latest`, git stays the same while the image changes, so write exact versions, for the model too. To go back, use `git revert`, because `rollout undo` does not last.

For one service and one person, `kubectl diff` and `kubectl apply` from a clean copy of the repository are enough. GitOps pays off when several people or several clusters must stay equal.

<details>
<summary>Go deeper: why not a CI job, the Argo CD file, and how long a change takes</summary>

The first repair is a rule: every change goes through git, and a CI job (lesson [9.17](17-from-commit-to-production.md)) runs `kubectl apply`. Two gaps remain. The CI system now holds a key that can change your production cluster. And it acts only when someone commits, so a change by hand at noon stays unseen.

For Argo CD you describe one application:

```yaml
apiVersion: argoproj.io/v1alpha1
kind: Application
metadata: {name: shop, namespace: argocd}
spec:
  project: default
  source: {repoURL: https://example.com/team/deploy.git, targetRevision: main, path: shop}
  destination: {server: https://kubernetes.default.svc, namespace: shop}
  syncPolicy:
    automated: {prune: true, selfHeal: true}
```

**How long does a change take?** Argo CD looks at git at least every 3 minutes by default. Then the update itself runs. For our 4 pods, one after the other, that is about $180 + 600 = 780$ seconds in a slow case, or 13 minutes. In an emergency, know how to start the sync by hand.

- **Secrets.** They do not belong in git. Lesson [9.24](24-storage-in-kubernetes.md) shows where they go.
</details>

## 6. Where does the model file come from?

| Way | Good | Bad |
|---|---|---|
| Inside the image | one version for code and model | every new model needs a new image |
| Download by an **init container**, which runs before the service | works with any storage | every new pod downloads again |
| A shared volume | loaded once, read by many | you must manage versions in it |
| An [image volume](https://kubernetes.io/docs/reference/storage/volume-types/#image): the model in its own image, mounted read-only | versions and cache like an image, separate from the code | stable only since Kubernetes 1.36 |

Whichever you choose, name the exact version, never "latest". Otherwise a pod that restarts at night may come back with another model than its neighbours. Lesson [9.14](14-storage.md) covers the speed.

## 7. Deployment, KServe or vLLM?

These are not three choices for the same thing.

**vLLM** is a server program for language models. It decides how requests share one GPU (lesson [7.18](../../07-llm-applications/intermediate/18-serving-and-cost.md)). It runs in a normal Deployment. Its probes follow from this lesson:

```yaml
containers:
  - name: vllm
    image: vllm/vllm-openai:v0.35.0
    args: ["YOUR_MODEL"]
    ports: [{containerPort: 8000}]
    resources: {limits: {nvidia.com/gpu: 1}}
    startupProbe:
      httpGet: {path: /health, port: 8000}
      periodSeconds: 10
      failureThreshold: 60
    livenessProbe:
      httpGet: {path: /health, port: 8000}
      timeoutSeconds: 5
    readinessProbe:
      httpGet: {path: "/health_generate?timeout_s=20", port: 8000}
      timeoutSeconds: 30
```

The [vLLM guide](https://github.com/vllm-project/vllm/blob/main/docs/deployment/k8s.md) explains the two pages. `/health` says that the processes live. `/health_generate` says that the model can run now, so it belongs in readiness and never in liveness. The same guide names our opening failure and its sign in the log: `KeyboardInterrupt: terminated`.

**[KServe](https://kserve.github.io/website/docs/admin-guide/overview)** is a layer on top. You write one short `InferenceService` with the model's format and address. KServe creates the Deployment, the routing and the scaling, and downloads the model in an init container. It can run vLLM inside. In its "Standard" mode, a [`canary` list with `trafficPercent`](https://kserve.github.io/website/docs/model-serving/predictive-inference/rollout-strategies/canary-example) splits traffic.

What it costs you: another system to install, update and understand. When a pod does not start, you search in the objects that KServe wrote for you.

| Your case | Choose |
|---|---|
| One to a few models, one team | a plain Deployment |
| A language model on your own GPUs | a plain Deployment that runs vLLM |
| Many models, many teams, the same YAML copied again and again | KServe |
| A language model on many pods, long shared prompts | section 8 |
| No other reason to run a cluster | a managed endpoint, lesson [9.31](../advanced/31-managed-endpoints.md) |

The sign for KServe is repetition, not size. If you maintain one good Deployment file, you do not need a system that writes such files.

## 8. When one Service is not clever enough

Four pods run the same language model. A Service sends each request to any of them. Why is that a waste?

**The waste, by hand.** (Example numbers, ours.) A conversation has 6,000 tokens of history and a new question of 200. The pod that answered last time still holds the history in its **prefix cache** (lesson [6.30](../../06-llms-from-scratch/intermediate/30-serving-internals.md)), so it reads 200 tokens. Any other pod reads 6,200, which is 31 times more. A blind choice hits the right pod one time in four:

$$
0.25 \times 200 + 0.75 \times 6{,}200 = 4{,}700 \text{ tokens on average}
$$

**A door that knows the pods.** The [Gateway API Inference Extension](https://gateway-api-inference-extension.sigs.k8s.io/) adds two parts to the gateway of section 5. An **InferencePool** names the pods that serve one model. An **Endpoint Picker** scores them: who has the beginning of this prompt, and whose queue is short? The gateway sends the request to the winner.

![A gateway asks an endpoint picker for the best pod; prefill pods read long prompts and hand the keys and values to decode pods, which write the answer](../images/llm-on-kubernetes.svg)

The red box is what a plain Service does not have: it knows what each pod has read and how long its queue is. It can know this [in two ways](https://github.com/llm-d/llm-d/blob/main/docs/architecture/kv-management/prefix-cache-aware-routing.md). It remembers which pod it sent each beginning to, which is simple and sometimes out of date. Or the pods report every change in their caches. A pod can also [move old keys and values](https://github.com/llm-d/llm-d/blob/main/docs/architecture/kv-management/kv-offloader.md) from the GPU to CPU memory or a disk, so that a history stays useful for longer.

**Reading and writing apart.** Reading a prompt is limited by the GPU's computing units, writing by its memory. So there can be two kinds of pods, the dashed part of the picture. The picker chooses the writing (**decode**) pod first. Only if [a large part of the prompt is not in that pod's cache](https://github.com/llm-d/llm-d/blob/main/docs/architecture/disaggregation/pd-disaggregation.md) does it add a reading (**prefill**) pod, whose keys and values then travel to the decode pod. That needs a very fast network between the machines. Lesson [11.16](../../11-system-design/intermediate/16-design-chat-service.md) does the sums for a chat service. There, the split needs 25 GPUs instead of 22.

**A model that needs several machines.** Then the unit is not a pod but a group: one leader and its workers. [**LeaderWorkerSet**](https://lws.sigs.k8s.io/docs/overview/) creates, scales and updates such a group as one. Restarting the whole group when one pod fails is a switch that you must set.

**Scaling.** GPU use says little here. Count the requests that wait plus those that run (section 3 of lesson [9.21](21-autoscaling.md)). The picker sees both.

**Who puts it together?** [**llm-d**](https://llm-d.ai/docs/architecture) is an open project that joins these parts around servers such as vLLM (version 1.1.0, checked on 25 December 2026). KServe offers them as [`LLMInferenceService`](https://kserve.github.io/website/docs/model-serving/generative-inference/llmisvc/llmisvc-overview), while `InferenceService` stays the object for ordinary models.

**When not.** With one or two pods, or short prompts without a shared beginning, a plain Service is enough. Every part here is one more that can fail. First measure the share of prompt tokens that come from the cache (lesson [7.18](../../07-llm-applications/intermediate/18-serving-and-cost.md)).

**How it breaks.** Everybody shares the same long beginning, so the picker sends everybody to one pod. That pod is now the busy one, while the others rest. So the score must also count the queue.

## 9. The experiment: what does each probe save?

`rolling_update` replaces 4 pods under 50 requests per second, second by second. Every setting adds one part to the one before it:

1. No probes at all. This is the baseline.
2. Liveness and readiness.
3. A startup probe as well.
4. Draining for 5 seconds as well.

The core is the question "what does Kubernetes believe?", next to "what is true?":

```python
def loaded(pod):
    return pod.ready is not None and pod.ready <= now

def counts(pod):                            # what Kubernetes believes
    return pod.stopped is None and (loaded(pod) or not setting.readiness)
```

Requests go to pods that *count*. They succeed at pods that are *loaded* and still open. Every loss lies between the two.

There is nothing random in this model, so one run per setting is enough. It is also why you must not read it as a prediction for your cluster: it checks your reasoning, not your network. Write down your four predictions first. All the sums are in sections 1 and 3.

> Run it yourself: `python code/probes_lab.py`, then with `--load 20`

How to read it:

- **Setting 2 needs two numbers.** It may lose nothing and still be a failure. Look at whether the update ever completes, and why the old pods saved you. What if there had been no old pods?
- **Setting 3 against your 80.** If they differ, find out how many pods shared the traffic in each second.
- **With `--load 20`**, compare 2 and 3. If they are equal, the startup probe brought nothing for this model. It is insurance for the next, larger one.

<details>
<summary>Go deeper: routers that notice at once</summary>

> Run it yourself: `python code/probes_lab.py --notice 0`

- **With `--notice 0`**, draining should bring nothing. Real routers are never that fast.
</details>

## 10. The lab: break it and repair it

**What this can cost:** nothing. It runs in Docker on your computer. `kubectl config current-context` must say `kind-serve`, not a cloud cluster.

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
kind create cluster --name serve --config kind.yaml
kind load docker-image model-service:dev --name serve
```

Save as `serve.yaml`. It contains one mistake, on purpose:

```yaml
apiVersion: apps/v1
kind: Deployment
metadata: {name: shop}
spec:
  replicas: 3
  selector: {matchLabels: {app: shop}}
  strategy: {rollingUpdate: {maxSurge: 1, maxUnavailable: 0}}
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
          env: [{name: LOAD_SECONDS, value: "40"}, {name: WAIT_MS, value: "500"}]
          livenessProbe:
            httpGet: {path: /ready, port: 8080}
            periodSeconds: 5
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
```

**Step 1: the loop.** Predict after how many seconds the first restart comes.

> Run it yourself: `kubectl apply -f serve.yaml && kubectl get pods --watch`

Then read `kubectl describe pod -l app=shop`. Under `Events` you should find the name of the probe that failed. This is the fastest way to tell a killed container from a crashed one.

**Step 2: the repair.** Change the liveness path to `/live`, and add:

```yaml
          startupProbe:
            httpGet: {path: /ready, port: 8080}
            periodSeconds: 5
            failureThreshold: 24
```

Is that enough for 40 seconds? Work out the guaranteed time first. Apply the file, and wait for `kubectl rollout status deployment/shop`.

**Step 3: an update under load.** Start the traffic, and 20 seconds later restart all pods from a second window:

> Run it yourself: `python code/model_service/load_test.py --targets shop=8081 --rate 30 --seconds 240`, and in the second window `kubectl rollout restart deployment/shop`

Then do it again with draining: `kubectl set env deployment/shop -c service DRAIN_SECONDS=5`, wait for the rollout, and repeat. Run each version at least three times.

- **Losses without draining, none with it:** the 2 seconds of old news from section 3, now real.
- **No losses in either:** on one machine the news travels fast. That is good luck, not proof. A cluster with many machines and an outside load balancer is slower.
- **Losses in both:** read the reasons. A "timeout" is not a closed port. Perhaps your laptop is too small for four pods.

**Step 4: a bad version.** Point the service at a model that does not exist:

```bash
kubectl set env deployment/shop -c service MODEL_PATH=/model/missing.json
kubectl rollout status deployment/shop --timeout=90s
kubectl get pods
kubectl rollout undo deployment/shop
```

Keep the traffic running while you do it. The new pod should never become ready, so no old pod is stopped, and nobody outside should notice. `rollout undo` goes back to the version before. It brings back the Deployment's settings only. If a shared volume now holds another model, that stays.

**Optional, with a GPU.** Put the vLLM container from section 7 into a Deployment, on a cluster that already has a GPU. A cloud GPU bills by the hour, also while the model loads and while nobody asks. Set a budget alert first (lesson [9.10](../beginner/10-identity.md)). Watch how long the first start takes, and the second. At the end, delete the Deployment **and** the GPU machines, and check in the cloud's list that none is left.

### Delete everything

```bash
kind delete cluster --name serve
kind get clusters
```

The list must not contain `serve`.

## 11. Where it breaks

**Ready, and wrong.** A probe says that the model is loaded. It does not say that the answers are good. A file with the wrong model passes every check in this lesson. Send a few known rows after each update, and compare.

**All copies on one machine.** Four replicas on one node die together. Spread them (lesson 9.20).

**Long connections.** A client that keeps its connection stays on the old pod, whatever the weights say. Streams of text make this common.

## Exercises

**1. By hand.** A model loads in 80 seconds, on a bad day in 200. The period is 10 seconds. Which `failureThreshold` guarantees twice the bad day?

**2. By hand.** 3 replicas, `maxSurge: 1`, 60 requests per second, routers notice after 3 seconds, no draining. How many requests does an update lose?

**3. By hand.** 5 GPU pods run at 70% load. There is no spare GPU. Can you update with `maxUnavailable: 1`? And with 2?

**4. Read the signs.** `RESTARTS` is 14, the log ends in the middle of loading, and the exit code points to a signal. What do you check first?

**5. Build.** Add a database to the simulation: a time span in which every liveness check fails. How long is the service away, compared with the database?

<details>
<summary>Answers</summary>

1. We need $(f - 1) \times 10 \ge 400$, so $f = 41$.

2. 4 pods share the traffic while one is stopped: $60/4 = 15$ per second. $15 \times 3 = 45$ per stop, and 3 stops make 135.

3. With one away, 4 pods carry the load of 5: $70 \times 5/4 = 87.5\%$. Possible, but tight. With two away it is $70 \times 5/3 = 117\%$. No.

4. `kubectl describe pod`, under `Events`: which probe failed? Then compare the load time with the guaranteed time of that probe.

5. If the database is away for longer than the liveness probe waits, all pods restart. The service is then away until the database is back *and* the model is loaded, plus the growing waits between restarts.
</details>

## Check yourself

<details>
<summary>Why not simply give the liveness probe 300 seconds of patience?</summary>

It would survive loading, and a server that hangs later would also stay broken for 300 seconds. The startup probe separates the two.
</details>

<details>
<summary>You have a perfect readiness probe. Why does an update still lose requests?</summary>

The losses come at the stop. SIGTERM and the news to the routers start at the same time, so requests still arrive at a closed port. Draining repairs that.
</details>

<details>
<summary>A PDB says minAvailable 1, and there is one replica. What happens at the next machine update?</summary>

The eviction is refused, again and again. The machine cannot be emptied until somebody changes the budget, adds a replica or uses force.
</details>

## Summary

- Startup asks "finished?", readiness asks "traffic?", liveness asks "broken for good?". Only readiness does not restart.
- Set the startup probe from the slowest load time: $(\text{failures} - 1) \times \text{period}$ must be clearly larger.
- Liveness must never depend on another system.
- An update needs an honest readiness probe at the start of a pod, and draining at its end.
- Replicas split traffic roughly. Gateway API weights split it exactly, and take it back quickly.
- With GitOps, a loop in the cluster follows git. A change by hand is undone, and going back is a commit.
- Start with a plain Deployment. Add KServe when you copy the same file for many models.
- Language models want a door that knows which pod has read the prompt before. For a few pods, a plain Service is enough.

**Next: [9.24 Storage and Secrets in Kubernetes](24-storage-in-kubernetes.md).** The service runs and survives its updates. But a new pod starts with an empty disk, and it needs its weights and its keys from somewhere.

## Further reading

- [Probes](https://kubernetes.io/docs/concepts/workloads/pods/probes/) and [termination of pods](https://kubernetes.io/docs/concepts/workloads/pods/pod-termination/) in the Kubernetes documentation.
- [Traffic splitting](https://gateway-api.sigs.k8s.io/guides/user-guides/traffic-splitting/) in the Gateway API guide.
