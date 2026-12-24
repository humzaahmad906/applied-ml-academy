# 9.19 Kubernetes Is a Loop

Delete a running container on your laptop and it is gone. Delete one in a Kubernetes cluster and a new one takes its place, although nobody asked for it. This lesson explains who did that. Answer that question for every change in a cluster, and you understand most of Kubernetes.

By the end you will be able to:

- explain the difference between what you ask for and what is there, and who closes the gap
- name the part of the cluster behind each change
- work out how many copies exist during an update, and why an update can get stuck
- write a controller that survives lost messages
- say when a cluster is the wrong tool

**You need:** lessons 9.5 (containers) and 9.7 (the model service, alive and ready). Docker, `kind` and `kubectl` for the lab. **Time:** about 3 hours with the lab.

The code is [`code/reconcile_lab.py`](../code/reconcile_lab.py). It was tried only on small toy settings. The cluster lab has not been run.

## 1. The problem

You want four copies of a model service on two machines. The first idea is a script:

```bash
for i in 1 2 3 4; do
  ssh "node$((i % 2))" docker run -d model-service:v1
done
```

It works on the day you run it. At night one machine restarts, and two copies are gone. The script finished hours ago, so it cannot notice.

Run it again and you have six copies, because the script says "start four", not "there should be four". So teach it to count first, to run again and again, and to know which containers are its own. At the end of that road you have built three things:

1. a place that stores **what you want**
2. a way to see **what is there**
3. a program that compares the two forever, and acts on the difference

That is Kubernetes. The third part is called a **control loop**, and the program that runs it is a **controller**. The Kubernetes documentation [uses a thermostat](https://kubernetes.io/docs/concepts/architecture/controller/) as its example: you set a temperature, and it switches the heating on and off to reach it.

## 2. The parts

A **cluster** is a group of machines, called **nodes**, plus a **control plane** that manages them. These are [the main parts](https://kubernetes.io/docs/concepts/overview/components/):

| Part | Job |
|---|---|
| API server | the only door. Everybody reads and writes here |
| etcd | the database behind it |
| controller manager | runs the built-in controllers |
| scheduler | picks a node for each new pod |
| kubelet, on every node | starts containers and reports how they are |

![Every part talks only to the API server](../images/control-loop.svg)

Arrows between the parts are missing from the picture. The scheduler never calls a kubelet. Each part reads the store, does one small thing, and writes the result back. The next one sees that something changed.

This looks like a detour, but it buys a lot. If the scheduler is down for a minute, new pods wait in the store without a node, and it finds them there when it returns.

The drawing in the official documentation shows the same parts by place. Three names are new. The *cloud controller manager* talks to your cloud, for example to order a load balancer. *kube-proxy* runs on each node and leads traffic for a Service to its pods; some network add-ons replace it. *CRI* is the interface through which the kubelet asks a container runtime to start containers. The light blue boxes are parts that not every cluster has.

![A cluster: the control plane with API server, etcd, scheduler, controller manager and cloud controller manager, and nodes with kubelet, kube-proxy and pods.](../images/kubernetes-cluster-architecture.svg)

<sub>Picture: ["Kubernetes cluster components"](https://kubernetes.io/docs/concepts/architecture/) by The Kubernetes Authors, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Unchanged.</sub>

You will meet this official drawing often. Follow the arrows between the parts: all of them lead to the API server, and only the API server talks to etcd.

### Wanted and actual, in one object

Everything in the store is an **object**: a record with a kind, a name and some fields. Most have two halves:

- **`spec`**: what is wanted. Mostly you write this.
- **`status`**: what is there. The cluster writes this.

"Is my service fine?" becomes: does the status match the spec? And if not: whose job is it to close this gap?

## 3. Five objects

**Pod.** One or more containers that run on the same node and share one network address. It is the smallest thing that Kubernetes places. A pod is never moved. If its node dies, that pod is lost, and somebody has to make a *new* one, with a new name and a new address.

**Deployment.** "I want 4 pods from this template." This is what you write for a service. It does not create pods itself. It creates a **ReplicaSet**, one per version of the template, and the ReplicaSet creates the pods.

**Service.** Pods come and go, so their addresses change. A Service is one stable name and address in front of all pods with a certain label. It sends traffic only to those that are ready, in the sense of lesson 9.7.

**ConfigMap.** Settings kept outside the image, given to the container as environment variables or files. Not for secrets (lesson 9.15).

**Namespace.** A folder for names. Two teams can both have a Deployment called `model` in different namespaces. Rights and quotas can be set per namespace. A namespace alone does not block network traffic between teams.

### Labels hold it together

A **label** is a small key and value on an object, such as `app: model`. A **selector** is a question about labels: "all pods with `app: model`". A Deployment and a Service both find their pods with a selector.

In the Deployment of our lab (section 7), `app: model` appears twice: in the selector, which says "these pods are mine", and in the template, so that new pods carry it.

### Labels can also close doors

By default every pod may call every other pod, also across namespaces. If one container in the cluster is taken over, it can reach your model, the database and everything else. A **NetworkPolicy** is a list of what is allowed, and it finds its pods by label:

```yaml
apiVersion: networking.k8s.io/v1
kind: NetworkPolicy
metadata: {name: model-in}
spec:
  podSelector: {matchLabels: {app: model}}     # whom it protects
  policyTypes: [Ingress]
  ingress:
    - from: [{podSelector: {matchLabels: {role: shop}}}]
      ports: [{port: 8080}]
```

There is no "deny" to write. As soon as one policy selects a pod for a direction, [everything not on a list is closed](https://kubernetes.io/docs/concepts/services-networking/network-policies/) in that direction. Several policies only add up. Work out four calls to port 8080 of the model:

| Caller | Result | Why |
|---|---|---|
| pod with `role: shop`, same namespace | allowed | it is on the list |
| pod without the label | blocked | the model is selected, and nothing allows this caller |
| pod with `role: shop` in another namespace | blocked | a `podSelector` alone looks only at the policy's own namespace |
| the health check from the pod's own node | allowed | always |

The model itself may still call out, since the policy names only `Ingress`. For the other direction use `Egress`, and allow port 53 to the cluster's DNS too. Otherwise every name lookup fails, and it looks like a broken network.

Two traps. The port is the *pod's* 8080, not the Service's 80. And a policy is only a wish in the store: if the cluster's network add-on does not support it, [nothing happens and nobody warns you](https://kubernetes.io/docs/concepts/services-networking/network-policies/). On Amazon's EKS, for example, you must [switch it on](https://docs.aws.amazon.com/eks/latest/userguide/cni-network-policy-configure.html). So always test a call that must fail.

## 4. Who did what?

Now we can answer the question from the start. You delete one of four pods:

1. **You** remove the pod object from the store.
2. The **ReplicaSet controller** counts 3, wants 4, and creates one pod object. No container exists yet.
3. The **scheduler** sees a pod without a node and writes a node name into it.
4. The **kubelet** of that node sees a pod with its name on it, and starts the container.
5. When the readiness check passes, the kubelet reports the pod as ready.
6. The **Service** gets the new address into its list of ready pods, and traffic arrives.

Nobody planned these six steps. Each part closed its own small gap. This also tells you where to look when something is stuck. A pod object without a node: look at the scheduler (lesson 9.20). A node but no running container: look at the kubelet, often an image that cannot be pulled. No pod object at all: look at the ReplicaSet.

## 5. An update, by hand

You change the image from v1 to v2. The Deployment controller sees that no ReplicaSet has this template, so it makes a new one with 0 pods. Then it moves the pods over in small steps, inside two limits:

- **`maxSurge`**: how many pods may exist *above* the wanted number
- **`maxUnavailable`**: how many may be *missing* from the wanted number

With 4 replicas, `maxSurge: 1`, `maxUnavailable: 0`, there are at most $4 + 1 = 5$ pods, and at least $4 - 0 = 4$ available.

| Step | Old pods | New pods | Total | Available |
|---|---|---|---|---|
| start | 4 | 0 | 4 | 4 |
| create one new pod, not ready yet | 4 | 1 | 5 | 4 |
| the new one is ready | 4 | 1 | 5 | 5 |
| remove one old pod | 3 | 1 | 4 | 4 |
| create the next one | 3 | 2 | 5 | 4 |

Why does it wait in row two? It cannot add, because the total is at 5. It cannot remove, because available is at 4. The only thing that can unlock it is a new pod that becomes ready. After four such rounds all pods are new.

Now you can estimate the time. If loading the model takes an example 60 seconds, this update needs at least $4 \times 60 = 240$ seconds. With `maxSurge: 4`, all four new pods load at the same time, so about 60 seconds, but for that minute you need room for 8 pods.

### What a GPU changes

Suppose each pod needs one GPU, and you own exactly four. With `maxSurge: 1` the fifth pod finds no GPU and waits. Nothing can be removed before it is ready. **The update is stuck, and every part is doing its job.**

You have two ways out. Keep one spare GPU, or set `maxSurge: 0` and `maxUnavailable: 1`. Then an old pod leaves first, and you serve with three for a while. Both limits cannot be 0, since then no step would be allowed.

If you set nothing, both are [25%](https://kubernetes.io/docs/concepts/workloads/controllers/deployment/). Surge is rounded up and unavailable is rounded down. For 4 replicas both are 1, so expect between 3 and 5 pods. For 10 replicas surge is 3 and unavailable is 2.

### A version that never gets ready

The same waiting protects you. If v2 crashes at the start, the update stops at 4 old pods and 1 broken new one. Customers still get v1.

But nobody rescues it. After [`progressDeadlineSeconds`](https://kubernetes.io/docs/concepts/workloads/controllers/deployment/) (600 by default) the Deployment gets a note in its status that progress has stopped, and that is all. Going back is your decision: `kubectl rollout undo`.

It protects you only if "ready" means something. Without a readiness check, a pod counts as ready once its containers run, and a service that answers only errors would replace all four good pods.

## 6. Build it

Our cluster is a dictionary. `Store.save` writes an object, and leaves a message for whoever looks after it. The ReplicaSet controller is short:

```python
def replicaset_controller(store, name):
    me = store.objects[name]
    pods = store.every("Pod", owner=name)
    for _ in range(me["replicas"] - len(pods)):
        store.save("replicaset controller", f"{name}-{next(store.numbers)}", kind="Pod",
                   owner=name, image=me["image"], node=None, age=0, ready=False)
    pods.sort(key=lambda p: p["ready"])                       # pods that are not ready go first
    for pod in pods[:max(0, len(pods) - me["replicas"])]:
        store.delete("replicaset controller", pod["name"])
```

(The real function also reports how many pods are ready.)

Read what it receives: only a name, not "a pod died" or "add one". It works out the difference itself. So one call repairs one missing pod or three, and a second call does nothing.

The Deployment controller holds the table from section 5 in a few lines. First it lets the new set grow, but not above the surge limit:

```python
total = new["replicas"] + sum(s["replicas"] for s in old)
grow = min(wanted + me["surge"] - total, wanted - new["replicas"])
```

Then it shrinks the old sets while enough pods stay available. It never touches a pod. It only changes the wanted number in a ReplicaSet, and the other controller does the rest.

### A lost message must do no harm

Why not send exact messages, such as "one pod died, start one"? Compare two designs:

- **By counting messages.** Keep a number in memory. Subtract one when you hear about a loss, and start one.
- **By looking.** Treat any message as "something changed over there". Then read the real state.

Four pods are wanted, and two die. One of the two messages gets lost.

The counting program believes 3, starts one, and believes 4. In truth there were 2, and now there are 3. **It will never find out.** Its belief is 4, the wanted number is 4, and no more messages will come. Each lost message leaves a permanent error, and the errors add up.

The looking program gets one message, reads the store, finds 2, and starts two. If *both* messages were lost, it would do nothing for a while. So our `tick` looks at every object again after some time, message or not. Any later look repairs all earlier losses at once.

This design has a name: **level-triggered** (react to the state) against **edge-triggered** (react to the change). Real controllers get changes through a **watch**, a stream of news from the API server. When a watch falls too far behind, the server answers [410 Gone](https://kubernetes.io/docs/reference/using-api/api-concepts/), and the client must fetch the full list again. That works only because a full list is always enough.

You can use the idea elsewhere. A nightly job that scores "all rows without a prediction" repairs yesterday's failure. A job for "today's rows" does not.

### The experiment

> Run it yourself: `python code/reconcile_lab.py`

Three parts:

1. **One deleted pod**, with the name of the actor for each change. Compare it with section 4.
2. **An update under four settings.** Predict the most pods and the fewest ready pods for each before you look. Setting three has no free slot, like the GPU case.
3. **Pods killed while half of the messages are lost**, for five seeds. The baseline is the counting script, with the same number of kills and the same share of losses.

How to read part three: the wanted number is 4. If the counting script ends lower, it missed that many losses. If it ends at 4 for some seed, it was lucky. Try `--loss 0`: both designs should then agree, and the simpler one would do.

## 7. The lab: a real cluster on your laptop

[kind](https://kind.sigs.k8s.io/) runs each "node" as a Docker container. It costs nothing and needs a few GB of memory. The current release, 0.33, starts [Kubernetes 1.37 by default](https://github.com/kubernetes-sigs/kind/releases/tag/v0.33.0) (checked on 2026-12-23).

```bash
cat > cluster.yaml <<'YAML'
kind: Cluster
apiVersion: kind.x-k8s.io/v1alpha4
nodes: [{role: control-plane}, {role: worker}, {role: worker}]
YAML
kind create cluster --name loop --config cluster.yaml

docker build -t model-service:v1 code/model_service
docker tag model-service:v1 model-service:v2
kind load docker-image model-service:v1 model-service:v2 --name loop
```

The nodes cannot see the images on your laptop, so `kind load` copies them in. Our v2 has the same content as v1. For this lab, a new name is enough: any change of the template starts an update.

Save this as `model.yaml`:

```yaml
apiVersion: v1
kind: ConfigMap
metadata: {name: model-settings}
data: {WAIT_MS: "0"}
---
apiVersion: apps/v1
kind: Deployment
metadata: {name: model}
spec:
  replicas: 4
  strategy:
    rollingUpdate: {maxSurge: 1, maxUnavailable: 0}
  selector:
    matchLabels: {app: model}
  template:
    metadata:
      labels: {app: model}
    spec:
      volumes: [{name: model, emptyDir: {}}]
      initContainers:              # runs first: trains the tiny model
        - name: train
          image: model-service:v1
          command: ["python", "model.py"]
          volumeMounts: [{name: model, mountPath: /model}]
      containers:
        - name: model
          image: model-service:v1
          envFrom: [{configMapRef: {name: model-settings}}]
          volumeMounts: [{name: model, mountPath: /model}]
          readinessProbe:
            httpGet: {path: /ready, port: 8080}
            periodSeconds: 2
---
apiVersion: v1
kind: Service
metadata: {name: model}
spec:
  selector: {app: model}
  ports: [{port: 80, targetPort: 8080}]
```

An `emptyDir` is an empty folder that lives as long as the pod. Each pod trains its own model here, only to keep the lab short. Lesson 9.27 uses a separate training job.

```bash
kubectl create namespace shop
kubectl config set-context --current --namespace=shop
kubectl apply -f model.yaml
kubectl get pods --watch          # keep this open in a second terminal
```

`apply` does not start anything. It writes your wishes into the store and returns.

Ask the Service from inside the cluster, by name:

```bash
kubectl run ask --rm -it --restart=Never --image=model-service:v1 -- \
  python -c "import urllib.request as u; print(u.urlopen('http://model/ready').read())"
```

Now do five things. **Before each one, write down which part will act, and what you will see.**

| | Do this | Look at |
|---|---|---|
| 1 | `kubectl delete pod NAME` with one real name | `kubectl get events --sort-by=.lastTimestamp` names the source of each step |
| 2 | `kubectl set image deployment/model model=model-service:v2` | `kubectl get rs`: two ReplicaSets, one shrinks and one grows |
| 3 | `kubectl set image deployment/model model=model-service:nope` | the new pod cannot get its image. Count the old ones |
| 4 | `kubectl rollout undo deployment/model` | the broken ReplicaSet shrinks to 0. The four v2 pods never stopped |
| 5 | `docker stop loop-worker` | a node dies. Watch the pods on it, with a clock |

How to read them:

- **In step 2, more than five pods appear.** Look at their state. Pods that are *Terminating* [do not count](https://kubernetes.io/docs/concepts/workloads/controllers/deployment/) towards the limits, although they still use memory and GPUs until they are gone. So the "at most 5" from section 5 is about pods that are not already leaving.
- **In step 3, fewer than four old pods stay ready.** Check your limits with `kubectl describe deployment model`.
- **In step 5, nothing happens for minutes.** That is by design. The cluster first decides that the node is really gone. Then pods stay bound to it for [5 more minutes by default](https://kubernetes.io/docs/concepts/scheduling-eviction/taint-and-toleration/), because a short network fault should not restart everything. The Service stops sending traffic there sooner. With only one replica, those minutes are an outage.

Last, close the door. Save the policy from section 3 as `policy.yaml`. kind supports policies [since version 0.24](https://github.com/kubernetes-sigs/kind/releases/tag/v0.24.0).

```bash
kubectl apply -f policy.yaml
for role in shop stranger; do
  kubectl run ask-$role --labels role=$role --rm -it --restart=Never --image=model-service:v1 -- \
    python -c "import urllib.request as u; print(u.urlopen('http://model/ready', timeout=5).status)"
done
```

`shop` should get an answer, and `stranger` should fail, normally with a timeout. If both get one, the policy is not enforced. If neither does, check the labels and the port.

Delete everything:

```bash
kind delete cluster --name loop
kind get clusters
docker rmi model-service:v2
rm cluster.yaml model.yaml policy.yaml
```

`kind get clusters` must not list `loop` any more.

## 8. Where it breaks

**Two Deployments with the same labels.** You copy `model.yaml` for a second model, change the name, and forget the labels. Think of controllers that count only by label. Set A wants 3 and set B wants 2. A sees 2 pods and adds one. B sees 3 and deletes one. A sees 2 again. This goes on forever.

Kubernetes makes this fight less likely. Each pod carries an [owner reference](https://kubernetes.io/docs/concepts/workloads/controllers/replicaset/) that names its ReplicaSet, and Deployments add a hash of the template to the labels. Still, the documentation warns that it [does not stop you](https://kubernetes.io/docs/concepts/workloads/controllers/deployment/) from overlapping, and that such controllers may behave in unexpected ways.

The Service knows nothing about owners. It selects `app: model` and gets all 5 pods. If traffic is spread evenly, model B answers 2 of 5 requests meant for A. No error appears, only wrong predictions. Give each Deployment its own label value.

**A pod without a parent.** `kubectl run` creates a pod that no controller wants. When its node dies, nobody replaces it.

**Changed settings that do not arrive.** You edit the ConfigMap, and the pods keep the old value. Environment variables are [read only at the start](https://kubernetes.io/docs/concepts/configuration/configmap/), and an edited ConfigMap is not a change of the pod template, so no update starts. Use `kubectl rollout restart deployment/model`.

**Working against the loop.** You run `kubectl scale` to 6, and the next `apply` of the file with `replicas: 4` puts it back. The loop follows the last thing written down, so change the file.

**The loop only knows what it checks.** All pods can be ready while the model gives bad answers. Watching the predictions is a subject for course 10.

## 9. When not to use a cluster

A control loop pays off when many things change without you: many services, machines and teams. The price is that somebody must upgrade the cluster, understand its network and rights, and be there when it fails.

| Your situation | Try first |
|---|---|
| One model, one machine, short outages are fine | Compose with a restart policy (9.7), or systemd (9.3) |
| One or a few services, uneven traffic | a managed container service (9.32) |
| Training now and then | a managed training job (9.30) |
| Many teams share GPUs, or many services share machines | a cluster |

## Exercises

**1. By hand.** A Deployment has 10 replicas and default limits. What are the most pods (not counting those that are leaving) and the fewest available ones during an update?

**2. By hand.** 6 replicas, one GPU each, 7 GPUs in the cluster. Loading takes 2 minutes. How long does an update take at least with `maxSurge: 1, maxUnavailable: 0`? And with `maxSurge: 1, maxUnavailable: 1`, if old pods free their GPU at once?

**3. Find the actor.** For each one, name the part to look at first. (a) `kubectl get pods` shows a pod with no node. (b) The Deployment says 4 wanted, and there are only 3 pod objects, for minutes. (c) All pods are ready, but `http://model` does not answer.

**4. Build the missing controller.** In `reconcile_lab.py`, delete `node0` from the store while pods run on it. The pods stay "ready" forever. Why? Write a controller that repairs it, and call it from `tick`.

**5. Break it.** In `replicaset_controller`, find pods by a shared label and not by owner. Start two ReplicaSets that want 3 and 2 with the same label. What does the history show after 100 ticks?

<details>
<summary>Answers</summary>

1. Surge is 25% of 10, which is 2.5, rounded up to 3: at most 13. Unavailable is 2.5 rounded down to 2: at least 8.
2. First case: one at a time, $6 \times 2 = 12$ minutes. Second case: the total may be 7 and at least 5 must be available. At the start, one new pod can be added and one old pod removed at once, which makes room for a second new one. So two load at a time: three rounds, $3 \times 2 = 6$ minutes. During that time only 5 pods serve.
3. (a) The scheduler. `kubectl describe pod` shows its reason. (b) The ReplicaSet controller could not create a pod, for example because a quota forbids it. Look at the events of the ReplicaSet. (c) The Service: its selector does not match the labels, or `targetPort` is wrong.
4. No part has the job to compare pods with nodes, so nobody sees the gap. The new controller reads all node names and deletes each pod whose node is not among them. The ReplicaSet controller then does the rest. You do not need to create pods yourself.
5. An endless exchange: one side creates and the other deletes, and the number of pods never settles. (In our toy store, the second one is told only at the regular look every 10 ticks, so the exchange is slow.)
</details>

## Check yourself

<details>
<summary>What does <code>kubectl apply</code> do when it returns with success?</summary>

It stored what you want. It does not tell you that anything runs. `kubectl rollout status deployment/model` waits for that.
</details>

<details>
<summary>An update stands still with one new pod waiting. Is Kubernetes broken?</summary>

Probably not. With `maxUnavailable: 0`, it may not remove an old pod before the new one is ready. Find out why the new one is not: no free GPU, no image, or a failing check.
</details>

## Summary

- You write down what you want. Controllers compare it with what is there, again and again, and close the gap.
- The parts never call each other. They read and write one store.
- An update keeps to two limits: wanted plus surge, and wanted minus unavailable. With `maxUnavailable: 0`, it needs spare room, also for GPUs.
- React to the state and not to the message. Then a lost message costs time and not correctness.
- Pods may all talk to each other until a NetworkPolicy selects them. Test a call that must fail.
- Labels decide what belongs together. A label used twice can mix two models without any error.

**Next: [9.20 Scheduling and GPUs](20-scheduling-and-gpus.md).** One line in our store said `node: None`. We look at how that gap is closed, and why a pod can wait while six GPUs are free.

## Further reading

All pages opened on 2026-12-23.

- Kubernetes, [Controllers](https://kubernetes.io/docs/concepts/architecture/controller/).
- Kubernetes, [Deployments](https://kubernetes.io/docs/concepts/workloads/controllers/deployment/).
