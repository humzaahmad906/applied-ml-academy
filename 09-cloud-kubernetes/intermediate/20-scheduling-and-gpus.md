# 9.20 Scheduling and GPUs

Your cluster has six free GPUs. You ask for four, and your pod waits. The dashboard says "25% used", and the pod says "insufficient GPU". Both are right. This lesson shows how a pod gets its node, how good placement keeps GPUs usable, and what the ways to share one GPU really promise.

By the end you will be able to:

- explain any waiting pod by going through the nodes one at a time
- set requests and limits, and avoid GPUs that nobody can reach
- choose between packing and spreading
- say why half of a training job on the cluster can be worse than none of it
- choose between a whole GPU, a hardware slice and time slicing

**You need:** lessons 9.19 (the control loop) and 9.5 (CPU and memory limits). Docker, `kind` and `kubectl` for the lab, but no GPU. **Time:** about 3 hours with the lab.

The code is [`code/scheduler_lab.py`](../code/scheduler_lab.py). It was tried only on small toy settings. The cluster lab has not been run.

## 1. The problem

Two nodes, four GPUs each. Three pods arrive one after the other. They need 1, 1 and 4 GPUs.

![The same three pods, spread or packed](../images/packing.svg)

If the first two land on different nodes, 3 GPUs are free on each. That is 6 in total, but a pod runs on **one** node, and no node has 4. The third pod waits until one of the small ones ends.

If both small pods share a node, the other node stays empty and the big pod fits. Only the placement of the first two differs, and it was decided before anybody knew about the third.

So do not ask how many GPUs are free. Ask **how many are free together**.

## 2. What a pod asks for

Each container can state two numbers per resource:

- **Request**: what the scheduler sets aside. It is a booking.
- **Limit**: what the kernel enforces while the container runs.

```yaml
resources:
  requests: {cpu: "4", memory: 16Gi}
  limits: {memory: 24Gi, nvidia.com/gpu: 1}
```

**The scheduler looks at requests, not at use.** Suppose a node offers 16 CPU cores, and each pod requests 4 but uses only 1. Four pods fill the node, because $4 \times 4 = 16$. A fifth has to wait, while $16 - 4 \times 1 = 12$ cores do nothing. The node is full on paper and idle in reality. With requests that are too small, everything fits, and then the pods fight.

Going over a limit [has two results](https://kubernetes.io/docs/concepts/configuration/manage-resources-containers/). Too much CPU only makes you slower (lesson 9.5). Too much memory gets a process killed. If you set a limit and no request, the limit is used as the request.

**GPUs are simpler and stricter.** They come as [whole numbers](https://kubernetes.io/docs/tasks/manage-gpus/scheduling-gpus/), you put them under `limits`, and a request must be equal to it. You cannot ask for 0.5, and the scheduler never promises one GPU to two pods.

### GPUs that nobody can reach

A GPU pod also needs CPU cores, for loading data. Take a node with 4 GPUs and 32 cores. Each pod asks for 1 GPU and 16 cores. After two pods, $2 \times 16 = 32$ cores are booked. **Two GPUs are free, and no pod that needs a CPU can use them.** They are *stranded*.

A simple rule avoids it: ask for at most your share. Here that is $32 / 4 = 8$ cores per GPU, or a little less, since the system on each node needs some for itself. Do the same with memory.

## 3. Filter, then score

For each new pod, the scheduler [takes two steps](https://kubernetes.io/docs/concepts/scheduling-eviction/kube-scheduler/):

1. **Filter.** Throw out each node that cannot take the pod: too little left of some resource, a taint, a wrong label. If no node is left, the pod stays **Pending**.
2. **Score.** Give points to the rest, and take the best. Equal scores are decided at random.

The filter decides *whether* a pod runs. The score decides *where*, and so it decides what will still fit tomorrow.

### Two opposite ways to score

After placing the pod, how full would the node be? Take the average over the resources that the pod asks for. Then:

- **Pack** picks the fullest node that still fits.
- **Spread** picks the emptiest.

Work it out for the second pod. Both nodes have 32 cores and 4 GPUs, each small pod needs 2 cores and 1 GPU, and the first pod is on node 0:

| If the second pod goes to | Cores | GPUs | Average |
|---|---|---|---|
| node 0 | $4/32 = 0.125$ | $2/4 = 0.5$ | 0.3125 |
| node 1 | $2/32 = 0.0625$ | $1/4 = 0.25$ | 0.15625 |

Packing takes node 0, and spreading takes node 1.

**What does Kubernetes do by default?** Its main score for resources is [`LeastAllocated`](https://kubernetes.io/docs/reference/config-api/kube-scheduler-config.v1/): it prefers the emptier node, and it looks at CPU and memory. GPUs are not in that list. So a default cluster tends to spread, which hurts your big jobs.

Whoever controls the scheduler can switch it to packing and [add the GPU](https://kubernetes.io/docs/concepts/scheduling-eviction/resource-bin-packing/) with a high weight:

```yaml
apiVersion: kubescheduler.config.k8s.io/v1
kind: KubeSchedulerConfiguration
profiles:
  - pluginConfig:
      - name: NodeResourcesFit
        args:
          scoringStrategy:
            type: MostAllocated
            resources: [{name: nvidia.com/gpu, weight: 5}, {name: cpu, weight: 1}]
```

On a managed cluster you may not be able to change this. The lab shows a way that needs only the pod's own file.

**Spreading is not wrong.** If four copies of a service sit on one node, one failure takes all four. Pack training jobs and other short work. Spread the copies of one service.

### Packing is not perfect

Pods need 1, 2, 2 and 3 GPUs, in this order, on the same two nodes. That is 8 in total, so everything could run: 1 + 3 on one node, 2 + 2 on the other. Packing puts 1 and 2 on node 0. The next 2 does not fit there and goes to node 1. Now 1 and 2 GPUs are free, and the pod with 3 waits.

The scheduler could not know that a 3 would come, and it does not move running pods. Placing the biggest pods first helps: 3, 2, 2, 1 fits. You can do that when you know all jobs in advance.

## 4. Build it

A pod is a dictionary with `name`, `cpu`, `gpu` and `group`. A node has `name`, `cpu` and `gpu`. The filter returns the reason for a refusal:

```python
def refusal(pod, node, free):
    taint = node.get("taint")
    if taint and taint not in pod.get("tolerates", ()):
        return f"untolerated taint {taint}"
    for resource in ("cpu", "gpu"):
        if pod[resource] > free[resource]:
            return f"insufficient {resource}"
    return None
```

The two policies differ only in a sign:

```python
def pick(pod, nodes, free, policy):
    fitting = [n for n in nodes if refusal(pod, n, free[n["name"]]) is None]
    if not fitting:
        return None
    sign = 1 if policy == "pack" else -1
    return max(fitting, key=lambda n: sign * used_share(pod, n, free[n["name"]]))["name"]
```

`schedule(pods, nodes, policy, gang)` goes through the pods in order, and returns a node name or `None` for each. A pod that waits does not block the ones behind it. The real scheduler [also goes on](https://kubernetes.io/docs/concepts/scheduling-eviction/pod-priority-preemption/) with other pods. That keeps the cluster busy, but it has a victim: small pods can keep taking each GPU that becomes free, so that four are never free together, and a big pod starves.

### The experiment

> Run it yourself: `python code/scheduler_lab.py`

First it prints the example from section 1 with the reason per node. Then it compares the policies on 500 random sets of pods for 8 nodes. The test is fair because both policies get the same pods in the same order. And each set *can* fill the cluster exactly, so every GPU that stays idle is due to placement.

The score is the number of idle GPUs. The script prints the mean for both policies, the 95% range of the difference, as in lesson 2.14 (Confidence intervals and the bootstrap), and how often packing was better, equal or worse.

- **The range is above zero:** packing saves GPUs on this mix. Look also at how often it was worse, which an average hides.
- **Packing still leaves some GPUs idle:** expected, from the example with 1, 2, 2, 3.
- **All pods need 1 GPU** (change the sizes in `compare`): the policies must come out equal, since packing has nothing to protect.

One limit: no pod ever ends here. In a real cluster, pods end at different times and leave holes in any arrangement. Exercise 5 covers that.

## 5. All or nothing

A training job on six GPUs often needs six pods that work together in every step. Five pods without the sixth do nothing but wait.

Take 8 GPUs and two such jobs, A and B, of six pods with 1 GPU each. Their pods arrive in turns: A, B, A, B. After eight pods the cluster is full. A holds 4, B holds 4, and each waits for 2 more. Neither will ever let go. **All GPUs are booked, the bill runs, and nothing happens.**

The answer is **gang scheduling**: place all pods of a group, or none. In `schedule`, each group is tried on a copy of the free resources, and the copy is kept only if every pod found a place. With `gang=True`, A gets six GPUs and runs. B holds nothing, and 2 GPUs are free for a small job. When A ends, B starts.

It has a price. A gang needs many GPUs at the same moment, so it can wait for a very long time while small pods slip past. Then you need a queue with rules about whose turn it is. See lesson 9.22.

Kubernetes has its own gang scheduling, but it is [beta since version 1.37 and off by default](https://kubernetes.io/docs/concepts/scheduling-eviction/gang-scheduling/). It is still [opt-in in 1.38](https://kubernetes.io/blog/2026/12/16/kubernetes-v1-38-release/). Without it, people add a tool such as Kueue.

## 6. Who may go where

**Taints keep pods out.** GPU nodes are expensive, so a web server should not take their CPU cores. A **taint** is a mark on a node that says "not without permission". A **toleration** on a pod is that permission.

**Affinity pulls pods in.** A `nodeSelector` says "only nodes with this label", for example one type of GPU. *Node affinity* is the longer form, and can also express a wish ("prefer").

| The pod has | It may go to a GPU node | It may go to a CPU node |
|---|---|---|
| nothing | no | yes |
| a toleration | yes | yes |
| a node selector for GPU nodes | no, the taint stops it | no |
| both | yes | no |

**A toleration does not pull.** It opens the door, and the pod can still go elsewhere. A pod that requests a GPU is limited to GPU nodes anyway, by the filter. But a pod with a toleration and *no* GPU request can sit down on your most expensive node.

Who sets the taint? Google's GKE [adds it itself](https://docs.cloud.google.com/kubernetes-engine/docs/how-to/gpus) when the cluster also has a pool without GPUs, and adds the toleration to pods that request a GPU. It does not add the taint later to pools that already exist. In Azure's AKS [guide](https://learn.microsoft.com/en-us/azure/aks/use-nvidia-gpu), you pass the taint when you create the pool. So look:

```bash
kubectl get nodes -o custom-columns='NAME:.metadata.name,TAINTS:.spec.taints[*].key'
```

## 7. How a GPU becomes a number

Kubernetes does not know what a GPU is. A **device plugin**, a small program on each GPU node, tells the kubelet "I have 4 of `nvidia.com/gpu`". The scheduler sees only that number: not the memory size, not whether two GPUs share a fast link.

The node also needs the driver, and a container runtime that can hand the GPU to a container (lesson 9.6). NVIDIA's [GPU Operator](https://docs.nvidia.com/datacenter/cloud-native/gpu-operator/latest/overview.html) installs and updates all of this, with monitoring. Managed clouds offer node images with parts of it. Check which, so that you do not install the driver twice.

### Sharing one GPU

There are two common ways to share, and they promise different things.

**MIG** (Multi-Instance GPU) cuts one GPU into parts in hardware. Each part has its own memory and its own compute units. On an 80 GB H100, the smallest cut, `1g.10gb`, gives [up to 7 parts](https://docs.nvidia.com/datacenter/tesla/mig-user-guide/latest/supported-mig-profiles.html), each with 1/8 of the memory and 1/7 of the compute. A model that needs 6 GB fits in one part, so one card can carry seven copies. A model of 12 GB does not fit, however idle the neighbours are.

**Time slicing** lets the plugin report one GPU as several, for example 4. The pods take turns. NVIDIA says it plainly: there is [no memory or fault isolation](https://docs.nvidia.com/datacenter/cloud-native/gpu-operator/latest/gpu-sharing.html) between them.

Do the sum for one 80 GB GPU reported as 4. Four pods each load 25 GB. Three need 75 GB and fit. The fourth would bring it to 100 GB, so it fails with an out-of-memory error. Or it starts first, and one of the others fails. **The scheduler sees four free "GPUs" and says yes each time.** Asking for 2 of these slices does not buy twice the time, as the same page explains.

| | Whole GPU | MIG | Time slicing |
|---|---|---|---|
| Memory protected from neighbours | yes | yes | **no** |
| Compute units shared with neighbours | no | no | yes |
| Sizes | one | a fixed list | any count |
| Good for | training, large models | small models, several teams | notebooks and tests of people who trust each other |

### Asking for properties, not a number

With a plain count you cannot say "any GPU with at least 40 GB". **Dynamic Resource Allocation** (DRA) changes that. A driver publishes what each device can do, and a pod refers to a *claim* with conditions:

```yaml
apiVersion: resource.k8s.io/v1
kind: ResourceClaimTemplate
metadata: {name: big-gpu}
spec:
  spec:
    devices:
      requests:
        - name: gpu
          exactly:
            deviceClassName: example-device-class
            selectors:
              - cel:
                  expression: device.capacity["driver.example.com"].memory.compareTo(quantity("40Gi")) >= 0
```

The names are placeholders. Your driver defines the real ones. The core of DRA is [stable since version 1.35](https://kubernetes.io/docs/concepts/scheduling-eviction/dynamic-resource-allocation/), and devices that can be cut into parts [since 1.38](https://kubernetes.io/blog/2026/12/16/kubernetes-v1-38-release/).

Stable in Kubernetes does not mean finished in the driver. In NVIDIA's operator, whole GPUs and prepared MIG parts work through DRA, while [several sharing features are still alpha](https://docs.nvidia.com/datacenter/cloud-native/gpu-operator/latest/dra-intro-install.html) (checked on 2026-12-23). One cluster uses the old way or the new one, not both. If a count is all you need, stay with the device plugin. Look at DRA when you have mixed GPUs.

![Two ways from a GPU to a pod: a device plugin reports a count, and DRA publishes properties that are matched with a claim](../images/gpu-to-pod.svg)

Compare the indigo boxes: in the upper lane the store holds a number, in the lower one [it holds a description](https://kubernetes.io/docs/concepts/resource-management/dynamic-resource-allocation/how-dra-works/).

## 8. The lab: fake GPUs

To the scheduler, a GPU is only a number on a node. So we can invent some. Kubernetes lets you [add a number of any name](https://kubernetes.io/docs/tasks/administer-cluster/extended-resource-node/) to a node. We call it `example.com/gpu`. It costs nothing and runs on a laptop.

```bash
cat > gpus.yaml <<'YAML'
kind: Cluster
apiVersion: kind.x-k8s.io/v1alpha4
featureGates: {GenericWorkload: true}                     # gang scheduling, for part 4
runtimeConfig: {"scheduling.k8s.io/v1beta1": "true"}
nodes: [{role: control-plane}, {role: worker}, {role: worker}]
YAML
kind create cluster --name gpus --config gpus.yaml

for node in gpus-worker gpus-worker2; do
  kubectl patch node $node --subresource=status --type=json \
    -p '[{"op": "add", "path": "/status/capacity/example.com~1gpu", "value": "4"}]'
  kubectl taint node $node example.com/gpu=present:NoSchedule
done
kubectl describe nodes | grep example.com/gpu
```

This function starts a pod that only holds its GPUs. The part of the name before the dash becomes a label:

```bash
NEAR='{}'; GROUP=''
gpu_pod() {     # name, number of GPUs
  kubectl apply -f - <<YAML
apiVersion: v1
kind: Pod
metadata: {name: $1, labels: {uses: gpu, job: ${1%%-*}}}
spec:
  $GROUP
  affinity: $NEAR
  tolerations: [{key: example.com/gpu, operator: Exists, effect: NoSchedule}]
  containers:
    - name: hold
      image: registry.k8s.io/pause:3.8
      resources: {requests: {cpu: 100m}, limits: {example.com/gpu: $2}}
YAML
}
```

**Part 1: the default.** Predict the nodes first.

```bash
gpu_pod small-1 1; sleep 5; gpu_pod small-2 1; sleep 5; gpu_pod big-1 4
kubectl get pods -o wide
kubectl describe pod big-1
```

Read the event at the end of `describe`. It gives a reason for each group of nodes, like our `explain`. If `big-1` runs, both small pods share a node, so something else tipped the score. Compare the CPU requests in `kubectl describe node`.

**Part 2: packing from the pod's side.** We tell each GPU pod to prefer a node that already has one:

```bash
kubectl delete pods --all
NEAR='{podAffinity: {preferredDuringSchedulingIgnoredDuringExecution: [{weight: 100, podAffinityTerm: {topologyKey: kubernetes.io/hostname, labelSelector: {matchLabels: {uses: gpu}}}}]}}'
```

Repeat part 1. It is a wish and not a rule, so a pod still starts if that node is full. If the small pods do not share a node now, check the label `uses: gpu` on both.

**Part 3: a toleration does not pull, and does not check.** Neither of these pods asks for a GPU. Only the first has a toleration:

```bash
kubectl run guest --image=registry.k8s.io/pause:3.8 --overrides='{"spec": {"tolerations": [{"key": "example.com/gpu", "operator": "Exists"}]}}'
kubectl run stranger --image=registry.k8s.io/pause:3.8
```

Where does each one go? Explain it from the table in section 6. (The control plane node has a taint of its own.)

**Part 4: gangs.** Two jobs of six pods, created in turns:

```bash
kubectl delete pods --all; NEAR='{}'
for i in 1 2 3 4 5 6; do gpu_pod a-$i 1; gpu_pod b-$i 1; done
kubectl get pods -L job
```

Count the running pods per job. If neither has six, you have built the deadlock. If one job got all six, the order of arrival was kind to you. Now with groups:

```bash
kubectl delete pods --all
for job in a b; do kubectl apply -f - <<YAML
apiVersion: scheduling.k8s.io/v1beta1
kind: PodGroup
metadata: {name: $job}
spec: {schedulingPolicy: {gang: {minCount: 6}}}
YAML
done
for i in 1 2 3 4 5 6; do for job in a b; do
  GROUP="schedulingGroup: {podGroupName: $job}"; gpu_pod $job-$i 1
done; done
kubectl get pods -L job
```

One job should have six running pods and the other none. Delete the pods of the first, and watch the other. If both jobs have running pods, the groups had no effect: check `kubectl get podgroups`, and that the feature is on.

**Delete everything:**

```bash
kind delete cluster --name gpus
kind get clusters
rm gpus.yaml
```

## 9. Explain a Pending pod

Go through it in this order:

1. **Does it have a node?** (`kubectl get pod -o wide`) If yes, the scheduler is finished. Look at the image, the volumes or the container.
2. **What does the event say?** `kubectl describe pod`. "Insufficient" means requests. "Untolerated taint" means a missing toleration. "Didn't match node affinity/selector" means labels.
3. **Is the pod too big for *any* node, even an empty one?** Then waiting will not help. Compare it with `Allocatable` in `kubectl describe node`.
4. **Is enough free in total, but not together?** Section 1. Wait, move small pods, or pack.
5. **Are GPUs free, but no CPU or memory?** Section 2, stranded GPUs.
6. **No event at all?** Perhaps nobody is looking at the pod: the group is not complete, or a queue holds it back.

A Pending pod holds nothing on any node. It does not block others by itself. A *running* pod that waits for its partners, as in section 5, does hold a GPU.

## Exercises

**1. By hand.** Three nodes with 8 GPUs each. Pods of 2, 2, 2 and 8, 8 GPUs arrive in this order. What happens with spreading, and with packing? How many GPUs are idle in each case?

**2. By hand.** A node has 8 GPUs, 96 cores and 768 GB of memory. The system keeps 8 cores and 32 GB. What is the largest request per GPU for cores and memory, if all 8 GPUs should stay usable?

**3. Which reason?** A pod asks for 1 GPU and 4 cores. Node 1 has 2 GPUs and 2 cores free. Node 2 has 0 GPUs and 30 cores free. Node 3 is empty but tainted, and the pod has no toleration. Write the reason for each node. What is the cheapest fix?

**4. Choose.** (a) Twelve students try things in notebooks on two old GPUs without MIG. (b) Three customers' models, 8 GB each, on one 80 GB H100. (c) One model of 60 GB. Which way of sharing?

**5. Harder.** Give each pod an end time, and let new ones arrive over time. Compare the policies on how long the 4-GPU pods wait. Use the same arrivals for both, and at least 20 seeds. When does packing stop helping?

<details>
<summary>Answers</summary>

1. Spreading: one pod of 2 on each node, 6 free on each. Both big pods wait, and 18 GPUs are idle. Packing: all three on node 0 (6 used), and the big ones fill nodes 1 and 2. 2 GPUs are idle.
2. Cores: $(96 - 8)/8 = 11$. Memory: $(768 - 32)/8 = 92$ GB.
3. Node 1: insufficient CPU. Node 2: insufficient GPU. Node 3: untolerated taint. If the pod belongs on node 3, add the toleration. If the taint is there for good reason, ask whether 2 cores would be enough: then node 1 takes it.
4. (a) Time slicing. They trust each other, and nothing else works on that hardware. Tell them that one large notebook can break the others. (b) MIG, `1g.10gb` or a larger cut: customers need protected memory. (c) A whole GPU.
5. There is no single answer. Think about load: when the cluster is mostly empty, a whole node is free under either policy. When it is far too full, long queues hide the difference.
</details>

## Check yourself

<details>
<summary>Two training jobs each hold half of the cluster and make no progress. Which rule was missing?</summary>

All or nothing. With a gang, one job would run and the other would hold nothing.
</details>

<details>
<summary>Four pods share a GPU by time slicing. One uses more memory. Who is hurt?</summary>

Any of them. Whoever asks for memory next gets the error, also a pod that did nothing wrong.
</details>

## Summary

- A pod needs free GPUs *together* on one node. The total is not enough.
- Filter decides whether a pod runs, score decides where. The default score looks at CPU and memory, prefers empty nodes, and ignores GPUs.
- Pack jobs, spread copies of a service. Ask for no more than your share of cores and memory per GPU.
- Pods that work together need all or nothing.
- A taint keeps others out, and a toleration only allows. MIG protects memory, and time slicing does not.

**Next: [9.21 Scaling Up and Down](21-autoscaling.md).** So far, the number of pods and nodes was fixed. Now the traffic doubles, and the cluster has to notice.

## Further reading

All pages opened on 2026-12-23.

- Kubernetes, [Resource bin packing](https://kubernetes.io/docs/concepts/scheduling-eviction/resource-bin-packing/), with the score worked out by hand.
- NVIDIA, [Time-slicing GPUs](https://docs.nvidia.com/datacenter/cloud-native/gpu-operator/latest/gpu-sharing.html).
