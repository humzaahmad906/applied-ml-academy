# 9.38 Upgrading a Running Cluster

Here is an example. A mail says that your cluster runs a version outside standard support. Nobody has touched it since it was built. The price of the control plane went from \$0.10 to [\$0.60 an hour](https://aws.amazon.com/eks/pricing/). That is $0.50 \times 730 = 365$ dollars more a month. And at the end of the extra time, the provider upgrades it on a day of its own choice.

The first idea is to press "upgrade" and choose the newest version. The button offers only the next one, and the gateway was never tested with it. Then a machine "drains" for an hour, because a rule of your own forbids it.

By the end you will be able to:

- plan the path from one version to another, for the control plane, the nodes and the add-ons
- find what the new version will no longer accept
- empty a node without losing a request, and see why a drain waits for ever
- work out how long the upgrade takes, and what really limits it
- choose between an upgrade in place and a second cluster

**You need:** [9.19](../intermediate/19-kubernetes-is-a-loop.md), [9.23](../intermediate/23-serving-on-kubernetes.md) (disruption budgets, draining), [9.26](../intermediate/26-find-the-fault.md), [9.36](36-sharing-a-cluster.md) and [Project 4](../intermediate/27-project-train-and-serve.md). For the lab: Docker, `kind`, and `kubectl` 1.36 or 1.37. **Time:** about 3 hours. **Cost:** none.

The code is in [`code/upgrade_lab.py`](../code/upgrade_lab.py). Its sums were tried on toy input. The cluster lab has not been run. Versions, dates and prices were read on 24 December 2026.

## 1. The calendar

A new minor version of Kubernetes, such as 1.37, comes about every four months. The project looks after the [three newest](https://kubernetes.io/releases/version-skew-policy/), each for about a year.

Providers add time of their own. Amazon gives a version [14 months of standard support, then 12 months that cost extra](https://docs.aws.amazon.com/eks/latest/userguide/kubernetes-versions.html). Version 1.34 left standard support on 2 December 2026. After the extra time, Amazon upgrades the control plane on a day that it does not announce, and leaves most nodes where they were.

So plan at least one upgrade a year. With $12 / 4 = 3$ new versions a year, it crosses three each time.

## 2. The path

Two rules from the [version skew policy](https://kubernetes.io/releases/version-skew-policy/) decide the route:

1. The API server may not skip a minor version.
2. The kubelet, the agent on each node, may never be newer than the API server, and at most three minor versions older.

We are at 1.34 and want 1.37. Move the nodes as late as the rules allow:

| Step | Control plane | Nodes | Distance |
|---|---|---|---|
| start | 1.34 | 1.34 | 0 |
| 1 | 1.35 | 1.34 | 1 |
| 2 | 1.36 | 1.34 | 2 |
| 3 | 1.37 | 1.34 | 3, the last one allowed |
| 4 | 1.37 | 1.37 | 0 |

![The control plane climbs in three steps, the nodes jump once](../images/upgrade-path.svg)

The nodes may jump, because you replace each one with a new machine.

If the nodes had been at 1.33, the distance after step 2 would already be 3. They would have to move before step 3, and once more at the end.

### Nodes late, or nodes each time?

| | Nodes once, at the end | Nodes after every step |
|---|---|---|
| Moves of every pod | 1 | 3 |
| Largest distance | 3, no room left | 1 |
| Way back for the control plane | open until the nodes move | the nodes must go back first, since they may not be newer |

Amazon [recommends](https://docs.aws.amazon.com/eks/latest/userguide/update-cluster.html) equal versions before each step. My advice: if all steps happen within some weeks, move the nodes once. If months lie between them, move the nodes each time. A distance of 3 blocks the next step.

`kubectl` has a rule too: at most one version older or newer than the API server.

## 3. Add-ons have a calendar too

In Project 4 you installed a gateway, a queue and a source of metrics. Each was tested with certain versions of Kubernetes:

| Add-on | Release | Kubernetes, says the project |
|---|---|---|
| [Envoy Gateway](https://gateway.envoyproxy.io/news/releases/matrix/) | 1.8 | 1.32 to 1.35 |
| | 1.10 | 1.34 to 1.37 |
| [metrics-server](https://github.com/kubernetes-sigs/metrics-server#compatibility-matrix) | 0.9 | 1.34 and newer |
| [Kueue](https://kueue.sigs.k8s.io/docs/getting-started/installation/) | 0.21 | 1.35 and newer |

Suppose that your cluster runs gateway 1.8. It must move **before** the control plane goes to 1.36, and it can move today, since 1.10 also knows 1.34. The new Kueue should come only **after** step 1.

So each add-on has a window in which both releases fit the control plane:

$$
\text{from } \max(\text{oldest of both}) \quad \text{to} \quad \min(\text{newest of both})
$$

For the gateway: from $\max(32, 34) = 34$ to $\min(35, 37) = 35$.

The window can be empty. An example tool: release 4 works with 1.32 to 1.34, release 5 with 1.35 to 1.37. Then you need a release in between, an hour without the tool, or a second cluster.

Remember the add-ons that nobody installed on purpose: the network, DNS, and `kube-proxy`, which follows the distance rule of the kubelet.

## 4. What the new version refuses

Objects have a version in their first line, such as `autoscaling/v2`. Kubernetes sometimes stops serving an old form. The [official list](https://kubernetes.io/docs/reference/using-api/deprecation-guide/) says which one and when. Its last entry is for 1.32, so our path loses nothing. Older clusters were less lucky: 1.26 removed the autoscaler form `autoscaling/v2beta2`.

**The autoscaler in the cluster goes on working**, because the API server translates stored objects. But the file in git still says `v2beta2`, and so does the chart. The upgrade goes well on Tuesday, and the release on Thursday fails.

So look in two places:

1. **In the files.** `python code/upgrade_lab.py removed 1.37 FOLDER` searches YAML files for six well-known forms. Render templates first (`helm template`).
2. **In the API server.** It keeps a [metric](https://kubernetes.io/docs/reference/instrumentation/metrics/) for old forms that somebody has asked for, with the release that removes them:

```bash
kubectl get --raw /metrics | grep apiserver_requested_deprecated_apis
```

The files show what *you* wrote, the metric what *others* ask for. A tool that runs once a month appears only after it has run.

**A new form can have a new meaning.** In a disruption budget of the old form `policy/v1beta1`, an empty selector chose no pods. In `policy/v1` it chooses *all* pods of the namespace.

**The list names forms, not behaviour.** [Amazon's notes for 1.35](https://docs.aws.amazon.com/eks/latest/userguide/kubernetes-versions-standard.html) say that the kubelet now refuses by default to start on a node with the old "cgroup v1", and that 1.35 is the last version for containerd 1.x. No search in YAML files finds that. Read the notes of **every** version that you cross.

## 5. Three words for other people's software

A **custom resource definition** (CRD) adds a new kind of object to the API server. After that, `kubectl get` works for it as for pods. `HTTPRoute` (9.23) came this way.

An [**operator**](https://kubernetes.io/docs/concepts/extend-kubernetes/operator/) is a control loop (9.19) for such a kind. You write "one database with two copies", and it creates the pods and disks and looks after them.

**Helm** installs a package of YAML, a *chart*, filled in with your values.

**The trap:** if a chart keeps its definitions in the folder `crds/`, they are installed the first time. After that, Helm [does not upgrade or delete them](https://helm.sh/docs/chart_best_practices/custom_resource_definitions/). So after `helm upgrade` a new operator meets old definitions, and complains about unknown fields. Read the chart's notes, and apply the new definitions first. Never delete a CRD to repair this: all objects of that kind go with it.

**Kustomize** is part of `kubectl` (`kubectl apply -k`). You keep [one base and small changes](https://kubernetes.io/docs/tasks/manage-kubernetes-objects/kustomization/) for each environment. With either, look at `kubectl diff` before each step.

## 6. Empty a node

**Cordon** means that no new pod may come. **Drain** cordons the node and then asks each pod to leave:

```bash
kubectl drain NODE --ignore-daemonsets --delete-emptydir-data --timeout=10m
```

The [first switch](https://kubernetes.io/docs/reference/kubectl/generated/kubectl_drain/) leaves pods alone that belong on every node, such as the network. The second accepts that data in an `emptyDir` is lost.

Each eviction is a request, and the API server compares it with the disruption budget (9.23). Look at the whole cluster:

| Service | Pods, budget | What a drain does |
|---|---|---|
| A | 4, at least 3 | one at a time |
| B | 2, at least 2 | waits for ever |
| C | 3, no budget, all on this node | all three stop at the same moment |
| D | 3, at least 2, but one is broken | waits, although the sum looks right |
| E | a training job of six hours, no budget | stopped at once |

- **B** blocks every upgrade, and nobody notices until the first. `kubectl get pdb -A` shows the allowed disruptions. Look for zeros *before* the day.
- **C** is the quiet one. The drain succeeds, and the service is away until new pods are ready. Give it a budget, and spread its pods (9.20).
- **D:** the broken pod counts as already away, so no healthy one may leave. Repair it first.
- **E** finishes first, or continues from its checkpoint (9.22).

**After the drain, nothing comes back.** `kubectl uncordon` allows new pods on the node and does not move old ones. At the end, restart the large services once and look at the spread.

### When the provider drains

A drain by hand waits as long as you let it. A provider may not:

| | A budget blocks the drain |
|---|---|
| Amazon, managed node group | the upgrade [fails after 15 minutes](https://docs.aws.amazon.com/eks/latest/userguide/managed-node-update-behavior.html), unless you set the force flag. Then the pods are deleted |
| Google Cloud, surge upgrade | the budget counts [for up to one hour](https://docs.cloud.google.com/kubernetes-engine/docs/concepts/node-pool-upgrade-strategies), then the pods are removed by force |
| Azure, forced upgrades of old versions, from June 2027 | [can override](https://learn.microsoft.com/en-us/azure/aks/supported-kubernetes-versions) a budget that blocks |

## 7. How long does it take?

12 nodes, and an example of 10 minutes for each: start the new one, drain the old one, delete it. One by one that is $12 \times 10 = 120$ minutes. In groups of three:

$$
\left\lceil \frac{12}{3} \right\rceil \times 10 = 40 \text{ minutes}
$$

The groups need three extra nodes: $3 \times 40/60 \times 0.10 = 0.20$ dollars, at an example \$0.10 an hour. Money is no argument, but quota is (9.29). With GPUs there may be no spare node at all. Then the old one goes first, and the service runs with less (9.23).

### What really limits it

Now add one service: 24 pods, two on each node, at least 23 must stay, and a new pod loads its model for 150 seconds. The budget lets one pod go at a time, **in the whole cluster**, however many nodes you drain at once:

$$
24 \times 150 = 3{,}600 \text{ s} = 60 \text{ minutes}
$$

That is more than the 40 minutes for the nodes, and larger groups will not help. A budget of `maxUnavailable: 25%` allows 6 at a time, so four rounds: $4 \times 150 = 600$ seconds, 10 minutes. Can 18 pods carry the load of 24? If they run at 60%, they reach $60 \times 24/18 = 80\%$ during the move. Yes, but not at the peak hour.

**The slowest budget sets the speed.** Look for the largest $\text{rounds} \times \text{load time}$ first.

## 8. Is there a way back?

In place, only a small one, and only if your provider offers it:

- Amazon can take the control plane back by one version, [within 7 days](https://docs.aws.amazon.com/eks/latest/userguide/rollback-cluster.html). The data in the cluster store stays as it is. Add-ons and most nodes do not go back by themselves.
- Google Cloud has a [two-step upgrade](https://docs.cloud.google.com/kubernetes-engine/docs/concepts/cluster-upgrades) of the control plane, with a time for testing in which you can return.

If you do steps 1 to 3 on one day and then find that 1.35 broke something, you can return to 1.36 and no further. So leave some days between the steps, and do not build the plan on this offer.

### The second cluster

Build a new cluster at 1.37, apply the same files, compare the answers, send it a small share of the traffic, then all. Delete the old one later. By hand, for 3 days with 6 nodes and a fee, each at an example \$0.10 an hour:

$$
3 \times 24 \times (6 \times 0.10 + 0.10) = 72 \times 0.70 = 50.40 \text{ dollars}
$$

That is less than one hour of work at the \$80 of lesson 9.32. So the machines do not decide. This does:

| | In place | Second cluster |
|---|---|---|
| Steps from 1.34 to 1.37 | 3 and 1 | 1 |
| Way back | poor | send the traffic back ([11.22](../../11-system-design/intermediate/22-migrations.md)) |
| Room needed | a few nodes | everything twice, also quota and GPUs |
| Disks in the cluster | stay | must be copied while nobody writes |
| Names, addresses | stay | new ones for every caller |
| Cloud rights of the pods (9.15) | stay | must be set up again |

**My recommendation.** In place, if you are up to three versions behind or the cluster holds disks. A second cluster, if it holds no disks, all files are in git and you are far behind: from 1.32 with nodes at 1.30 to 1.37, `path` counts eight steps.

**What would change my mind?** Against a second cluster: GPUs that I cannot get twice, or a first try in which something was missing from git. Against in place: a test upgrade that needed repairs by hand.

## 9. The plan on one page

An example for our path. The last column needs a name, not "the team":

| | Step | Check | Stop if | Who |
|---|---|---|---|---|
| 1 | read the notes of 1.35, 1.36 and 1.37 | each point has an answer | one has none | |
| 2 | files and metric (section 4), budgets with 0 (section 6) | nothing found | something found | |
| 3 | do all of it on a test cluster | known rows give known answers | any surprise | |
| 4 | gateway to 1.10 | traffic, errors | error budget burns faster than normal | |
| 5 | control plane to 1.35 (then Kueue), 1.36, 1.37, days apart | one test release | it fails | |
| 6 | one node, then a day of waiting, then the rest | lost requests, Pending pods | a drain waits for more than 15 minutes | |
| 7 | `kubectl`, pipeline, the date of the next upgrade | nothing old is left | | |

Step 6 is a canary (lesson [10.22](../../10-mlops/intermediate/22-canary.md)). Release nothing else while the control plane moves.

Set an exclusion for the week of a big event. On Google Cloud, an upgrade that *you* start [ignores it](https://docs.cloud.google.com/kubernetes-engine/docs/concepts/cluster-upgrades).

If you run the control plane yourself, the [kubeadm page](https://kubernetes.io/docs/tasks/administer-cluster/kubeadm/kubeadm-upgrade/) has the steps. The backup is your work too.

## 10. The code

> Run it yourself: `python code/upgrade_lab.py`, then `python code/upgrade_lab.py path 1.35 1.33 1.37` with your own numbers

It plans four paths, and moves the nodes only when the next step would break the rule. Predict the number of steps first. Then put your own add-ons into `ADDONS`. Work first on any without a common version.

## 11. The lab: empty a node, then move house

**What this can cost:** nothing. Both clusters run in Docker. `kind` has no command for an upgrade in place, so our path stays on paper. **Do not mix two versions in one kind cluster.** No Docker? Do section 10 and predict the results. The images are from the [release page of kind 0.33](https://github.com/kubernetes-sigs/kind/releases/tag/v0.33.0).

```bash
docker build -t model-service:dev code/model_service

make_cluster() {   # name, port, image
  cat > kind.yaml <<EOF
kind: Cluster
apiVersion: kind.x-k8s.io/v1alpha4
nodes:
  - role: control-plane
    extraPortMappings: [{containerPort: 30080, hostPort: $2, listenAddress: "127.0.0.1"}]
  - {role: worker}
  - {role: worker}
EOF
  kind create cluster --name "$1" --image "$3" --config kind.yaml
  kind load docker-image model-service:dev --name "$1"
}
old() { kubectl --context kind-old "$@"; }
new() { kubectl --context kind-new "$@"; }

make_cluster old 8081 kindest/node:v1.36.4@sha256:099e049362a1526b2db71494e1947aae99bd16290d7c895f2b7ea312e3cbfaed
```

Save as `shop.yaml`:

```yaml
apiVersion: apps/v1
kind: Deployment
metadata: {name: shop}
spec:
  replicas: 4
  selector: {matchLabels: {app: shop}}
  template:
    metadata: {labels: {app: shop}}
    spec:
      volumes: [{name: model, emptyDir: {}}]
      initContainers:
        - name: train          # as in lesson 9.23
          image: model-service:dev
          command: ["python", "model.py"]
          volumeMounts: [{name: model, mountPath: /model}]
      containers:
        - name: service
          image: model-service:dev
          env: [{name: LOAD_SECONDS, value: "20"}, {name: DRAIN_SECONDS, value: "5"}]
          readinessProbe:
            httpGet: {path: /ready, port: 8080}
            periodSeconds: 2
          volumeMounts: [{name: model, mountPath: /model, readOnly: true}]
---
apiVersion: policy/v1
kind: PodDisruptionBudget
metadata: {name: shop}
spec:
  minAvailable: 3
  selector: {matchLabels: {app: shop}}
---
apiVersion: v1
kind: Service
metadata: {name: shop}
spec:
  type: NodePort
  selector: {app: shop}
  ports: [{port: 80, targetPort: 8080, nodePort: 30080}]
```

```bash
old apply -f shop.yaml
old rollout status deployment/shop
old get pods -o wide
python code/upgrade_lab.py answers 8081 > old.txt
```

**Test 1: a drain with a good budget.** Predict the lost requests, and the seconds if two pods sit on the node. Send traffic, and drain from a second window (define `old` there too):

> Run it yourself: `python code/model_service/load_test.py --targets shop=8081 --rate 20 --seconds 120`, and in the second window `old drain old-worker --ignore-daemonsets --delete-emptydir-data`

- **Nothing lost:** the budget kept three pods, and the 5 seconds of draining were enough (9.23). The drain should take more than 20 seconds, because the second pod waits until the first replacement has loaded.
- **Some lost:** read the reason. "No ready target" means that the test's own check met a pod that was leaving, and then held back for up to a second.

**Test 2: a budget that allows nothing.** All pods are now on the other worker. Open the first one again, and make the mistake of service B:

```bash
old uncordon old-worker
old scale deployment/shop --replicas=2
old patch pdb shop -p '{"spec": {"minAvailable": 2}}'
old get pods -o wide
old get pdb shop
old drain old-worker2 --ignore-daemonsets --delete-emptydir-data --timeout=60s
```

The drain should repeat its request until the time is over. The node stays cordoned. Repair it with a third pod: `old scale deployment/shop --replicas=3`, wait until it is ready, and drain again.

**Test 3: a second cluster.** On a small computer, run `kind delete cluster --name old` first and stop after `diff`.

```bash
make_cluster new 8082 kindest/node:v1.37.0@sha256:a1ed56cfb0e7b93589bdf97c8cd566405a265939e3620fc4f5de89adff580ae5
new apply -f shop.yaml
new rollout status deployment/shop
python code/upgrade_lab.py answers 8082 > new.txt
diff old.txt new.txt && echo "same answers"
```

If the answers differ, find out why first. If they agree, move the traffic. The load test plays the entrance: it sends to every target that is ready, in turn.

> Run it yourself: `python code/model_service/load_test.py --targets old=8081 new=8082 --rate 20 --seconds 60`, and after 20 seconds in the second window `old scale deployment/shop --replicas=0`

The old pods say "not ready" at once and serve for 5 more seconds, and the test asks every second. So little or nothing should be lost. To go back, scale the old one up again.

Delete everything:

```bash
kind delete cluster --name old
kind delete cluster --name new
kind get clusters
rm kind.yaml shop.yaml old.txt new.txt
```

The list must show neither `old` nor `new`.

## 12. Where it breaks

**The guard sits behind the door.** Some clusters check each new pod with a program that runs in the same cluster. If its only pod sits on the node that you drain, and no answer means no, then no pod can start, [not even the checker itself](https://kubernetes.io/docs/concepts/cluster-administration/admission-webhooks-good-practices/). Give it two pods on two nodes, and leave its own namespace out of the rule. The policy of lesson 9.36 runs inside the API server, without this problem.

**The test cluster is too clean.** It lacks the add-ons, old objects and odd budgets of production.

**The nodes were forgotten.** The control plane moved three times, the nodes never. Now the next step is forbidden.

## Exercises

**1. By hand.** Control plane 1.35, nodes 1.33, target 1.37. Which steps?

**2. By hand.** 6 pods, at least 5 must stay, and a new pod needs 90 seconds. How long does it take at least to move all six?

**3. By hand.** 20 nodes, 8 minutes each, in groups of 4. How long do the nodes take?

**4. Find the cause.** A drain has been waiting for an hour. What is your first command? Name three possible causes.

**5. Find the cause.** You upgraded a chart. Its operator now writes errors about an unknown field. What happened?

**6. Harder.** A service has one pod and one disk. How do you move it to a new node?

<details>
<summary>Answers</summary>

1. Control plane to 1.36 (distance 3). Nodes to 1.36, because the next step would make it 4. Control plane to 1.37. Nodes to 1.37. Two rounds of moving pods.

2. One at a time: $6 \times 90 = 540$ seconds, 9 minutes.

3. $20 / 4 = 5$ rounds, $5 \times 8 = 40$ minutes. A slow budget can make it longer.

4. `kubectl get pdb -A`. The budget allows 0 by its own numbers; a replacement is Pending; or a pod is not ready for another reason.

5. The chart brought a new operator, and the definition (CRD) is still the old one, because Helm skipped it. Apply the new definitions as the notes of that chart say.

6. There will be a gap: the old pod must release the disk before the new one can use it. Announce it, or first give the service a second copy with its own data, if the software can do that. A budget cannot turn one pod into two.
</details>

## Check yourself

<details>
<summary>Why does moving the nodes last keep a way back open?</summary>

Nodes may not be newer than the API server. While they are old, the control plane can still return, if the provider offers it.
</details>

<details>
<summary>Why is a budget of "2 of 2" worse than "1 of 2" for the users?</summary>

It never lets a pod go, so the upgrade stops, or somebody removes both by force. With "1 of 2" they leave one by one.
</details>

## Summary

- Upgrade at least once a year. The control plane goes one version at a time. Nodes are never newer, and at most three versions behind.
- Each add-on has a window in which its old and its new release both fit.
- The cluster translates its own objects, not the old forms in your files and charts.
- A budget that allows nothing blocks the drain, and no budget lets all pods go at once. The slowest budget sets the speed.
- A second cluster costs little money and gives a real way back, if your disks and files allow it.

**Next: [9.39 Losing a Region](39-losing-a-region.md).** An upgrade takes one node after the other. We plan for the day when all nodes are gone at once.

## Further reading

- [Version skew policy](https://kubernetes.io/releases/version-skew-policy/). Short, and it decides your path.
- [Safely drain a node](https://kubernetes.io/docs/tasks/administer-cluster/safely-drain-node/)
