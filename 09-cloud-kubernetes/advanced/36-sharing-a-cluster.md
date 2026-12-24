# 9.36 Sharing a Cluster: Rights and Limits

*An example.* Somebody from team A cleans up on a Friday and deletes a Deployment in the wrong window. It belonged to team B. The cluster said yes, because everybody uses the same administrator file. On Monday a training job without limits takes every core that it can get.

The cluster had no borders, so every small mistake reached everybody. In this lesson you build them, and you test each one with something that must fail.

By the end you will be able to:

- give each team the smallest set of rights, and test it
- explain why "may create a pod" is a large right
- divide the room with quotas, and say what the division promises
- stop pods that ask for power over their node
- say when a team needs a cluster of its own

**You need:** policies from [9.10](../beginner/10-identity.md), Kubernetes from [9.19](../intermediate/19-kubernetes-is-a-loop.md) to [9.24](../intermediate/24-storage-in-kubernetes.md), and [9.26](../intermediate/26-find-the-fault.md) for the symptoms. For the lab: Docker, `kubectl` and `kind`. **Time:** about 3 hours. **Cost:** none.

The code is [`code/rbac_lab.py`](../code/rbac_lab.py) and the folder [`code/cluster_rules/`](../code/cluster_rules/). The script was tried on its own toy cluster only. The YAML was parsed, but no part of the lab has been run on a cluster. Sources were read on 24 December 2026.

## 1. Four borders

A namespace sounds like a wall, but it is a folder for names. It is the *place* where you can put borders, and there are four:

1. **Rights:** who may change what?
2. **Room:** how much may a team use?
3. **Pods:** what may a pod do on its node?
4. **Calls:** who may talk to whom?

![Four borders between two namespaces, and a shared base below them](../images/namespace-borders.svg)

A new namespace has none of the four. And some things stay shared, whatever you build. All teams use the same API server. Their containers run on the same nodes, and so on the same Linux kernel. Some objects belong to no namespace: nodes, volumes, and new kinds of objects such as Kueue's `ClusterQueue`.

## 2. Rights: RBAC

**RBAC** (role-based access control) has two halves:

- A **Role** is a list of rights: verbs on resources, in one namespace.
- A **RoleBinding** gives that list to people, groups or service accounts.

**ClusterRole** and **ClusterRoleBinding** do the same for the whole cluster. You may also mix them: a RoleBinding that names a ClusterRole gives those rights *only in its own namespace*. So you write the list once and use it for every team. The core of [`teams.yaml`](../code/cluster_rules/teams.yaml):

```yaml
kind: ClusterRole
metadata: {name: developer}
rules:
  - {apiGroups: [apps], resources: [deployments], verbs: [get, list, watch, create, update, patch, delete]}
  - {apiGroups: [""], resources: [pods], verbs: [get, list, watch]}
  - {apiGroups: [""], resources: [pods/log], verbs: [get]}
---
kind: RoleBinding
metadata: {name: team-a-developers, namespace: team-a}
roleRef: {apiGroup: rbac.authorization.k8s.io, kind: ClusterRole, name: developer}
subjects: [{apiGroup: rbac.authorization.k8s.io, kind: Group, name: team-a}]
```

`patch` is there because `kubectl apply` needs it for an object that exists.

In lesson 9.10, one explicit deny beats every allow. Here you cannot write a deny. The [official page](https://kubernetes.io/docs/reference/access-authn-authz/rbac/) says: "Permissions are purely additive (there are no "deny" rules)". So a narrow binding cannot repair a wide one. You must find the wide one and make it smaller.

### Eight requests by hand

`dev-a` is a person in the groups `team-a` and `staff`. The group `team-a` has the rights above, in the namespace `team-a`. Some time ago, somebody also gave the group `staff` the right to get and list pods in **all** namespaces, "so that people can help each other". Cover the right column.

| `dev-a` wants to | Answer |
|---|---|
| 1. delete a Deployment in `team-a` | yes |
| 2. delete a Deployment in `team-b` | no |
| 3. list the pods in `team-b` | yes, through `staff`. Was that the plan? |
| 4. read a log in `team-a` | yes |
| 5. read a log in `team-b` | no: `pods/log` is a resource of its own |
| 6. open a shell in a pod in `team-a` | no: `pods/exec` is not on the list |
| 7. list the Secrets in `team-a` | no |
| 8. start a Deployment in `team-a` whose pod mounts a Secret of `team-a` and prints it | **yes** |

Whoever looks only at the bindings in `team-b` does not see row 3, because that right hangs on the whole cluster.

### The last row is the lesson

In row 7, `dev-a` asks for the Secret. In row 8, `dev-a` asks for a Deployment, and that is allowed. The *pod* then gets the Secret, because it may mount any Secret of its namespace. RBAC looks at who sends the request, not at what the pod will do.

Lesson 9.24 showed this for Secrets. The [good practices page](https://kubernetes.io/docs/concepts/security/rbac-good-practices/) says that the right to create workloads also gives access to the ConfigMaps and volumes of the namespace, and to the rights of **every service account** in it.

Three rules follow:

- **The namespace is the unit of trust.** The same page calls borders *inside* a namespace weak. Things of different value go into different namespaces: the shop, the payment service and somebody's experiment make three.
- **A right to `update` a Deployment is as large as the right to create one.** The new pod template can mount what it likes.
- **`list` on Secrets shows their contents**, not only their names.

The built-in role `edit` sounds harmless, and it [includes reading Secrets](https://kubernetes.io/docs/reference/access-authn-authz/rbac/). The role `view` does not.

### Can a team manage its own rights?

Yes, within a limit: nobody can write a role, or bind one, with rights that they do not hold themselves. The exceptions are the verbs `escalate` and `bind`. Give those to nobody except the platform team.

### Programs are callers too

A pod that calls the API does so as its **service account**. Give each service its own, because all rights of a shared one add up. Most services never call the API. For them, switch the token off, as `serve.yaml` in Project 4 does:

```yaml
automountServiceAccountToken: false
```

The pipeline is a caller too, and often the strongest one, because it changes every namespace. Put it on the same list as the people.

## 3. The rules as a program

The heart of `rbac_lab.py` is a search for one binding that says yes:

```python
for name, binding in BINDINGS.items():
    if binding["to"] not in me or binding["namespace"] not in (None, namespace):
        continue
    for verbs, resources in ROLES[binding["role"]]:
        if verbs & {verb, ALL} and resources & {resource, ALL}:
            return name
return None
```

The evaluator of lesson 9.10 had to read *all* statements, since a deny could still come. This one may stop at the first yes.

Two more functions ask the questions that matter in a review:

- `who_can("get", "secrets", "team-a")` lists everybody who may *ask* for Secrets.
- `reaches(user, groups, "team-a")` says which Secrets and service accounts a person can use *through a pod*.

> Run it yourself: `python code/rbac_lab.py`

It answers the first seven rows, with the binding behind each yes. Then it shows the two lists for the Secrets of `team-a`. Whoever is only on the second list is row 8 in person. Then add a person of your own to `PEOPLE`, predict their answers, and compare.

## 4. Room: quotas

A **ResourceQuota** limits the sum of what all pods of a namespace ask for. When a new pod would go over it, the API server refuses the pod.

Work out what a division promises. The cluster has 48 cores. Teams A, B and C get quotas of 24, 16 and 24:

$$
\frac{24 + 16 + 24}{48} = \frac{64}{48} = 1.33
$$

You promised 1.33 times what exists. What is still there for a team that comes last, when the other two have filled their quotas?

| Team | Quota | The others use | Left of 48 |
|---|---|---|---|
| A | 24 | $16 + 24 = 40$ | 8 |
| B | 16 | $24 + 24 = 48$ | **0** |
| C | 24 | $24 + 16 = 40$ | 8 |

So B's quota of 16 guarantees nothing. When the quotas add up to more than the cluster has, Kubernetes serves [first come, first served](https://kubernetes.io/docs/concepts/policy/resource-quotas/).

- **A sum of 1 or less** gives each team a guarantee. The price is that cores stand empty when a team is quiet.
- **A sum above 1** uses the machines better. The price is that somebody waits on a busy day.

Services that customers see belong under the first rule, experiments under the second. What is wrong is to choose the second and let the teams believe in the first. Write the number next to the quotas. If a team has waited twice in a month, buy nodes or lower the other quotas. If the cluster is half empty at noon, raise the sum.

For GPUs and training, use Kueue ([9.22](../intermediate/22-batch-and-training.md)): it lends idle quota and takes it back, which a ResourceQuota cannot do.

### Three traps

**A pod that states nothing is refused.** Once a quota for CPU exists, every new pod must say how much CPU it wants. An old Deployment without this number still looks fine: `kubectl apply` succeeds, and no pod appears. The refusal is written in the events of the ReplicaSet (9.26). A **LimitRange** fills the gap with a default for each container that says nothing:

```yaml
kind: LimitRange
spec:
  limits:
    - type: Container
      defaultRequest: {cpu: 100m, memory: 128Mi}
      default: {memory: 512Mi}
```

`defaultRequest` is what the scheduler keeps free. `default` is the hard limit.

**A quota on requests counts promises, not use.** A pod that asks for 0.1 core and has no CPU limit may use every idle core of its node. When cores become scarce, Linux divides them by what the pods asked for, so the small one falls back. Memory that is in use cannot be shared out again, so always limit it.

**A quota does not touch what already runs.** It stops only the next pod.

## 5. What a pod may do

A pod can also reach for its *node*, for example with `privileged: true` or by mounting a folder of the machine. On the node are the pods of all other teams, and then the first two borders are worth nothing.

The [pod security standards](https://kubernetes.io/docs/concepts/security/pod-security-standards/) are three ready levels:

| Level | For |
|---|---|
| `privileged` | no rules. Only for tools that manage the nodes |
| `baseline` | stops the known ways to the node. Made for common images |
| `restricted` | asks also that the pod gives up what it does not need |

You switch a level on with a label on the namespace, in one or more of [three modes](https://kubernetes.io/docs/concepts/security/pod-security-admission/): `warn` shows a message to whoever applies, `audit` writes it into the audit log, and `enforce` refuses the pod.

### Two pods by hand

Compare the `model.yaml` of lesson 9.19 with the `serve.yaml` of Project 4 at the level `restricted`:

| Point | `model.yaml` | `serve.yaml` |
|---|---|---|
| `runAsNonRoot: true` | missing | set |
| a seccomp profile, a list of allowed system calls | missing | `RuntimeDefault` |
| `allowPrivilegeEscalation: false` | missing | set |
| capabilities, the single powers of root, dropped | missing | `drop: [ALL]` |

The first breaks four points. But the image of lesson 9.7 already runs as user 10001. Why does the first point count as broken? Because the *pod* does not demand it. With the next image, built by somebody else, it may be root. The rule reads the promise in the YAML, not the image.

The first two points may stand once, for the whole pod. The last two exist only per container, and **init containers count too**. `violations(pod)` in the script names the containers for each point.

### The order that hurts nobody

`warn` and `audit` look at Deployments. `enforce` looks [only at pods](https://kubernetes.io/docs/concepts/security/pod-security-admission/). So with `enforce`, a bad Deployment is accepted and its pods are refused, as in section 4. Pods that already run stay, until something replaces them. That may be the night when a node dies.

So: first `warn`, then repair every Deployment that causes a message, then restart each one during the day, then `enforce`.

## 6. A rule of your own

No ready level says "every image is named by its digest", the rule of lesson [9.17](../intermediate/17-from-commit-to-production.md). For rules of your own there is the [ValidatingAdmissionPolicy](https://kubernetes.io/docs/reference/access-authn-authz/validating-admission-policy/). The API server evaluates one expression for each object before it stores it. The core of [`digest-rule.yaml`](../code/cluster_rules/digest-rule.yaml):

```yaml
validations:
  - expression: >-
      object.spec.template.spec.containers.all(c, c.image.matches('@sha256:[0-9a-f]{64}$'))
    message: Name every image by its digest, name@sha256:... A tag can move.
```

(The file checks init containers too.) A policy alone does nothing. It needs a **binding**, which says where it holds and what happens: `Warn`, `Audit` or `Deny`. Begin with `Warn`, as before.

Decide where the rule looks. If it looks at pods, it sees everything, but a warning then goes to the ReplicaSet controller, and no person reads it. Ours looks at Deployments, StatefulSets, DaemonSets and Jobs. So the author gets the message, but a CronJob or a bare pod slips through. That is acceptable here, because our developers may create only Deployments. **A rule and a set of rights have to fit together.** If you later allow CronJobs, extend the rule on the same day.

## 7. Calls

By default every pod may call every other one, across all namespaces. Lesson 9.19 protected one service. For a shared cluster, turn it around: close the whole namespace, then list what is open. [`closed.yaml`](../code/cluster_rules/closed.yaml) opens calls inside the namespace, and DNS. A call from `team-b` to the shop is now an agreement between two teams, with a line of YAML in git.

## 8. When a team gets its own cluster

A shared base stays shared. A separate cluster is right when one of these is true:

- **Strangers' code.** You run programs of customers, or of people whom nobody can hold to account. Then one kernel for all is too thin a wall.
- **Another date.** The team cannot be upgraded together with the others ([9.38](38-upgrading-a-cluster.md)).
- **Another version of a cluster-wide object.** Two teams need two versions of the same operator.
- **A rule from outside** that demands separate systems.

The price has two parts. The fee is an example \$0.10 an hour, so $0.10 \times 730 = \$73$ a month ([9.32](32-choosing.md)). The larger part is work: every cluster needs its own upgrades, its own copy of all these rules, its own alarms, and spare room that it cannot lend.

Between the two lies a middle way: own *nodes* for one team in the shared cluster, with the taints of [9.20](../intermediate/20-scheduling-and-gpus.md). The kernel is then no longer shared, but the API server is. Whether a company should build such a platform at all is the question of lesson [11.28](../../11-system-design/advanced/28-platforms.md).

## 9. The lab: every rule must refuse something

Everything runs in Docker on your computer. Without kind, run the script and read the YAML. Save the `model.yaml` of lesson 9.19 in the course folder again.

```bash
docker build -t model-service:v1 code/model_service
kind create cluster --name teams
kind load docker-image model-service:v1 --name teams
kubectl config current-context        # must say kind-teams

kubectl apply -f code/cluster_rules/teams.yaml
kubectl apply -n team-a -f model.yaml
kubectl wait -n team-a --for=condition=available deployment/model --timeout=3m
```

**Before each part, write down what you expect.**

### Part 1: rights

You are the administrator, so you may act as somebody else:

```bash
as_a() { kubectl --as=dev-a --as-group=team-a --as-group=staff "$@"; }

as_a auth can-i delete deployments -n team-a
as_a auth can-i delete deployments -n team-b
as_a auth can-i list pods -n team-b
as_a auth can-i get pods --subresource=log -n team-a
as_a auth can-i get pods --subresource=log -n team-b
as_a auth can-i create pods --subresource=exec -n team-a
as_a auth can-i list secrets -n team-a
```

These are rows 1 to 7. Do not write `pods/log` here: `can-i` reads that as [a pod with the name `log`](https://kubernetes.io/docs/reference/kubectl/generated/kubectl_auth/kubectl_auth_can-i/). If a "no" becomes a "yes", look for a ClusterRoleBinding first.

Now row 8, with a toy value on your own cluster:

```bash
kubectl create secret generic partner -n team-a --from-literal=word=toy-value
cat > reader.yaml <<'EOF'
apiVersion: apps/v1
kind: Deployment
metadata: {name: reader}
spec:
  selector: {matchLabels: {app: reader}}
  template:
    metadata: {labels: {app: reader}}
    spec:
      volumes: [{name: keys, secret: {secretName: partner}}]
      containers:
        - name: reader
          image: model-service:v1
          command: ["python", "-c", "import time; print(open('/keys/word').read()); time.sleep(3600)"]
          volumeMounts: [{name: keys, mountPath: /keys}]
EOF
as_a create -n team-a -f reader.yaml
as_a wait -n team-a --for=condition=available deployment/reader
as_a logs -n team-a deployment/reader
as_a delete deployment reader -n team-a
```

If the log shows the word, `dev-a` has read a Secret without any right to Secrets. Now try the same with `-n team-b`. The first command must be refused.

### Part 2: calls

```bash
ask() { kubectl run ask -n "$1" --rm -i --restart=Never --image=model-service:v1 -- \
  python -c "import urllib.request as u; print(u.urlopen('http://model.team-a/ready', timeout=5).status)"; }
ask team-a; ask team-b
for ns in team-a team-b; do kubectl apply -n $ns -f code/cluster_rules/closed.yaml; done
ask team-a; ask team-b
```

Before the policy, both should get an answer. Afterwards only `team-a` should. If both still do, the policy is not enforced. If neither does, look at the DNS rule.

### Part 3: room

```bash
kubectl apply -f code/cluster_rules/room.yaml
kubectl apply -n team-b -f model.yaml
kubectl get deployment,replicaset,pods -n team-b
kubectl get events -n team-b --field-selector reason=FailedCreate
```

`team-b` has a quota and no defaults. Expect a Deployment, a ReplicaSet and no pod, and an event with the reason. Write a LimitRange for `team-b`, with the one in `room.yaml` as a model. Then `kubectl rollout restart -n team-b deployment/model`, and look again.

### Part 4: pods

```bash
kubectl label namespace team-a pod-security.kubernetes.io/warn=restricted
kubectl rollout restart -n team-a deployment/model      # read the warning
kubectl rollout status -n team-a deployment/model
kubectl label namespace team-a pod-security.kubernetes.io/enforce=restricted
kubectl rollout restart -n team-a deployment/model
kubectl get replicaset,pods -n team-a
```

With `warn`, the message should name four points, and the new pods still start. With `enforce`, the newest ReplicaSet should have no pods, while the old pods go on serving. Now copy `model.yaml` to `model-strict.yaml` and repair it. This goes under the pod's `spec`:

```yaml
securityContext: {runAsNonRoot: true, seccompProfile: {type: RuntimeDefault}}
```

and this into **both** containers:

```yaml
securityContext: {allowPrivilegeEscalation: false, capabilities: {drop: [ALL]}}
```

Apply it to `team-a`. All four pods should be replaced.

### Part 5: a rule of your own

```bash
kubectl apply -f code/cluster_rules/digest-rule.yaml
zeros=$(printf '0%.0s' $(seq 64))
try() { kubectl create deployment try -n team-b --image="$1" --dry-run=server; }
try model-service:v1
try "model-service@sha256:$zeros"

kubectl patch validatingadmissionpolicybinding image-by-digest --type=merge \
  -p '{"spec":{"validationActions":["Deny"]}}'
try model-service:v1
kubectl rollout restart -n team-b deployment/model
```

`--dry-run=server` sends the object through all checks and stores nothing, so the invented digest does no harm. The rule needs some seconds to become active. First the tag should give a warning, and the digest none. After the patch, the tag should be refused.

Think about the last line. That Deployment was accepted earlier, and should now be refused at its next change. New rules hit old things too, only later.

**Delete everything:**

```bash
kind delete cluster --name teams
kind get clusters                     # must not list teams
rm reader.yaml model-strict.yaml
```

## 10. Where it breaks

- **Everybody is `cluster-admin` "for now".** Then no other border holds, because the holder can remove it.
- **A quota without defaults, on a cluster in use.** Every old manifest without numbers fails at its next restart.
- **Whoever may change the namespace may change its labels**, and with them the level of section 5. Developers get no right to `patch` namespaces.
- **`--as` tests the rules, not the login.** Which groups a real person has is decided by the login system. Test once with a real account, with `kubectl auth whoami`.
- **People leave and bindings stay.** Bind groups, not names.

## Exercises

**1. Take away.** Write a role that takes the right to list pods in `team-b` away from `dev-a`.

**2. A small robot.** The service account `ci-a` may get, update and patch Deployments in `team-a`, and nothing else. Can it use the Secrets there?

**3. By hand.** 96 cores, three teams. Each must be able to use 48 when the others are quiet. What are the quotas, and what is their sum? What does a team get when both others are full?

**4. Find the rule.** The Deployment is there, and `kubectl get pods` is empty. Name two rules of this lesson that can do this. Where is the proof?

**5. Harder.** A debugging tool needs a privileged pod on every node. Where do you put it, and who may touch it?

<details>
<summary>Answers</summary>

1. Not possible. Rights only add up, and there is no deny. Remove the binding of `staff`, or replace it with bindings in the namespaces where people really help each other.

2. Yes. It changes the pod template of a Deployment that exists, and the new pod mounts the Secret. It needs no right to read logs for that: its program can already work with the value. So treat the pipeline as somebody who knows all Secrets of the namespace.

3. 48 each. The sum is 144, so $144/96 = 1.5$ times what exists. With both others full, $96 - 96 = 0$ cores are left. Nobody has a guarantee.

4. A quota (the pod states no CPU, or the quota is used up), and the level `restricted` with `enforce`. The proof is in the events of the ReplicaSet.

5. In a namespace of its own with the level `privileged`, with one service account, closed for calls. Very few people may create or change anything in it. Whoever may is an administrator of all nodes, whatever their role is called.
</details>

## Check yourself

<details>
<summary>Your colleague says: "Our developers cannot read Secrets, I checked with <code>can-i</code>." What do you ask?</summary>

Whether they may create or change anything that starts a pod in that namespace. If yes, they reach every Secret there.
</details>

<details>
<summary>Why <code>warn</code> before <code>enforce</code>?</summary>

`enforce` accepts the Deployment and refuses its pods, perhaps only when a node dies at night. `warn` tells the author today, and stops nothing.
</details>

## Summary

- A namespace is the place for borders: rights, room, pods and calls. The API server, cluster-wide objects and the nodes stay shared.
- Rights in Kubernetes only add up. To take one away, find the binding that gives it.
- Whoever may start or change a pod reaches all Secrets and service accounts of that namespace. So the namespace is the unit of trust.
- Add up the quotas and divide by what exists. Above 1, nobody has the guarantee that they may believe in.
- Bring in each rule with a warning first, and test it with something that must fail.

**Next: [9.37 Rules for Many Accounts](37-rules-for-many-accounts.md).** One cluster has rules now. A company has many accounts, and nobody can read them all by hand.

## Further reading

- [RBAC good practices](https://kubernetes.io/docs/concepts/security/rbac-good-practices/). A short list of the rights that are larger than they look.
- [Multi-tenancy](https://kubernetes.io/docs/concepts/security/multi-tenancy/). From shared namespaces to separate clusters, with the trade-offs.
- [Resource quotas](https://kubernetes.io/docs/concepts/policy/resource-quotas/). What can be counted, also the number of objects.
