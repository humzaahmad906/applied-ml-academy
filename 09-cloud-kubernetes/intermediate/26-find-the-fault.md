# 9.26 Find the Fault in a Cluster

An example. It is 03:10, and the alarm says that every call to the shop fails. The person on call restarts all pods, because that helped last time. The shop is still silent. Now the old logs are gone too, and nobody can see what the pods said before.

The pods had been healthy all the time. A release in the evening had changed the label that the Service looks for, and it found nobody.

The table of lesson [9.25](25-logs-metrics-traces.md) tells you which command shows what. This lesson adds an order: which question comes first, what each answer rules out, and what you do for the users while you still search.

By the end you will be able to:

- ask questions in an order that cuts the field
- name nine common faults from what `kubectl` shows, and point at the proof
- stop the damage before you look for the cause
- save the evidence before you change anything
- write a page that the next person can follow

**You need:** Kubernetes from [9.19](19-kubernetes-is-a-loop.md) to [9.24](24-storage-in-kubernetes.md), the signals of [9.25](25-logs-metrics-traces.md), and the path of a request from [9.1](../beginner/01-the-job.md). For the second part of the lab: Docker, `kubectl` and [`kind`](https://kind.sigs.k8s.io/docs/user/quick-start/). **Time:** about 3 hours. **Cost:** none.

The code is [`code/fault_lab.py`](../code/fault_lab.py). Its toy part was checked on ten small made-up cases. **The part for a real cluster has not been run.** The linked pages were read on 24 December 2026.

## 1. Two aims, in this order

You have two aims at 03:10: the users should be served again, and the cause should be found. They are not the same, and the first one wins. Google's book on running services says it for a major outage:

> "Instead, your course of action should be to [make the system work as well as it can under the circumstances](https://sre.google/sre-book/effective-troubleshooting/)."

If the last release broke the shop, go back to the release before it. You do not need to know which line was wrong.

But a repair can destroy what you need tomorrow. A deleted pod takes its logs with it. Events disappear after [one hour](https://kubernetes.io/docs/reference/command-line-tools-reference/kube-apiserver/) by default. So save first. It takes less than a minute:

```bash
mkdir -p evidence
kubectl get pods -o wide > evidence/pods.txt
kubectl get events --sort-by=.lastTimestamp > evidence/events.txt
kubectl describe pods > evidence/describe.txt
kubectl get deployments,replicasets,services,endpointslices,networkpolicies,resourcequotas -o yaml > evidence/objects.yaml
kubectl logs NAME --previous > evidence/previous.txt     # one pod that restarted, if there is one
```

These files can hold addresses, settings and lines from users. Keep them where you keep logs, and not in a public ticket.

## 2. The path inside the cluster

Lesson 9.1 followed a request through eight places. Inside a cluster, the part between "address" and "program" has a finer path. Read it from the user inwards:

1. The **Service** has a name, a selector and a target port.
2. A controller keeps a **list of addresses** for it, the EndpointSlice.
3. The **network** lets the caller reach a pod on this list.
4. The pod is **ready**.
5. The **container** runs.
6. The **image** is on the node.
7. The scheduler found a **node**.
8. The **pod object** exists.

Points 4 to 8 depend on each other from the bottom up. Without a node there is no image, and without an image nothing runs. So one fault at the bottom makes everything above it look broken. "Not ready" is true for a pod without a node, but it does not help you.

## 3. Which question first?

The list of addresses sits between two worlds. In front of it are the Service's port and the network. Behind it are the pods. So start there: **does the Service have ready addresses?**

![Four questions lead to nine faults](../images/fault-tree.svg)

**Yes.** Then the pods are fine. Of our nine faults, only two are left. Call the service from a pod inside the cluster, and look at *how* it fails (lesson [9.4](../beginner/04-networks.md)):

- **Refused, at once:** the packet reached a pod, and nobody listens at that port. The target port is wrong.
- **Silence:** something threw the packet away. A network policy does not know this caller.

One exception: a policy may also name ports, as in lesson 9.19. Then a wrong target port is not on its list, and that gives silence too. So compare the port on the list in both cases.

**No.** Then ask: **are there pods?**

- **None at all.** Somebody refused to create them. Read the events of the ReplicaSet. It was the one that tried.
- **There are some.** Then the state of each pod names the place where it stopped.

One trap: with an empty list, the call is usually refused too, because the node itself answers for a Service without addresses. "Refused" means the port only after you know that the list is full.

### Is that really the shortest way?

Count it. One look is one command. You stop when you have seen the proof, not when you have an idea. Suppose that all nine faults are equally likely.

**The list first.** The two faults in front of the list need two looks: the list, then a call. The other seven need three: the list, the pods, then the proof (an event, an exit code, a selector).

$$
\frac{2 \times 2 + 7 \times 3}{9} = \frac{25}{9} \approx 2.8 \text{ looks}
$$

**The pods first.** For six faults, the pods point straight at the proof: two looks. For the other three, all pods are green, so you still need the list and then the proof: three looks.

$$
\frac{6 \times 2 + 3 \times 3}{9} = \frac{21}{9} \approx 2.3 \text{ looks}
$$

So the pods first is a little shorter here. The question about the list has two answers. The table of pods has six, and a question with more answers cuts more.

Why then does the list matter so much? Because of the three faults where every pod is green. At 03:10 a person sees `Running`, `1/1`, and concludes that the pods must be stuck in some hidden way. That is how healthy pods get restarted. The list tells you that they are innocent.

The way out is to read both with one command:

```bash
kubectl get endpointslices,pods -o wide
```

Then each of the nine faults needs one more look, two in total. Think in the order of the picture, and type one line.

There is another reason to read them together. The short listing of an EndpointSlice shows addresses of pods that are **not ready** as well. The column `READY` of the pods, or `kubectl describe endpointslices`, says which ones count.

## 4. Nine faults

| Fault | `kubectl get pods` | Where the proof is | Usual repair |
|---|---|---|---|
| No node fits | `Pending` | event of the pod: `FailedScheduling`, with a reason for the nodes | smaller request, or another node ([9.20](20-scheduling-and-gpus.md)) |
| Image cannot be pulled | `ErrImagePull`, `ImagePullBackOff` | event of the pod: the full name and the reason | right name, or the right to read the registry |
| Program ends | `CrashLoopBackOff` | `kubectl logs NAME --previous`, exit code | go back a version, or repair the setting |
| Too much memory | restarts, then `CrashLoopBackOff` | last state `OOMKilled`, exit code 137 | higher limit now, then find the use |
| Not ready | `Running`, `0/1` | event `Unhealthy`, and what `/ready` answers | what the program waits for: a model, a mount |
| Service selects nothing | `Running`, `1/1` | empty list. The selector differs from the labels | make the two equal |
| Wrong target port | `Running`, `1/1` | full list with another port than the program's | repair `targetPort` |
| Network policy | `Running`, `1/1` | full list and silence. The same call works from an allowed pod | add the caller to the policy |
| Quota is used up | no pod at all | event of the **ReplicaSet**: `exceeded quota` | free something, or ask for more |

Four remarks.

**137 alone is not proof of too little memory.** It means SIGKILL (128 + 9). A container that did not stop in time gets it too. `OOMKilled` next to it is the proof.

**"Program ends" is where Kubernetes stops helping.** It knows an exit code and nothing more. The reason is in the last lines before the end, and those belong to the *previous* container. Without `--previous` you may read the first lines of the new try.

**`Running 0/1` can be right.** A model that loads for two minutes shows the same (lesson [9.23](23-serving-on-kubernetes.md)). Look at the age before you act.

**The quota hides best.** `kubectl apply` reported success, and `kubectl get pods` shows nothing, not even an error. Events of the ReplicaSet expire. But the Deployment keeps a [condition called `ReplicaFailure`](https://kubernetes.io/docs/concepts/workloads/controllers/deployment/) with the same message, and `kubectl describe deployment` shows it.

## 5. Why the repair seems not to work

You found a wrong password in a Secret and corrected it. A minute later, the pod still says `CrashLoopBackOff`. Was it the wrong cause?

Not necessarily. After a first restart, Kubernetes [waits longer before each new try](https://kubernetes.io/docs/concepts/workloads/pods/pod-lifecycle/): 10 seconds, 20, 40 and so on, at most 300. The first five waits together are

$$
10 + 20 + 40 + 80 + 160 = 310 \text{ s}
$$

The next would be 320, so the limit of 300 applies. A pod that has been failing for a while may sleep for five minutes after your repair. In this time nothing has tested it.

So do not wait. Start new pods, which begin without a delay:

```bash
kubectl rollout restart deployment/model
kubectl rollout status deployment/model --timeout=120s
```

The memory of the waits also goes away by itself, once a container has run for 10 minutes without a problem.

## 6. Let a program read it

`kubectl get -o json` returns the same facts as dictionaries. If the order in section 3 is a method and not a feeling, then we can write it down. The heart of `fault_lab.py`:

```python
if listed and pods:                             # 1. are there ready addresses?
    found = after_the_list(snapshot, pods)
    if found:
        return found
    if len(listed) >= wanted:
        return "healthy", f"{len(listed)} of {wanted} addresses are ready, ...", None
if not pods:                                    # 2. are there pods?
    return no_pods(snapshot)
for pod in pods:                                # 3. what stopped a pod?
    found = inside_the_pod(snapshot, pod)
    if found:
        return found
...                                             # 4. ready, and not on the list
```

(Shortened.) Three decisions are worth a look.

**It returns three things:** the fault, the line that proves it, and the next command. A program that only names a fault is guessing in your place. With the proof, you can disagree.

**How does it find the pods?** Not with the Service's selector, because that may be the broken part. It asks which pods belong to a ReplicaSet. Whenever you test a thing, do not use the thing itself to test it.

**How does it know the right port?** The Service says 8000. Is that wrong? The pod may listen anywhere. But its readiness check asks port 8080, and it passes. So something answers on 8080, and the list sends people to 8000. Two facts that contradict each other are better proof than one that looks strange.

If nothing fits, it says `unknown`. A pod that waits for a missing Secret, for example, is not among the nine. Lessons 9.24 and 9.25 help there.

> Run it yourself: `python code/fault_lab.py`

It builds a healthy service and nine broken ones, and stops with an error if one is read wrongly. For each, cover the first word, read only the proof, and name the fault. Where the proof is not enough for you, say which look you would add.

## 7. The first ten minutes on call

The method finds the cause. Around it, you need a few habits.

1. **Say that you have it.** One line in the team's channel. Otherwise two people undo each other's work.
2. **Who is hurt?** All users or some? Since when? The error rate of lesson 9.25 answers both.
3. **What changed?** Look at the pipeline first (lesson [9.17](17-from-commit-to-production.md)). `kubectl rollout history` helps only partly: it gets a new entry [only when the pod template changes](https://kubernetes.io/docs/concepts/workloads/controllers/deployment/). A changed Service, policy or quota leaves no trace there. In our opening story it shows nothing at all.
4. **Save, then take the smallest step that helps.**

| You know | Smallest step |
|---|---|
| it began with a release | back to the last digest |
| it began with a new policy | remove this policy, and tell its owner |
| all pods are busy | more copies |
| one pod is different | take that one out |
| nothing yet | go on asking, and look at the clock |

5. **Write down the times:** noticed, helped, understood, repaired. Tomorrow nobody remembers them.
6. **Ask for help at an agreed time.** Suppose the team agreed on 20 minutes. Then at 03:30 you call, also if you feel close.

At the end, write four lines for the next person: what happened, what I changed, what is still open, what to watch.

How much of this is too much? Google's book counts about 6 hours for one incident, with the search, the repair and the follow-up. So it sets a limit of [two incidents per shift of 12 hours](https://sre.google/sre-book/being-on-call/).

## 8. From alarm to page

An alarm that wakes somebody should link to a runbook page. The form is that of lesson [9.1](../beginner/01-the-job.md). Here is the page for our story:

> **What you see.** The alarm "shop: calls fail". Pods are `Running`, `1/1`, and restarts do not grow.
>
> **How to check.** `kubectl get endpointslices,pods -n shop`. This page fits if the list has no address while pods are ready. If the list has ready addresses, take the page "refused or silent".
>
> **What to do.**
> 1. Save the evidence (the block of section 1).
> 2. `kubectl get service model -n shop -o jsonpath='{.spec.selector}'`, then `kubectl get pods -n shop --show-labels`. Which side changed last?
> 3. Take the last release back through the pipeline. If the pipeline is down: `kubectl set selector service model app=model -n shop`, and write it down.
>
> Do not restart the pods. They are healthy.
>
> **How you know that it worked.** The list shows as many addresses as there are ready pods. A call from a pod with the label `role: shop` gets an answer.
>
> **Whom to ask.** The owner of the release, after 20 minutes.
>
> **Last tried.** Never. Example page.

Two lines do most of the work. "This page fits if" sends you away when you are in the wrong place. "Do not restart the pods" prevents the mistake that was made last time. Whoever uses the page improves it on the same day, while the gaps are still painful.

How to keep alarms worth waking up for is lesson [10.26](../../10-mlops/intermediate/26-alarms.md).

## 9. The lab: faults that you do not know

### Part 1: without a cluster

The script chooses a fault and shows only the alarm. Each look costs one minute.

```bash
python code/fault_lab.py play --seed 1
python code/fault_lab.py play --seed 1 --show endpoints
python code/fault_lab.py play --seed 1 --answer NAME
```

The looks are `pods`, `describe`, `logs`, `events`, `replicaset`, `service`, `endpoints`, `policy` and `call` (a call from inside the cluster). The names for the answer are `node`, `image`, `program`, `memory`, `ready`, `selector`, `port`, `policy` and `quota`.

Play seed 1 as you like. **Then write down your order of looks**, and what each answer would make you do next. Play seeds 2 and 3 strictly by that order.

- **More than three minutes:** one of your looks did not cut the field. Which one gave you nothing that you did not know?
- **Right after one minute:** ask yourself whether you had the proof, or a good guess.
- **Wrong:** find the first look that you read wrongly, and add a line to your order.

The game keeps its count in `data/fault_game.json`. Seeds 1 to 9 hold all nine faults.

### Part 2: on a real cluster

**What this can cost:** nothing. It runs in Docker on your computer. The script refuses to work if the current context does not begin with `kind-`.

```bash
cat > cluster.yaml <<'YAML'
kind: Cluster
apiVersion: kind.x-k8s.io/v1alpha4
nodes: [{role: control-plane}, {role: worker}, {role: worker}]
YAML
kind create cluster --name faults --config cluster.yaml
docker build -t model-service:v1 code/model_service
kind load docker-image model-service:v1 --name faults

python code/fault_lab.py plant --seed 1
kubectl config set-context --current --namespace=fault
```

`plant` starts the service of lesson 9.19 with two copies and with one thing changed. A pod called `front` plays the shop. It carries the label `role: shop`, and a policy allows it to call the model.

Now find the fault **with `kubectl` only**. This is the call from inside:

```bash
kubectl exec front -- python -c \
  "import urllib.request as u; print(u.urlopen('http://model/ready', timeout=5).status)"
```

Write down the fault and its proof. Repair it with the smallest change, for example with `kubectl edit`. Then:

```bash
python code/fault_lab.py check              # does front get an answer?
python code/fault_lab.py answer --seed 1    # what was planted
```

Do seeds 1 to 4. `plant` removes the old namespace first. Before you repair, you can also let `python code/fault_lab.py read` apply `diagnose` to the real cluster, but only after you have written your own answer.

How to read what you find:

- **`check` says "answers", and `answer` names something else.** You removed a symptom, or your change repaired it by accident. Find out which.
- **`read` says `unknown` or something wrong.** The program knows toy cases. A real cluster has states in between, such as a pod that is just starting. Wait a minute and ask again. If it stays wrong, you have found a gap in the program.
- **You repaired the quota, and no pod appears.** The ReplicaSet tries again after growing waits. `kubectl rollout restart deployment/model` makes a new one, which tries at once.
- **The network policy blocks nobody.** Then this cluster does not enforce policies (lesson 9.19).

Last, write one runbook page for the fault that took you longest. Plant the same seed again a day later, and follow only your page.

If your computer is too small for kind, play all nine seeds of part 1.

**Delete everything:**

```bash
kind delete cluster --name faults
kind get clusters
rm -rf cluster.yaml evidence data/fault_game.json
```

`kind get clusters` must not list `faults` any more.

## 10. Where it breaks

**Two faults at once.** You repair the image, and now the pods run and are not ready. That is not a failed repair. After every repair, start again at the first question.

**Half of the requests fail.** Then the list is not empty, and the first question misleads you. Compare pod by pod: age, node, digest, restarts. A sum over all pods hides the one that is different.

**The fault is outside.** The cluster is healthy, and the name, the certificate or the load balancer in front is not. If a call from inside works, leave the cluster and go back to the eight places of lesson 9.1.

**All green, and wrong.** None of the nine questions looks at a prediction. Lesson [10.28](../../10-mlops/intermediate/28-incidents.md) follows such an incident, up to the review.

**The runbook is older than the cluster.** A page with a wrong command costs more time than no page. That is what the field "last tried" is for.

## Exercises

**1. By hand.** How long are the first six waits after crashes together?

**2.** All pods are `Running`, `0/1`, for 20 minutes. The logs look fine. What do you ask next?

**3.** `kubectl get pods` shows nothing. The Deployment says `0/3`. Where do you look, and what do you expect?

**4.** The Service has three ready addresses. Calls from a new namespace get no answer. What is it probably, and how do you prove it?

**5.** Your colleague wants to restart everything. When is that right?

**6. Harder.** One of four pods gives wrong answers. All four are green. How do you find it, and how do you keep it for study without hurting users?

<details>
<summary>Answers</summary>

1. $310 + 300 = 610$ seconds, a little over ten minutes.
2. What does `/ready` answer, and why? In our service it says "model not loaded" or "draining". Then check the model's path and the mount.
3. At the events of the ReplicaSet, or the condition `ReplicaFailure` of the Deployment. Probably a quota, or another rule that refuses new pods (lesson [9.36](../advanced/36-sharing-a-cluster.md)).
4. A full list and silence point to a network policy. Make the same call from a pod that the policy allows. If that works, the difference between the two callers is the cause. Remember that a `podSelector` alone never matches another namespace.
5. When users are hurt, a restart has helped with this same picture before, and the evidence is saved. Then write down that the cause is still open.
6. Send the same known row to each pod's own address, not to the Service, and compare the answers, the version and the image digest. Then change the pod's label: `kubectl label pod NAME app=study --overwrite`. The Service drops it, and the ReplicaSet [starts a replacement](https://kubernetes.io/docs/concepts/workloads/controllers/replicaset/#isolating-pods-from-a-replicaset). The strange pod keeps running for you. Delete it when you are done, because nobody else will.
</details>

## Check yourself

<details>
<summary>All pods are Running and 1/1, and every call is refused. Is it the port?</summary>

Not yet known. With an empty list the call is usually refused as well. Look at the EndpointSlice. If it is empty, compare selector and labels. If it is full, compare its port with the one that the program uses.
</details>

<details>
<summary>Why does <code>diagnose</code> not use the Service's selector to find the pods?</summary>

The selector may be the fault. Then it would find no pods, and blame the ReplicaSet.
</details>

<details>
<summary>What do you do before the first restart?</summary>

Save pods, events, descriptions and previous logs. A restart may help the users, and it always removes evidence.
</details>

<details>
<summary><code>kubectl rollout history</code> shows no new entry. Did nothing change?</summary>

It only records changes of the pod template. Services, policies, quotas and the contents of a Secret change without an entry.
</details>

## Summary

- Users first, cause second, and the evidence before both.
- The list of ready addresses divides the faults: port and network in front of it, pods behind it. Read it together with the pods.
- No pod at all is a message too. It is written at the ReplicaSet.
- A fault has a name and a proof. Without the proof, it is a guess.
- After a repair, start new pods, and begin again at the first question.
- A good page says when it does not fit, and what not to do.

**Next: [9.27 Project 4: Train and Serve on Kubernetes](27-project-train-and-serve.md).** You put the lessons on Kubernetes together, and use signals and fault finding to compare what you predicted with what happened.

## Further reading

- Kubernetes, [Debug pods](https://kubernetes.io/docs/tasks/debug/debug-application/debug-pods/) and [Debug Services](https://kubernetes.io/docs/tasks/debug/debug-application/debug-service/). The second walks the path of section 2 step by step.
- Google, [Effective troubleshooting](https://sre.google/sre-book/effective-troubleshooting/), the chapter behind section 1.
- Lesson [11.23](../../11-system-design/intermediate/23-reading-failures.md) reads the reports that other companies wrote about their failures.
