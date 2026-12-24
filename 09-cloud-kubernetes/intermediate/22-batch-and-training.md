# 9.22 Batch Jobs and Training on a Cluster

A service should never end. A training run should end, and the sooner the better. That changes how you start it, what a retry means, and above all who goes first when there are more jobs than GPUs.

By the end you will be able to:

- split work over many pods, and decide what happens when one fails
- say who gets the next GPU, from quotas, borrowing and priority
- make a job continue after it was stopped, and say how much work it repeats
- calculate whether a second machine will make training faster or only more expensive

**You need:** lessons [9.19](19-kubernetes-is-a-loop.md) (controllers), [9.20](20-scheduling-and-gpus.md) (requests and gangs) and the service image from [9.7](../beginner/07-running-a-service.md). For the lab: Docker with at least 4 CPUs, `kubectl` and `kind`. **Time:** about 3 hours. **Cost:** none, everything runs on your computer.

The simulation is [`code/kueue_lab.py`](../code/kueue_lab.py). It was run in full on invented jobs. The cluster lab has not been run.

## 1. The problem

Two teams share a cluster with 16 GPUs. On Monday at nine, somebody in team A submits 50 jobs. Each needs 2 GPUs for an hour. A quarter of an hour later, team B submits one job of 4 GPUs for 30 minutes.

The simplest rule is **first come, first served**. Work out what it does to team B:

- 16 GPUs hold $16/2 = 8$ jobs of A at a time.
- 50 jobs need $50/8 = 6.25$, so 7 waves of one hour. The last wave has only 2 jobs, and starts at minute 360.
- Before that wave, B stands behind A's jobs. B starts at minute 360 and has waited $360 - 15 = 345$ minutes, almost six hours, for half an hour of work.

The obvious repair is a fixed border: 8 GPUs for each team. Now B starts at once. But A can run only 4 jobs at a time, so it needs 13 waves, 780 minutes in place of 420. For most of that time, B's 8 GPUs do nothing.

So we want both: a **guarantee** when a team needs its share, and **no idle GPUs** when it does not. First we need to know what a job is.

## 2. A Job is a promise to finish

A Deployment keeps pods running. A **Job** counts pods that *succeeded*, and stops when it has enough. The main fields:

| Field | Question it answers |
|---|---|
| `completions` | how many pods must succeed? |
| `parallelism` | how many may run at the same time? |
| `backoffLimit` | how many failures before we give up? Default: [6](https://kubernetes.io/docs/concepts/workloads/controllers/job/) |
| `ttlSecondsAfterFinished` | when may the finished Job be deleted? |

### Splitting work: the indexed Job

You have 10,000 files to score. With `completionMode: Indexed` and `completions: 100`, every pod gets a number from 0 to 99 in the variable `JOB_COMPLETION_INDEX`. The program works out its own share:

$$
\text{first} = \text{index} \times \frac{10{,}000}{100}, \qquad \text{last} = \text{first} + 99
$$

Pod 37 takes files 3,700 to 3,799. No queue and no coordinator are needed. If pod 37 fails, its replacement gets the number 37 again and does the same files.

The split is fixed. If the files of pod 37 are ten times larger, 99 pods finish and everybody waits for one. When pieces differ a lot, use a queue ([lesson 9.16](16-queues-and-functions.md)).

### What a retry means

A failed pod is replaced after a [growing wait](https://kubernetes.io/docs/concepts/workloads/controllers/job/): 10 seconds, 20, 40, and so on, up to ten minutes. That is right for a machine that died. It is wrong for a typing mistake in your code.

Suppose that loading the data takes 20 minutes and then the program crashes on a wrong column name. With `backoffLimit: 6` it runs 7 times. That is $7 \times 20 = 140$ GPU-minutes, to learn what the first run said.

So separate the two kinds of failure. A `podFailurePolicy` can do that:

```yaml
podFailurePolicy:
  rules:
    - action: FailJob                # our bug: stop at once
      onExitCodes: {operator: In, values: [42]}
    - action: Ignore                 # the machine was taken away: do not count it
      onPodConditions: [{type: DisruptionTarget}]
```

Your program exits with 42 when it knows that trying again cannot help.

The Kubernetes page also warns that even a Job with one pod may [start the same program twice](https://kubernetes.io/docs/concepts/workloads/controllers/job/). So a job must be **safe to repeat**: write to a temporary name, rename at the end, and never add to an existing file. `model.py` and `batch.py` do this already.

## 3. Who gets the next GPU?

### Suspended is not Pending

A Job has a field `suspend`. While it is true, the Job [has no running pods](https://kubernetes.io/docs/concepts/workloads/controllers/job/). It is only a line in the cluster's database. Set it to false, and pods are created. Set it back to true, and the pods get SIGTERM and disappear.

So a queue controller can hold all Jobs suspended and release them one at a time.

A Pending pod is different. It was already allowed to run, and the scheduler searches a place for it. It reserves nothing on any machine.

**Kueue** is the controller that most people use for this. It is not a scheduler. It answers "may this job start?", and the scheduler of lesson 9.20 answers "on which machine?".

### Quota, borrowing, reclaiming

Three objects describe the rules:

- A **ResourceFlavor** is a kind of hardware, for example "H100 machines" or "spot machines".
- A **ClusterQueue** holds the quota of one team, per flavor. Queues that share a **cohort** may lend to each other.
- A **LocalQueue** is the name in a namespace to which people send jobs.

Work an example by hand. Teams A and B own 8 GPUs each and are in one cohort.

1. A sends three jobs of 4 GPUs. The first two use A's own 8. The third needs $12 - 8 = 4$ more. B uses nothing, so A **borrows** 4. Now 4 are free.
2. B sends a job of 6. This is inside B's quota, but only 4 are free.
3. A is above its quota, so B may **reclaim**. Two more GPUs would be enough. But a job cannot give up half of itself, so one whole job of A stops, and 8 are free.
4. B starts with 6, and 2 stay free. A's third job is suspended again and waits.

![Before, A borrows four GPUs. After, the borrowed job has stopped and B runs](../images/borrow-reclaim.svg)

This has two costs. A lost the work of one job since its last checkpoint. And 2 GPUs are idle.

**Which job of A is stopped?** In its classic mode, Kueue [sorts the candidates](https://kueue.sigs.k8s.io/docs/concepts/preemption/): first jobs of queues that borrow, then the lowest priority, then the ones admitted last. The youngest job usually has the least to lose.

**The trap: reclaiming is off by default.** The field `reclaimWithinCohort` is [`Never`](https://kueue.sigs.k8s.io/docs/concepts/cluster_queue/) unless you set it. Then A can borrow, and B must wait until A's jobs end by themselves. If those run for three days, B's "guarantee" is worth little. Either set it to `Any`, or limit the loan with `borrowingLimit`.

### Priority is a different question

A quota decides between teams. **Priority** decides between jobs: "a person waits at the keyboard" goes before "a search over the weekend". Kueue sorts each queue by priority and then by age. With `withinClusterQueue: LowerPriority`, an urgent job may also stop a less urgent one of its own team.

Priorities cannot replace quotas. When every team chooses its own, soon everything is urgent.

## 4. Build it

The heart of the simulation is one question: which job may start now?

```python
def next_admission(waiting, running, quotas, borrow=True, reclaim=True):
    free = sum(quotas.values()) - sum(job.gpus for job in running)

    def borrows(job):
        return used_by(running, job.team) + job.gpus > quotas[job.team]

    # Jobs inside their own quota go before jobs that borrow.
    for job in sorted(waiting, key=lambda j: (borrows(j), -j.priority, j.arrive)):
        if borrows(job) and not borrow:
            continue
        if job.gpus <= free:
            return job, []
        if reclaim and not borrows(job):
            victims = choose_victims(job, running, quotas, free)
            if victims is not None:
                return job, victims
    return None
```

Three details matter:

- **The sort.** A job inside its quota always goes before a job that borrows. Without this, A's 42 waiting jobs would take every GPU that becomes free.
- **Only jobs inside their quota may stop others.** If borrowers could do it too, two teams could throw out each other's jobs in turns.
- **The loop goes on** when a job does not fit. A small job may overtake a big one. This keeps GPUs busy, and is what Kueue calls `BestEffortFIFO`, its default. The price: a job that needs the whole cluster may wait forever, because something small always fits first. `StrictFIFO` blocks the line in its place.

`choose_victims` walks through the running jobs in Kueue's order until the new job fits. Then it gives back victims that were not needed after all.

`simulate` moves the clock from event to event. A stopped job goes back to its last checkpoint.

> Run it yourself: `python code/kueue_lab.py`

The script plays the Monday of section 1 under four rules. The baseline is "one line", which is first come, first served. Predict the table first. For "borrow" without reclaim, B arrives at minute 15 and A's first wave ends at 60, so B waits 45 minutes. With reclaim, B waits 0.

Read three columns together:

- **"B waits"** is what a team feels.
- **"A done"** is the price for the other team.
- **"GPU-min lost"** is work done twice. With a checkpoint every 10 minutes, two jobs of 2 GPUs are stopped at minute 15 and go back to minute 10. That is $2 \times 2 \times 5 = 20$ GPU-minutes. Without checkpoints (`--save-every 0`) it is $2 \times 2 \times 15 = 60$.

**When does reclaiming not help?** Make B's job arrive at minute 59 in `monday()`. Without reclaim it waits one minute. With reclaim and no checkpoints, A loses $2 \times 2 \times 59 = 236$ GPU-minutes to save B that minute. Reclaiming is worth it only when jobs are long and save often. A good house rule: *you may borrow if your job can be stopped*.

One Monday is an example, not a proof. Put in the jobs of your own cluster.

## 5. Making a stop cheap

A stopped pod gets SIGTERM, some seconds of grace, then SIGKILL, as in lesson 9.7. Its files die with it, so a checkpoint needs storage that lives longer.

| Place | Survives the pod? | Watch out |
|---|---|---|
| Container files, `emptyDir` | no | `emptyDir` survives a container crash, but [not the removal of the pod](https://kubernetes.io/docs/reference/storage/volume-types/#emptydir) |
| Volume with `ReadWriteOnce` | yes | [one *node*](https://kubernetes.io/docs/concepts/storage/persistent-volumes/) at a time can write. A new pod on another node must wait until the disk moves |
| Object storage | yes | upload whole files, see [lesson 9.14](14-storage.md) |

**The new pod must find the old checkpoint.** The pod's name changes with each retry, but the Job's name stays. So name the folder after the Job. With the pod's name, every retry silently starts from zero.

**Never two writers.** By default, the Job controller creates the new pod [as soon as the old one starts to end](https://kubernetes.io/docs/concepts/workloads/controllers/job/). For some seconds, both may write. `podReplacementPolicy: Failed` waits until the old one is gone.

What to save (weights, optimiser, random state, position in the data) is in lesson 5.6 (Modules, data and the training loop). How often to save is Young's rule from [lesson 9.9](../beginner/09-renting-machines.md).

## 6. One training run on several machines

How PyTorch splits a model or a batch is in lesson 6.24 (Training on many GPUs in PyTorch). Here is what the *cluster* must provide:

1. **All or nothing.** If three of four workers get a GPU, they wait for the fourth and do nothing. This is the gang from lesson 9.20.
2. **Names.** Each worker must find the first one, so pods need stable names.
3. **Numbers.** Each worker must know its rank and how many there are.
4. **A fast network.**

### Does a second machine pay?

In the usual method, each worker computes gradients on its own part of the batch. Then all workers need the average. The common way is a **ring all-reduce**: the gradients are cut into $n$ pieces and passed around in a circle, once to add up and once to hand out the result. Each round has $n-1$ steps, and each step sends one piece of size $G/n$. So [each worker sends](https://andrew.gibiansky.com/blog/machine-learning/baidu-allreduce/)

$$
\text{sent} = 2\,\frac{n-1}{n}\,G
$$

With 2 workers it is $G$, with very many almost $2G$. It never grows beyond that, and that is why the ring is popular.

**By hand.** $G = 1$ GB of gradients, 4 workers:

$$
\text{sent} = 2 \times \tfrac{3}{4} \times 1 = 1.5 \text{ GB} = 12 \text{ gigabits}
$$

At 10 Gbit/s that takes 1.2 s, at 100 Gbit/s 0.12 s. Say that computing one step takes 0.5 s. **Efficiency** is the share of time spent computing:

| Network | Step | Efficiency | Speed of 4 workers |
|---|---|---|---|
| 10 Gbit/s | $0.5 + 1.2 = 1.7$ s | $0.5/1.7 = 29\%$ | $4 \times 0.29 = 1.2$ |
| 100 Gbit/s | $0.5 + 0.12 = 0.62$ s | $0.5/0.62 = 81\%$ | $4 \times 0.81 = 3.2$ |

On the slow network you pay for four machines and get the work of 1.2.

This is a rough sum, not a forecast. It ignores the delay of each message, which makes it too kind. It also ignores that frameworks can send while they compute, which makes it too strict. Use it to throw out hopeless plans, then measure samples per second with 1, 2 and 4 workers.

The repair: use fewer and larger machines, because GPUs inside one machine have a much faster connection. Or compute more per exchange, with bigger batches.

A fast network card does not help if the pod does not use it. Special cards need a device plugin and a request in the pod, like a GPU. NCCL is NVIDIA's library that does the exchange. Set [`NCCL_DEBUG=INFO`](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/env.html) for one run and read in the log which connection it chose.

### TrainJob or RayJob?

Two projects hand out the names and numbers for you. All or nothing still comes from Kueue or the scheduler.

**Kubeflow Trainer** has the object `TrainJob`. The platform team writes a *runtime* once (image, framework, how workers find each other). A user then writes only the rest:

```yaml
apiVersion: trainer.kubeflow.org/v1alpha1
kind: TrainJob
metadata:
  name: my-run
  labels: {kueue.x-k8s.io/queue-name: team-a}
spec:
  runtimeRef: {name: torch-distributed}
  trainer:
    numNodes: 4
    command: ["torchrun", "train.py"]
    resourcesPerNode:
      requests: {nvidia.com/gpu: 1}
      limits: {nvidia.com/gpu: 1}
```

The label is [all that Kueue needs](https://kueue.sigs.k8s.io/docs/tasks/run/trainjobs/). The API is still `v1alpha1`, so fields can change.

**KubeRay** has the object `RayJob`. It [creates a Ray cluster](https://docs.ray.io/en/latest/cluster/kubernetes/getting-started/rayjob-quick-start.html), runs your program on it, and can delete the cluster at the end. That deletion is *off* by default: without `shutdownAfterJobFinishes: true`, the finished cluster stays and holds its GPUs.

| Your situation | Choose |
|---|---|
| One pod per run | a plain Job |
| `torchrun` on several machines | `TrainJob` |
| Data preparation, training and tuning in one Python program | `RayJob` |

![One training run on four machines: a queue, named workers with ranks, a ring of gradients, and a checkpoint outside the pods](../images/training-on-four-machines.svg)

The four needs from the start of this section are all here: all or nothing, names, numbers and a fast network.

### `/dev/shm`: a crash that looks like bad luck

PyTorch's data loader starts extra processes. They hand over batches through **shared memory**, the folder `/dev/shm`. Docker gives a container [64 MiB](https://github.com/moby/moby/blob/master/daemon/config/config.go) of it, and pods are usually in the same position. PyTorch says that the default [is not enough](https://github.com/pytorch/pytorch#docker-image).

By hand: 256 pictures of $3 \times 224 \times 224$ numbers of 4 bytes are $256 \times 602{,}112 \approx 154$ MB. One batch is too big. With 8 loader processes that each prepare 2 batches, $16 \times 154 \approx 2.5$ GB can be there at once.

Give the pod a bigger one:

```yaml
volumeMounts: [{name: shm, mountPath: /dev/shm}]
# and in the pod:
volumes: [{name: shm, emptyDir: {medium: Memory, sizeLimit: 4Gi}}]
```

It [counts against the container's memory limit](https://kubernetes.io/docs/reference/storage/volume-types/#emptydir), so raise that limit too.

## 7. The lab: borrow, reclaim, resume

You repeat the example of section 3 on a real cluster, without GPUs. Here 100m of CPU (a tenth of a core) stands for one GPU. So each team owns 800m, A's jobs need 400m, and B's job needs 600m.

```bash
kind create cluster --name queue
docker build -t model-service:dev code/model_service
kind load docker-image model-service:dev --name queue
kubectl apply --server-side -f https://github.com/kubernetes-sigs/kueue/releases/download/v0.21.2/manifests.yaml
kubectl wait deploy/kueue-controller-manager -n kueue-system --for=condition=available --timeout=5m
```

Version 0.21.2 was the [current release](https://kueue.sigs.k8s.io/docs/installation/) on 23 December 2026. Kueue recommends Kubernetes 1.35 or newer.

The two files are in [`code/kueue_yaml/`](../code/kueue_yaml/). `queues.yaml` has one ClusterQueue per team. Its core:

```yaml
spec:
  cohortName: everyone
  preemption: {reclaimWithinCohort: Any}
  # ... and a quota of 800m cpu
```

`job.yaml` trains the shared model. Its core is the folder for the checkpoint:

```yaml
env:
  - name: RUN
    valueFrom:
      fieldRef: {fieldPath: "metadata.labels['batch.kubernetes.io/job-name']"}
  - {name: CHECKPOINT_DIR, value: /work/$(RUN)}
```

`RUN` is the Job's name, so each run has its own folder and finds it again. `EPOCH_SECONDS` makes the tiny model slow: 200 epochs take at least 400 seconds. A checkpoint is written every 10 epochs, about every 20 seconds.

**Part one: borrow and reclaim.** Before each step, write down which jobs you expect to run.

```bash
kubectl apply -f code/kueue_yaml/queues.yaml
for i in 1 2 3; do kubectl create -f code/kueue_yaml/job.yaml; done
kubectl get workloads
sed 's/team-a/team-b/; s/400m/600m/' job.yaml | kubectl create -f -
kubectl get workloads --watch
```

> Run it yourself: the commands above. Wait about a minute before the `sed` line, so that every job has a checkpoint.

How to read it:

- **Three admitted jobs of A before B arrives:** A borrowed 400m from B.
- **One of A's jobs loses its admission and B's gets one:** the reclaim worked. `kubectl describe workload NAME` gives the reason.
- **B waits:** check `reclaimWithinCohort` and `cohortName` in both queues.
- **A job is admitted, but its pod is Pending:** the quota is fine, the machine is full. `kubectl describe pod` names what is missing.
- **No job is ever admitted:** Kueue counts only resources that a queue covers. If you added a memory request, the queue needs a memory quota too.

**Part two: kill and resume.** Choose a running job and delete its pod:

```bash
kubectl get pods
kubectl delete pod POD_NAME
kubectl logs -f -l batch.kubernetes.io/job-name=JOB_NAME
```

The log of the new pod should contain "resuming after epoch". Compare that number with the last checkpoint in the old log. At most about 10 epochs are repeated. If it starts at the beginning, check the folder name and the volume.

Then repeat it with `CHECKPOINT_DIR` removed. That is the baseline.

**Delete everything:**

```bash
kind delete cluster --name queue
kind get clusters
```

The second command must not list `queue`.

## 8. Where it breaks

- **A quota is not a machine.** Kueue counts numbers that you typed. If the quota says 16 GPUs and one machine with 8 is broken, jobs are admitted that cannot start. Kueue notices: since version 0.19, a job whose pods are not all ready in time, by default [30 minutes](https://kueue.sigs.k8s.io/docs/tasks/manage/setup_wait_for_pods_ready/), is put back in the queue. Until then it blocks quota for others.
- **Enough GPUs, but in pieces.** 8 free GPUs on 8 machines satisfy the quota, but not one pod that asks for 8.
- **Jobs without the label.** By default, a Job without a queue name goes past Kueue and takes what it finds. One such user breaks the promise for all. The setting `manageJobsWithoutQueueName` closes the gap. Its page warns that it may also stop system jobs.
- **Retries that hide a bug.** Count retries, not only failed jobs. A job that "always works" on the third try is broken.
- **Grace shorter than the save.** If a checkpoint takes 60 seconds to write and the grace is 30, the last one is never finished. A temporary name keeps the one before it safe.

## Exercises

**1. By hand.** Teams A, B and C own 8 GPUs each. A runs five jobs of 4 GPUs. B asks for 8. How many jobs of A stop? How many GPUs are free afterwards?

**2. By hand.** $G = 2$ GB, 8 workers, 25 Gbit/s, and 1 s of compute per step. What is the efficiency, and how much faster than one worker is it?

**3. Build.** Add `borrowing_limit` to `next_admission`. With a limit of 4 GPUs for A, how long does B wait on that Monday, without reclaim?

**4. Think.** Somebody sets `backoffLimit: 100`, "because spot machines disappear all the time". What is better?

<details>
<summary>Answers</summary>

1. A uses 20 of 24, so 4 are free. B needs 4 more, so one job of A stops. Then A uses 16, B 8, and nothing is free. A still borrows 8, from C.
2. Sent: $2 \times 7/8 \times 2 = 3.5$ GB = 28 gigabits, which takes 1.12 s. Efficiency: $1/2.12 = 47\%$. Speed: $8 \times 0.47 = 3.8$ times one worker.
3. A may use at most $8 + 4 = 12$ GPUs, so 4 stay free, and B's job of 4 starts at once: 0 minutes. The price: 4 GPUs stay idle whenever B is quiet.
4. A `podFailurePolicy` that ignores `DisruptionTarget`, with a small `backoffLimit`. Then lost machines do not count, and real bugs still stop the job early.
</details>

## Check yourself

<details>
<summary>B owns 8 GPUs, uses none, and must still wait. Name two causes.</summary>

A has borrowed them and `reclaimWithinCohort` is `Never`. Or the GPUs are counted in the quota but are broken or spread over machines in pieces that are too small.
</details>

<details>
<summary>Efficiency is 29% with 4 workers. Will 8 workers help?</summary>

No. Each worker sends even more (7/4 of G in place of 6/4), so the efficiency drops further. Improve the network, or compute more per exchange.
</details>

## Summary

- A Job ends. Make it safe to repeat, and separate your bugs from lost machines.
- Quota gives a guarantee, borrowing keeps GPUs busy, and reclaiming makes the guarantee true. In Kueue, reclaiming is off until you switch it on.
- A stopped job loses the work since its last checkpoint. Keep that on a volume, under the Job's name.
- A ring all-reduce sends $2(n-1)/n$ times the gradients per worker. Do this sum before you rent a second machine.
- `/dev/shm` is too small by default.

**Next: [9.23 Serving on Kubernetes](23-serving-on-kubernetes.md).** The model is trained. Now it must answer, and Kubernetes must learn that slow loading is not a crash.

## Further reading

All pages opened on 2026-12-23.

- [Kubernetes: Jobs](https://kubernetes.io/docs/concepts/workloads/controllers/job/), above all the parts on failures and suspension.
- [Kueue: ClusterQueue](https://kueue.sigs.k8s.io/docs/concepts/cluster_queue/) and [Preemption](https://kueue.sigs.k8s.io/docs/concepts/preemption/).
- [Bringing HPC techniques to deep learning](https://andrew.gibiansky.com/blog/machine-learning/baidu-allreduce/), the ring explained with pictures.
- [Kubeflow Trainer](https://trainer.kubeflow.org/en/latest/getting-started/).
