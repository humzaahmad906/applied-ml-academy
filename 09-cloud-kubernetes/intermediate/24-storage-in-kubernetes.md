# 9.24 Storage and Secrets in Kubernetes

The model is 40 GB. To avoid a download at every start, you put it on a disk in the cloud and give that disk to your Deployment. With one replica it works. You set `replicas: 3`, and one pod runs. The other two stay in `ContainerCreating`, and their events say [`Multi-Attach error`](https://github.com/kubernetes-sigs/aws-ebs-csi-driver/blob/master/docs/faq.md): the disk belongs to one machine already.

A pod can start on any machine. A disk cannot be everywhere. This lesson is about that conflict, and about the second thing a pod needs from outside: its passwords.

By the end you will be able to:

- follow a claim to a real disk, and name the part that is stuck
- choose an access mode, and say what it does not protect
- decide where model weights should live, with a sum
- mount a bucket into a pod without storing a key
- give a pod a secret, and say who else can read it

**You need:** lessons [9.14](14-storage.md) (block, file and object storage), [9.15](15-secrets-and-keys.md) (secrets) and [9.19](19-kubernetes-is-a-loop.md) (the control loop). For the lab: Docker, `kubectl` and [`kind`](https://kind.sigs.k8s.io/docs/user/quick-start/). **Time:** about 3 hours with the lab.

The code is in [`code/pvc_lab.py`](../code/pvc_lab.py). It was tried on its small built-in cases. The cluster lab has not been run. Sources and prices were read on 23 December 2026.

## 1. From a pod to a disk

Files in a container die with the container. An `emptyDir` dies with the pod. For anything that must live longer, Kubernetes has four objects:

- A **PersistentVolumeClaim** (PVC, here "claim") is your wish: "100 GB, one node writes".
- A **PersistentVolume** (PV, "volume") stands for one real piece of storage.
- A **StorageClass** says how to make a volume that does not exist yet: which driver, which type of disk, which rules.
- A **CSI driver** is the program that does it. CSI, the Container Storage Interface, is a standard set of calls such as "create", "attach" and "mount". So Kubernetes needs no knowledge of any cloud.

![A pod names a claim, the claim names a class, the class names a driver, and the driver makes the disk](../images/claims.svg)

```yaml
apiVersion: v1
kind: PersistentVolumeClaim
metadata: {name: weights}
spec:
  accessModes: [ReadWriteOnce]
  storageClassName: fast          # leave it out to get the cluster's default class
  resources: {requests: {storage: 100Gi}}
```

A pod names only the claim:

```yaml
volumes: [{name: model, persistentVolumeClaim: {claimName: weights}}]
```

So the same pod file works on a laptop and in three clouds. Only the class behind the name differs.

It is the loop from lesson 9.19 again: a claim without a volume is a gap, and a controller closes it. So "stuck" has an address:

| You see | The gap | Look at |
|---|---|---|
| Claim `Pending`, no pod uses it | perhaps none: many classes wait for a pod | the class |
| Claim `Pending`, a pod waits | no volume was made | events of the claim: class name, driver, quota |
| Pod `Pending`, claim `Bound` | no node can reach the volume | events of the pod: zones |
| Pod `ContainerCreating` | the disk cannot be attached or mounted | events of the pod: another node has it |

### When is the disk made?

A cloud disk usually lives in one zone (lesson [9.9](../beginner/09-renting-machines.md)). Suppose the cluster has nodes in three zones, and the only free GPU is in zone c.

With `volumeBindingMode: Immediate`, the disk is made as soon as the claim exists. The driver knows nothing about your pod. If it picks a zone at random, the disk is in zone c with a chance of 1 in 3. In the other two cases the pod can never start there: the GPU is in one zone and the disk in another.

With `WaitForFirstConsumer`, the claim waits. The scheduler first finds a node, and then the disk is made in [that node's zone](https://kubernetes.io/docs/concepts/storage/storage-classes/#volume-binding-mode). Use this for every disk that lives in one zone. `Immediate` is what you get if the class says nothing.

It helps only once. After that the disk stays in zone c, and so does every later pod with this claim.

### When is it deleted?

A volume made from a class has a **reclaim policy**. The default is `Delete`: remove the claim, and the disk is gone too. With `Retain` the disk stays, and it bills until somebody deletes it by hand. Neither one is a backup.

## 2. Access modes: who may use it?

| Mode | Short | Meaning | Typical storage |
|---|---|---|---|
| `ReadWriteOnce` | RWO | one **node** may write | cloud disk |
| `ReadWriteOncePod` | RWOP | one **pod** in the whole cluster | cloud disk |
| `ReadOnlyMany` | ROX | many nodes may read | some disks, file systems, buckets |
| `ReadWriteMany` | RWX | many nodes may write | file system, bucket |

The first line causes two opposite surprises.

**"Once" is about nodes.** Three pods on three nodes: two of them wait. But two pods on the *same* node both get in, and both may write. So RWO does not protect a file from two writers. A test with one node shows no problem at all. If exactly one writer is allowed, ask for RWOP.

**A mode is not a lock on writing.** The documentation says that access modes [do not enforce write protection](https://kubernetes.io/docs/concepts/storage/persistent-volumes/#access-modes) once the storage is mounted. If a pod should only read, say so where you mount it: `readOnly: true`.

Asking for RWX on a cloud disk does not make it shareable. The driver decides what is possible.

**And a rolling update?** With one replica and an RWO disk, a new pod on another node waits for the disk, and the old pod waits until the new one is ready. Nobody moves. Use `strategy: {type: Recreate}`, which stops the old pod first and accepts a gap.

## 3. A disk for each pod: StatefulSet

A database with three copies wants three disks, and copy 2 must find *its* disk again after a restart. A Deployment cannot promise that: its pods are all alike and get new names.

A **StatefulSet** gives each pod a number that stays. The pods are called `store-0`, `store-1`, `store-2`. A template makes one claim for each: `data-store-0` and so on. If `store-1` dies, the new pod is called `store-1` again and gets `data-store-1`. A **headless Service** (`clusterIP: None`) gives each pod its own name in DNS. By default the pods start [one after the other](https://kubernetes.io/docs/concepts/workloads/controllers/statefulset/#deployment-and-scaling-guarantees).

**The bill nobody expects.** Scale from 5 to 2, and three pods go. Their claims stay, because deleting data is worse than paying for it. With 200 GB each, at [\$0.08 per GB-month](https://aws.amazon.com/ebs/pricing/):

$$
3 \times 200 \times 0.08 = 48 \text{ dollars a month}
$$

for disks that no pod uses. This is on purpose: scale up again, and `store-2` finds its old data. If you do not want that, set `persistentVolumeClaimRetentionPolicy` with `whenScaled: Delete`.

**A dead node.** The kubelet on that node cannot confirm that `store-1` has stopped. Perhaps it still writes. So the pod [stays in "Terminating"](https://kubernetes.io/docs/concepts/cluster-administration/node-shutdown/#non-graceful-node-shutdown) until the node returns or a person says that it is off, with the taint `node.kubernetes.io/out-of-service`. Check that it is really off: two writers can destroy a file system.

**Do you need one?** A model server does not: all copies hold the same weights, and none is special. A vector database that you run yourself does.

## 4. A bucket in a pod

Lesson 9.14 introduced tools that show a bucket as a folder. In a cluster, a CSI driver does this for a pod. The driver for Amazon S3 supports [only existing buckets](https://github.com/awslabs/mountpoint-s3-csi-driver/blob/main/docs/CONFIGURATION.md), so you write the volume yourself:

```yaml
apiVersion: v1
kind: PersistentVolume
metadata: {name: models}
spec:
  accessModes: [ReadOnlyMany]
  capacity: {storage: 1Ti}          # required, and ignored
  storageClassName: ""              # "" means: no class, do not make anything
  claimRef: {namespace: shop, name: models}
  mountOptions: [region us-east-1]
  csi:
    driver: s3.csi.aws.com
    volumeHandle: models-bucket     # must be unique in the cluster
    volumeAttributes:
      bucketName: YOUR_BUCKET
      authenticationSource: pod     # use the identity of the pod, not of the driver
      cache: emptyDir
      cacheEmptyDirSizeLimit: 100Gi
---
apiVersion: v1
kind: PersistentVolumeClaim
metadata: {name: models, namespace: shop}
spec:
  accessModes: [ReadOnlyMany]
  storageClassName: ""
  volumeName: models
  resources: {requests: {storage: 1Ti}}
```

`storageClassName: ""` is not the same as leaving the line out. Without the line, the default class steps in and makes you a new, empty disk. Your pod then starts with an empty folder and no error.

`authenticationSource: pod` decides *who* reads the bucket. By default the driver uses one identity for the whole cluster. With `pod`, the rights belong to the pod's **service account**, the name under which a pod acts in the cluster. You connect it to a cloud role ([EKS Pod Identity](https://docs.aws.amazon.com/eks/latest/userguide/pod-identities.html) on AWS). No key is stored anywhere.

`cacheEmptyDirSizeLimit` keeps the cache from filling the node's disk.

A bucket is still not a disk. Reading large files from start to end is fine. But a program that writes `model.tmp` and then renames it fails on a normal S3 bucket, because this driver [does not rename there](https://github.com/awslabs/mountpoint-s3/blob/main/doc/SEMANTICS.md). Write such files to a local folder, then upload.

## 5. Where should the weights live?

Take 40 GB of weights and 10 pods on 10 nodes. All start at once, for example after an update. Every pod needs all 40 GB. How long until all are loaded?

The slowest part of the way decides:

$$
\text{time} = \frac{\text{size}}{\min(\text{node's network},\ \text{source}/\text{nodes},\ \text{disk that is written})}
$$

Use example speeds: each node can receive 1 GB per second.

**From a bucket, straight into memory.** The bucket serves ten nodes as easily as one. The network is the limit: $40 / 1 = 40$ s.

**From a bucket, first onto a cloud disk.** The common gp3 disk writes [125 MiB per second](https://docs.aws.amazon.com/ebs/latest/userguide/general-purpose.html) unless you pay for more. That is 0.131 GB per second, so $40 / 0.131 = 305$ s. The disk is the slowest part. This also hits an init container that downloads into an `emptyDir`, if the node's own disk is such a gp3.

**From a shared file system** that delivers 2 GB per second in total. Ten nodes share it, so each gets 0.2: $40 / 0.2 = 200$ s. With one pod it was 40 s. The test with one pod told you nothing about the update.

Now money, per month, with prices for Virginia: [disk](https://aws.amazon.com/ebs/pricing/) \$0.08 per GB, [file system](https://aws.amazon.com/efs/pricing/) (EFS) \$0.30, [bucket](https://aws.amazon.com/s3/pricing/) \$0.023.

| | Sum | Per month |
|---|---|---|
| One disk per pod | $10 \times 40 \times 0.08$ | \$32.00 |
| One file system | $40 \times 0.30$ | \$12.00 |
| One bucket | $40 \times 0.023$ | \$0.92 |

EFS in elastic mode also charges \$0.03 for each GB read. One update of 10 pods reads 400 GB, another \$12.

| Place for the weights | Take it when |
|---|---|
| Bucket, read into memory or through a mount with a cache | the usual start: cheap, one truth, no limit from sharing |
| Fast local disk of the node, filled from the bucket | pods restart often on the same nodes, or several pods share a node |
| Image or image volume (lesson [9.23](23-serving-on-kubernetes.md)) | small models, or you want version and cache from the registry |
| Shared file system | many programs need normal files *and* write them |

Some servers can read from the bucket into GPU memory in parallel, with no disk in between. vLLM does it with [`--load-format runai_streamer`](https://docs.vllm.ai/en/stable/models/extensions/runai_model_streamer.html).

Put the version into the path, such as `/models/shop/v7`. And set the startup probe of lesson 9.23 from the slowest case here, not from the test with one pod.

## 6. Secrets

A **Secret** is an object much like a ConfigMap, for small values up to 1 MiB. Create it from a file, so that the value does not stay in your shell history:

```bash
kubectl create secret generic partner --from-file=token=./token.txt
```

A pod gets it as a file or as a variable:

```yaml
containers:
  - name: service
    volumeMounts: [{name: partner, mountPath: /secrets, readOnly: true}]
    env:                                       # the other way
      - name: PARTNER_TOKEN
        valueFrom: {secretKeyRef: {name: partner, key: token}}
volumes: [{name: partner, secret: {secretName: partner}}]
```

**Prefer the file.** It is kept in the node's memory and not on its disk. It changes when the Secret changes, after a delay. A variable keeps its first value until the pod restarts and is easily printed in an error report. One trap: a file mounted with `subPath` [is never updated](https://kubernetes.io/docs/concepts/configuration/secret/#using-secrets-as-files-from-a-pod).

### Who can read it?

1. **Whoever has the YAML file.** Base64 is a way of writing, not a lock (lesson 9.15).
2. **Whoever may `get`, `list` or `watch` Secrets** in the namespace. `list` returns the values too.
3. **Whoever may create a pod** there. They mount the Secret and print it. No rule about Secrets stops them.
4. **Whoever is root on a node**, or runs a privileged container there: all Secrets used on that node.
5. **Whoever has the cluster's database or its backup.** By default, Kubernetes stores Secrets [unencrypted](https://kubernetes.io/docs/tasks/administer-cluster/encrypt-data/).

Managed clusters help with number 5. EKS [encrypts with a KMS key by default](https://docs.aws.amazon.com/eks/latest/userguide/envelope-encryption.html) from version 1.28 on. GKE [encrypts its storage](https://docs.cloud.google.com/kubernetes-engine/docs/how-to/encrypting-secrets). On a cluster of your own, you must turn it on, and then write the old Secrets again.

No setting of the Secret helps with number 3. So the namespace is the wall: two teams that must not see each other's keys need two namespaces.

### A store outside the cluster

Secrets typed in with `kubectl` have no history and no second copy. So keep the truth in your cloud's secrets manager, and let the cluster fetch it. There are two designs:

| | External Secrets Operator | Secrets Store CSI driver |
|---|---|---|
| What it does | a controller copies the value into a normal Secret | a driver mounts the value as a file into the pod |
| A copy in the cluster's database | yes | no, unless you ask for it |
| Works with variables and with any chart | yes | only through that copy |
| If the outside store is down | running and new pods use the copy | a new pod may not start |
| New values | on a schedule | rotation is [still marked alpha](https://secrets-store-csi-driver.sigs.k8s.io/topics/secret-auto-rotation) and off by default |

Take the second if the value must not lie in the cluster's database, otherwise the first. The first looks like this ([docs](https://external-secrets.io/latest/api/externalsecret/)):

```yaml
apiVersion: external-secrets.io/v1
kind: ExternalSecret
metadata: {name: partner, namespace: shop}
spec:
  refreshInterval: 1h
  secretStoreRef: {kind: SecretStore, name: aws}
  target: {name: partner}                  # the normal Secret that it writes
  data:
    - secretKey: token
      remoteRef: {key: shop/partner-token}
```

This file holds no value, so it may go into git. The `SecretStore` says which service and which identity.

**How long is the way of a new value?** Say the token is changed at 12:00 in the secrets manager. The operator looks every 60 minutes. The file in the pod follows after 2 minutes (assumed). The program reads the file every 5 minutes, and a connection lives for up to 60:

$$
60 + 2 + 5 + 60 = 127 \text{ minutes}
$$

That is how long both values must work, by the rule of lesson 9.15. If the program reads a variable, the sum has no end: it needs a restart.

And ask first whether the pod needs a secret at all. For buckets, queues and many databases, a service account with a cloud role is enough.

## 7. The code

`pvc_lab.py` is a small cluster with three loops: bind, schedule, attach. The scheduler shows the point of section 1:

```python
fits = [node for node in free if volume is None or volume.zone in (None, node.zone)]
...
if volume is None:
    self.provision(claim, node.zone)            # the volume follows the pod
```

> Run it yourself: `python code/pvc_lab.py`

1. **Three servers, one claim.** Predict for each pod: running, or waiting, and why. In the second case, look at *where* the servers run.
2. **When is the disk made?** For `Immediate`, expect about 1 in 3. Try `--gpu-zones 2`, and work out the new share first. With 3, waiting should bring nothing.
3. **A StatefulSet from 3 to 1 to 3.** Count the volumes in the middle line, and read who used each one.
4. **The sums of section 5** for 1 to 40 nodes. Find the column that grows with the nodes.

## 8. The lab

**What this can cost:** nothing. It runs in Docker. `kubectl config current-context` must say `kind-vol`.

```bash
cat > kind.yaml <<'EOF'
kind: Cluster
apiVersion: kind.x-k8s.io/v1alpha4
nodes: [{role: control-plane}, {role: worker}, {role: worker}]
EOF
kind create cluster --name vol --config kind.yaml
kubectl get storageclass
```

kind has a class called `standard`. Its volumes are folders on one node, so a *node* plays the part of the zone. Read its reclaim policy and binding mode.

Save as `store.yaml`:

```yaml
apiVersion: v1
kind: Service
metadata: {name: store}
spec: {clusterIP: None, selector: {app: store}, ports: [{port: 80}]}
---
apiVersion: apps/v1
kind: StatefulSet
metadata: {name: store}
spec:
  serviceName: store
  replicas: 3
  selector: {matchLabels: {app: store}}
  template:
    metadata: {labels: {app: store}}
    spec:
      terminationGracePeriodSeconds: 1
      containers:
        - name: main
          image: busybox:1.37
          command: [sh, -c, 'echo "$(hostname) $(date +%T)" >> /data/who; sleep 100000']
          volumeMounts: [{name: data, mountPath: /data}]
  volumeClaimTemplates:
    - metadata: {name: data}
      spec:
        accessModes: [ReadWriteOnce]
        resources: {requests: {storage: 10Mi}}
```

**Step 1: a pod comes back to its data.**

```bash
kubectl apply -f store.yaml
kubectl rollout status statefulset/store
kubectl delete pod store-1
kubectl wait --for=condition=Ready pod/store-1 --timeout=60s
kubectl exec store-1 -- cat /data/who
kubectl get pods,pvc -o wide
```

The file should have two lines: one name, two times.

**Step 2: scale down and up.** Run `kubectl scale statefulset/store --replicas=1`, look at `kubectl get pvc`, and scale back to 3. The claims should never go away.

**Step 3: the wrong zone.** Find the node of `store-1`, and forbid it for new pods:

```bash
NODE=$(kubectl get pod store-1 -o jsonpath='{.spec.nodeName}')
kubectl cordon "$NODE"
kubectl delete pod store-1
kubectl describe pod store-1
```

The pod should stay `Pending`, although the other worker is free. The event names the node affinity of the volume. Repair it with `kubectl uncordon "$NODE"`.

**Step 4: file against variable.**

```bash
printf 'old-value' > token.txt
kubectl create secret generic partner --from-file=token=token.txt
kubectl get secret partner -o jsonpath='{.data.token}' | base64 --decode; echo
kubectl apply -f - <<'EOF'
apiVersion: v1
kind: Pod
metadata: {name: reader}
spec:
  terminationGracePeriodSeconds: 1
  volumes: [{name: partner, secret: {secretName: partner}}]
  containers:
    - name: main
      image: busybox:1.37
      command: [sh, -c, 'while true; do echo "$(date +%T) file=$(cat /secrets/token) env=$TOKEN"; sleep 10; done']
      env: [{name: TOKEN, valueFrom: {secretKeyRef: {name: partner, key: token}}}]
      volumeMounts: [{name: partner, mountPath: /secrets, readOnly: true}]
EOF
kubectl wait --for=condition=Ready pod/reader --timeout=60s
kubectl patch secret partner -p '{"stringData":{"token":"new-value"}}'
kubectl logs reader --follow
```

The file should change after some time, and the variable never. The delay is the "2 minutes" of section 6 for this cluster.

**Delete everything:** `kind delete cluster --name vol`, then `rm kind.yaml store.yaml token.txt`. `kind get clusters` must not list `vol`.

## 9. Same idea, three names

| Idea | AWS | Azure | Google Cloud |
|---|---|---|---|
| Disk, RWO | EBS, `ebs.csi.aws.com` | Azure Disk, `disk.csi.azure.com` | Persistent Disk, `pd.csi.storage.gke.io` |
| File system, RWX | EFS, `efs.csi.aws.com` | Azure Files | Filestore, `filestore.csi.storage.gke.io` |
| Bucket as a folder | Mountpoint, `s3.csi.aws.com` | [`blob.csi.azure.com`](https://learn.microsoft.com/en-us/azure/aks/azure-blob-csi) | [Cloud Storage FUSE](https://docs.cloud.google.com/kubernetes-engine/docs/concepts/cloud-storage-fuse-csi-driver) |

## 10. Where it breaks

**The claim is gone and the data too.** Somebody deletes a namespace to clean up. The claims go with it, and with `Delete` also the disks. For data that matters, use `Retain`, and copies outside the cluster (lesson [9.39](../advanced/39-losing-a-region.md)).

**The disk is full.** You can make a claim larger if the class has `allowVolumeExpansion: true`. You can never make it smaller.

## Exercises

**1. By hand.** 4 zones, and free GPUs in 3 of them. The class says `Immediate` and picks a zone at random. How often does the pod start?

**2. By hand.** 60 GB of weights, 20 nodes with 1.25 GB per second each. Compare a bucket with a shared file system of 5 GB per second, both read into memory.

**3. Find the hole.** "Our developers cannot read Secrets: the role has no right to `get secrets`. They can only create Jobs." What do you answer?

**4. Decide.** A vector index of 30 GB is built each night from a bucket, and three pods search it. A colleague wants a StatefulSet with three disks. Do you agree?

<details>
<summary>Answers</summary>

1. 3 in 4, so 75%.

2. Bucket: $60 / 1.25 = 48$ s. File system: each node gets $5 / 20 = 0.25$, so $60 / 0.25 = 240$ s.

3. A Job creates a pod, and the pod can mount any Secret of its namespace and print it. So they can read all of them there. Give the important ones a namespace of their own.

4. Probably not. The index can be made again, and all three copies are the same. Let a job write each night's index to the bucket under a new version, and let a Deployment load it.
</details>

## Check yourself

<details>
<summary>Two pods write to one RWO volume, and nothing stops them. How can that be?</summary>

They run on the same node. RWO counts nodes. RWOP allows one pod.
</details>

<details>
<summary>A claim is Pending, and there is no error. What do you check first?</summary>

Whether a pod uses it. With `WaitForFirstConsumer`, waiting is correct until a pod is scheduled.
</details>

## Summary

- A pod names a claim, a class names a driver, and the driver makes the disk. Each stuck state has its own part to look at.
- A disk lives in one zone. Let it wait for the pod, not the pod for the disk.
- RWO means one node. It does not mean one writer.
- A StatefulSet gives each pod its own disk and keeps it, and its bill, when the pod is gone.
- Weights belong in a bucket first. Compute the load time for all nodes together, not for one.
- Whoever can create a pod can read the namespace's Secrets. Mount them as files, keep the truth outside, and use an identity where you can.

**Next: [9.25 Seeing What Runs](25-logs-metrics-traces.md).** The service has its model, its disk and its keys. Now we find out what it does all day, from signals alone.

## Further reading

- [Persistent volumes](https://kubernetes.io/docs/concepts/storage/persistent-volumes/) in the Kubernetes documentation. The full life of a claim.
- [Good practices for Kubernetes Secrets](https://kubernetes.io/docs/concepts/security/secrets-good-practices/). Short, with one part for operators and one for developers.
