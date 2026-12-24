# 9.14 Storage That Feeds a GPU

You train on a million small images. They sit in a bucket, one object per image, in the same region as the GPU. The network is fast, and the road is free (lesson [9.13](13-private-networks.md)). Still, the GPU is idle for part of every minute.

The simple repair is a faster network. It helps little here. Most of the time goes into waiting for the answers to a million requests, not into moving bytes.

By the end you will be able to:

- choose between object, block and file storage
- compute on paper whether requests or bytes hold you back, and say when packing helps
- let two writers share one object without losing work
- find data that you pay for and cannot see
- measure files against shards fairly, with the cache kept apart

**You need:** [9.3](../beginner/03-remote-work.md) for disks, [9.9](../beginner/09-renting-machines.md) and [9.10](../beginner/10-identity.md) for machines and roles, and lesson 5.6 (Modules, data and the training loop) for the data loader. **Time:** about 2.5 hours with the lab.

The code is in [`code/storage_lab.py`](../code/storage_lab.py). Cloud facts and prices were checked on the linked pages on 23 December 2026.

## 1. Three kinds of storage

| Kind | You work with | Who can use it | Good for |
|---|---|---|---|
| **Block** (a cloud disk) | A disk with a file system on it | Usually one machine | The system, scratch space, databases |
| **File** (a shared file system) | Files and folders over the network | Many machines | Code and data that many programs open as normal files |
| **Object** (a bucket) | Whole objects over HTTP | Anyone with permission | Datasets, checkpoints, results |

A fourth place matters for training: the **local disk** inside some machines. AWS keeps its data only until the machine [stops or is terminated](https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/instance-store-lifetime.html). Treat it as a cache.

The usual design is this: the bucket holds the truth, the local disk holds a copy, and the GPU reads the copy.

## 2. A bucket is not a disk

**Keys are flat.** An object has a name, called a **key**, such as `train/cats/001.jpg`. This is one string. The slash [has no special meaning](https://docs.aws.amazon.com/AmazonS3/latest/userguide/optimizing-performance.html). "List the folder `train/`" really means "list the keys that start with `train/`". And "rename the folder" means: copy every object to a new key, then delete the old ones.

**You replace, you do not edit.** To change one byte of a normal object, you upload the whole object again. A reader gets the old one or the new one, [never a mix](https://docs.aws.amazon.com/AmazonS3/latest/userguide/Welcome.html). So nobody can load half a checkpoint. But this holds for one key only. Three files of one model are three separate changes.

**You can read a part.** A request may ask for a range of bytes. Column files (lesson 3.28) depend on this.

**Large objects go up in parts.** This is a **multipart upload**: start it, send the parts in any order, complete it. AWS suggests it [from about 100 MB](https://docs.aws.amazon.com/AmazonS3/latest/userguide/mpuoverview.html). The object appears only when you complete it. Until then, the parts are stored, billed, and missing from a normal listing.

### Two writers, one object

A small file `index.json` lists all your models. Two jobs finish at the same time:

1. Job A reads the list: `[m1]`.
2. Job B reads the list: `[m1]`.
3. A writes `[m1, a]`.
4. B writes `[m1, b]`.

Both got "success", and the entry of A is gone. This is a **lost update**. The store has no lock for you: the last writer wins.

The repair is a **conditional write**. Every object has an **ETag**, a short label for its present content. B says: "write this, but only [if the ETag is still the one I read](https://docs.aws.amazon.com/AmazonS3/latest/userguide/conditional-writes.html)". A has changed it, so the store answers `412 Precondition Failed`. B reads again, adds its entry to the new list, and tries again.

The second form is "write only if there is nothing under this key". Only the first writer succeeds.

## 3. Classes, versions and backup

### Cheaper to keep, dearer to read

Each object has a **storage class**. These are [prices for Virginia](https://aws.amazon.com/s3/pricing/) and [the rules](https://docs.aws.amazon.com/AmazonS3/latest/userguide/storage-class-intro.html):

| Class | Per GB-month | To read 1 GB | Shortest time billed |
|---|---|---|---|
| Standard | \$0.023 | \$0 | none |
| Standard-IA (infrequent access) | \$0.0125 | \$0.01 | 30 days |
| Glacier Instant Retrieval | \$0.004 | \$0.03 | 90 days |

Take 1 TB (1,000 GB) for a month. Standard costs \$23. Standard-IA costs \$12.50, plus \$10 for each full read. With one read a month it is 22.50 against 23, almost the same. With two it is 32.50. A training set that you read every day belongs in Standard.

Small objects have one more trap. Standard-IA bills at least 128 KB for each object. One KB is 1,024 bytes here, so a million files of 100,000 bytes are 100 GB, but you pay for $1{,}000{,}000 \times 131{,}072$ bytes, about 131 GB.

### Old versions

With **versioning** on, an overwrite keeps the old object, and a delete only adds a **delete marker**. That saves you from mistakes. It also hides a bill.

A job overwrites `last.pt`, 2 GB, every 30 minutes for 10 days. That is $48 \times 10 = 480$ versions, or 960 GB. The listing shows one object of 2 GB. The bill shows $960 \times 0.023 = 22.08$ dollars a month.

A **lifecycle rule** cleans up without you: "remove old versions after 7 days", "abort unfinished uploads after 7 days", "move `logs/` to a cheaper class after 60 days".

### Durable is not the same as safe

S3 is [designed for 99.999999999% durability](https://docs.aws.amazon.com/AmazonS3/latest/userguide/DataDurability.html) in a year. This is about broken hardware, not about your own script deleting the wrong prefix. Versions help against a mistake. Against a stolen administrator login you need a copy in another account, with other permissions. That copy is a backup.

### A copy in another region

You want the data near GPUs in a second region, or safe if the first one fails (lesson [9.39](../advanced/39-losing-a-region.md)). There are two ways.

**Copy once.** `aws s3 sync s3://A s3://B` copies what is missing in B or has another size or a newer date. It is a picture of one moment, and your command must run again.

**Replication.** A rule on the bucket copies each new object by itself. [Both buckets need versioning](https://docs.aws.amazon.com/AmazonS3/latest/userguide/replication-requirements.html). Four things surprise people:

- **Old objects are not copied.** The rule starts with the next upload. For the rest you start a [Batch Replication](https://docs.aws.amazon.com/AmazonS3/latest/userguide/replication.html) job, or one `sync`.
- **It is not immediate.** With an extra paid option, AWS [promises 99.9%](https://aws.amazon.com/s3/sla-rtc/) of new objects within 15 minutes.
- **The files of one model arrive one by one.** The pointer object may be there before the weights. So a reader in region B checks that all files are present before it switches.
- **Deletes are treated differently.** A delete marker is [not copied by default](https://docs.aws.amazon.com/AmazonS3/latest/userguide/replication-what-is-isnot-replicated.html), and the deletion of one exact version never is. That is good against mistakes. But if a person asks you to delete their data, delete it in both places.

**What it costs.** AWS gives \$0.02 per GB between [Oregon and Virginia](https://aws.amazon.com/s3/pricing/). For 2 TB, the first copy costs $2{,}000 \times 0.02 = 40$ dollars. If 50 GB are new each day, a month adds $50 \times 30 \times 0.02 = 30$. And you now store everything twice: another $2{,}000 \times 0.023 = 46$ a month. So copy only the prefixes that the second region needs.

## 4. Requests or bytes?

Now the idle GPU. Reading everything once has two costs:

$$
\text{waiting} = \frac{n \cdot L}{P}, \qquad \text{transfer} = \frac{\text{bytes}}{B}
$$

Here $n$ is the number of objects, $L$ the time until an answer begins (the **latency**), $P$ the number of requests at the same time, and $B$ the bandwidth in bytes per second. The number of objects appears only in the first term.

**A million files.** Each has 100 KB, so together 100 GB. We assume 20 ms per request, 64 at a time, and 1 GB per second:

$$
\frac{1{,}000{,}000 \times 0.020}{64} = 312.5 \text{ s}, \qquad \frac{100 \text{ GB}}{1 \text{ GB/s}} = 100 \text{ s}
$$

**The same bytes in 1,000 shards.** A **shard** is one large file with many samples in it. With 1,000 samples each, a shard has 100 MB:

$$
\frac{1{,}000 \times 0.020}{64} = 0.3 \text{ s}, \qquad 100 \text{ s}
$$

![Waiting and transfer for files and shards](../images/waiting.svg)

With files, twice the bandwidth saves 50 of 412.5 seconds. With shards, it halves the time. So the order of repairs is: first the requests, then the network.

**Does the GPU notice?** Say it can train on 3,000 samples per second. A million samples take it 333 seconds. The files need 412.5, so the GPU waits about 79 seconds in each epoch. The shards need about 100, so it does not wait. But if the GPU trains on 1,000 per second, an epoch takes 1,000 seconds, and even the files arrive in time. Packing would then save you nothing on the GPU.

### Where is the border?

Waiting and transfer are equal when one object takes as long to wait for as to move. One worker gets the bandwidth $B/P$, so the size is

$$
s = \frac{L \cdot B}{P} = \frac{0.020 \times 1{,}000{,}000{,}000}{64} = 312{,}500 \text{ bytes}
$$

Pack objects that are much smaller than this. For much larger ones, packing changes little.

More workers also move the border. With 256 requests at a time, the waiting falls to 78 seconds. That costs processor time and open connections.

The model is rough. It adds the two terms, although one worker can wait while another downloads, so the real time can be shorter. It leaves out unpacking and decoding. And 20 ms is an assumption. AWS says that small requests are [often in the tens of milliseconds](https://docs.aws.amazon.com/AmazonS3/latest/userguide/optimizing-performance-design-patterns.html). Measure yours.

### Requests cost money too

Reading costs \$0.004 per 10,000 requests, and writing \$0.005 per 1,000.

| | A million files | 1,000 shards |
|---|---|---|
| Upload once | \$5.00 | \$0.005 |
| 100 epochs | \$40.00 | \$0.04 |

## 5. What packing costs you

A common form is a plain `tar` file. The library [WebDataset](https://github.com/webdataset/webdataset) reads such shards: files with the same name before the dot (`0001.jpg`, `0001.json`) belong to one sample.

You give up three things.

**A perfect shuffle.** You can no longer pick any sample at any time. Instead you shuffle the order of the shards, and keep a buffer of samples from which you draw at random. A buffer of 10,000 with 1,000 samples per shard mixes about 10 shards at a time. If every shard holds one class, a batch sees about ten classes at most. So **shuffle once before you pack**.

**Single samples.** To delete one image, you rewrite its shard. If people may ask you to delete their data, keep an index of which sample is in which shard.

**An even split.** Each GPU and each loader worker takes whole shards. With 10 shards and 8 GPUs, two GPUs get twice as much. Have many more shards than readers, and a multiple of their number if you can.

Around 100 MB per shard is a sensible start. Column files (lesson 3.28) are already packed.

### The cache

If the data fits on the local disk, write each object there when you first read it. The second epoch then sends no request at all. But it makes measurements lie: a test that ran twice may have measured your own disk, or only memory.

### A bucket that looks like a folder

Tools such as [Mountpoint for Amazon S3](https://docs.aws.amazon.com/AmazonS3/latest/userguide/mountpoint.html) show a bucket as a folder, so your code can call `open()`. They use **FUSE**, a way for a normal program to act as a file system. Every small file is still a request with its latency. Mountpoint reads files and creates new ones, but it cannot change existing files, and it has no locks. Use it to read large files in order. Do not put a database, a git folder or a Python environment on it.

### A fast disk for many machines

If many machines need real files at high speed, look at parallel file systems such as [FSx for Lustre](https://docs.aws.amazon.com/fsx/latest/LustreGuide/what-is.html). They bill also when nobody reads.

The simplest shared file system is one server that every byte passes through. **Lustre** spreads the data over many servers, and a separate server knows where each file lies. The clients read from many servers at once. It can be [linked to a bucket](https://docs.aws.amazon.com/fsx/latest/LustreGuide/overview-dra-data-repo.html): you see all names, and the content is copied from the bucket [when a file is first read](https://docs.aws.amazon.com/fsx/latest/LustreGuide/preload-file-contents-hsm-dra.html). So the first epoch is still slow, unless you load the files before.

**You buy speed by buying size.** AWS sells [250, 500 or 1,000 MB/s for each TiB](https://docs.aws.amazon.com/fsx/latest/LustreGuide/using-fsx-lustre.html) in its newest SSD type. Say 16 machines each read 1 GB/s, so 16,000 MB/s together:

$$
\frac{16{,}000}{250} = 64 \text{ TiB}, \qquad \frac{16{,}000}{1{,}000} = 16 \text{ TiB}
$$

Your data may have only 5 TB. You still pay for 64 or 16 TiB, every hour.

**Compare with the local disk.** If each machine copies the 5 TB from the bucket at 1 GB/s, that takes 5,000 seconds, or 83 minutes, once. After that no shared disk is needed. So take Lustre when the data does not fit on the local disk, when machines change often and would copy again and again, or when all of them must write to one place. The cheaper *scratch* type keeps [no second copy](https://docs.aws.amazon.com/fsx/latest/LustreGuide/using-fsx-lustre.html) if a server fails, so the bucket must still hold the truth.

## 6. The code

`ObjectStore` is a small store on your disk. The heart of it is the write:

```python
def put(self, key, data, if_match=None, if_absent=False):
    file = self._write(data)                       # a temporary name, then a rename
    etag = hashlib.sha256(data).hexdigest()[:16]
    with self.lock:
        current = self._current(key)
        if (if_absent and current) or (if_match and (not current or current["etag"] != if_match)):
            (self.root / file).unlink()
            raise PreconditionFailed(key)
        self._add(key, {"file": file, "etag": etag, "size": len(data), "deleted": False})
    return etag
```

Look at two points. The data is written completely *before* the key points to it, so no reader sees half an object. And the check and the change happen under *one* lock. If you call `get`, compare and write later, another writer fits in between. So the store must do the check.

> Run it yourself: `python code/storage_lab.py store`

Twenty writers each add one entry to the same list, first without a condition, then with one. Predict how many entries survive. Without a condition, any number below 20 means lost updates. If you see 20 there, the writers did not meet, so run it again: a race that did not happen proves nothing. With the condition it must be 20. Look at the number of tries too: that is the price.

> Run it yourself: `python code/storage_lab.py model`

It prints waiting and transfer for five object sizes. Find the row where waiting stops mattering. Then try `--workers 256` and `--latency 0.005`. If waiting is already a small share for *your* object size, do not pack.

## 7. Same idea, three names

| Idea | AWS | Azure | Google Cloud |
|---|---|---|---|
| Object store | S3 bucket | Blob Storage container | Cloud Storage bucket |
| Rarely read | Standard-IA | Cool, cold | Nearline, Coldline |
| Archive | Glacier classes | Archive | Archive |
| Write only if unchanged | `If-Match` with ETag | `If-Match` with ETag, or a lease | `ifGenerationMatch` |
| Bucket as a folder | Mountpoint | BlobFuse | Cloud Storage FUSE |
| Copy to another region | Replication rule | [Object replication](https://learn.microsoft.com/en-us/azure/storage/blobs/object-replication-overview) | [Dual-region or multi-region bucket](https://docs.cloud.google.com/storage/docs/availability-durability) |
| Fast shared disk | FSx for Lustre | [Azure Managed Lustre](https://learn.microsoft.com/en-us/azure/azure-managed-lustre/amlfs-overview) | [Managed Lustre](https://docs.cloud.google.com/managed-lustre/docs/overview) |

### Where they truly differ

**Real folders.** On Azure you can create the account with a [hierarchical namespace](https://learn.microsoft.com/en-us/azure/storage/blobs/data-lake-storage-namespace). Then folders really exist, and renaming one is a single step, however many files it has. You cannot turn it off later. Google offers [the same for a bucket](https://docs.cloud.google.com/storage/docs/hns-overview), only when you create it. In a normal S3 bucket, a folder rename is a copy of every object. So "write to `tmp/`, rename at the end" is safe with real folders, and slow and unsafe without them.

**How fast an archive answers.** Google's Archive class [answers in milliseconds](https://docs.cloud.google.com/storage/docs/storage-classes) and bills at least 365 days. On Azure, an archived blob must first be brought back, which can take [up to 15 hours](https://learn.microsoft.com/en-us/azure/storage/blobs/access-tiers-overview). On AWS it depends on the Glacier class: milliseconds, minutes or hours.

**What the condition compares.** Azure also has a lease, which is a real lock with a time limit. Google compares a **generation**, a number that changes with every write. The value 0 means ["only if it does not exist"](https://docs.cloud.google.com/storage/docs/request-preconditions).

## 8. Lab: files against shards (AWS)

> **No cloud account?** Do the prediction on paper. `python code/storage_lab.py model` computes the same effect with assumed delays, and `python code/storage_lab.py store` shows the conditional write of step 4. Nothing later needs this bucket. With an account, do not forget this machine: it costs about \$184 in 30 days.

### What this can cost

We need a machine with a steady network. Prices for Virginia: [machine](https://aws.amazon.com/ec2/pricing/on-demand/), [address](https://aws.amazon.com/vpc/pricing/), [disk](https://aws.amazon.com/ebs/pricing/), [bucket](https://aws.amazon.com/s3/pricing/). If you forget it for 30 days (720 hours):

| Item | Sum | 30 days |
|---|---|---|
| `c7gn.xlarge` | 720 x \$0.2496 | \$179.71 |
| Public IPv4 address | 720 x \$0.005 | \$3.60 |
| Boot disk, 8 GB | 8 x \$0.08 | \$0.64 |
| Bucket, 2 GB | 2 x \$0.023 | \$0.05 |
| **Total** | | **\$184.00** |

The uploads add about 10,010 x \$0.005 / 1,000 = \$0.05. Set the budget alert from [lesson 9.9](../beginner/09-renting-machines.md) first. This is the machine you must not forget.

### Step 1. Bucket, role, machine

```bash
export AWS_REGION=us-east-1
export ACCOUNT=$(aws sts get-caller-identity --query Account --output text)
export BUCKET=ml-storage-lab-${ACCOUNT}
aws s3api create-bucket --bucket "$BUCKET"
aws s3api put-bucket-versioning --bucket "$BUCKET" --versioning-configuration Status=Enabled

aws iam create-role --role-name lab-11 --assume-role-policy-document \
  '{"Version":"2012-10-17","Statement":[{"Effect":"Allow","Principal":{"Service":"ec2.amazonaws.com"},"Action":"sts:AssumeRole"}]}'
aws iam attach-role-policy --role-name lab-11 --policy-arn arn:aws:iam::aws:policy/AmazonSSMManagedInstanceCore
aws iam put-role-policy --role-name lab-11 --policy-name bucket --policy-document \
  "{\"Version\":\"2012-10-17\",\"Statement\":[{\"Effect\":\"Allow\",\"Action\":[\"s3:GetObject\",\"s3:PutObject\",\"s3:ListBucket\"],\"Resource\":[\"arn:aws:s3:::${BUCKET}\",\"arn:aws:s3:::${BUCKET}/*\"]}]}"
aws iam create-instance-profile --instance-profile-name lab-11
aws iam add-role-to-instance-profile --instance-profile-name lab-11 --role-name lab-11
```

AWS advises to [wait 15 minutes](https://docs.aws.amazon.com/AmazonS3/latest/userguide/manage-versioning-examples.html) after turning on versioning for the first time, before you write. Use them for exercises 1 to 3. The machine is not running yet, so waiting is free. Then:

```bash
aws s3 cp code/storage_lab.py "s3://$BUCKET/code/storage_lab.py"
SG=$(aws ec2 create-security-group --group-name lab-11 --description "no inbound" --query GroupId --output text)
ID=$(aws ec2 run-instances --instance-type c7gn.xlarge --security-group-ids "$SG" \
  --image-id resolve:ssm:/aws/service/ami-amazon-linux-latest/al2023-ami-kernel-default-arm64 \
  --iam-instance-profile Name=lab-11 --metadata-options HttpTokens=required \
  --query 'Instances[0].InstanceId' --output text)
aws ec2 wait instance-running --instance-ids "$ID"
aws ssm start-session --target "$ID"
```

### Step 2. The same samples, twice

On the machine (type your real bucket name):

```bash
cd ~
export B=ml-storage-lab-111122223333 AWS_DEFAULT_REGION=us-east-1
sudo dnf install -y python3.12 python3.12-pip
python3.12 -m venv env && env/bin/pip install boto3
aws s3 cp s3://$B/code/storage_lab.py .
env/bin/python storage_lab.py make --bucket $B
```

This uploads 10,000 samples of 100 KB, once as single files and once as 10 shards of about 100 MB.

First measure your own latency. Run this line several times, and look at the typical value and at the worst:

```bash
env/bin/python -c "
import boto3, os, time
s3 = boto3.client('s3')
for n in range(20):
    t = time.perf_counter(); r = s3.get_object(Bucket=os.environ['B'], Key=f'files/{n:06d}.bin')
    print(f'{(time.perf_counter() - t) * 1000:.0f} ms'); r['Body'].read()"
```

The first request also opens the connection, so leave it out. Put your value into the model, with 1 GB of data: `storage_lab.py model --latency ... --total 1e9`. **Write down your prediction for both forms.**

### Step 3. Measure

```bash
env/bin/python storage_lab.py bench --bucket $B --cache ~/cache
```

It reads both forms in four rounds and changes which one goes first. In every pass it checks that both hold the same samples. Then it reads once more while filling a cache, and measures a second epoch from that cache.

How to read it:

- **Shards are faster in every round:** requests were your limit. Compare the factor with your prediction.
- **No clear difference, or the rounds disagree:** requests were not your limit here. Do not pack for speed.
- **Files are much slower than predicted:** run `top` in a second session. If Python uses a full core, you measure Python and not the bucket. 64 threads share one interpreter.
- **Shards are slower than predicted:** there are only 10, so at most 10 downloads run at once. Run `make` again with `--per-shard 100`, which also replaces the old shards.
- **The second epoch:** both forms should come close to each other, because no request leaves the machine. This 1 GB fits into memory, so the number says little about the disk.

### Step 4. The hidden bytes

Type `exit`. On your laptop, write only if nothing is there, twice:

```bash
echo '["m1"]' > index.json
aws s3api put-object --bucket "$BUCKET" --key index.json --body index.json --if-none-match "*"
aws s3api put-object --bucket "$BUCKET" --key index.json --body index.json --if-none-match "*"
```

The second must fail with `PreconditionFailed`. If both succeed, your command line tool may be too old to send the condition. Now overwrite, delete and look:

```bash
aws s3 cp index.json "s3://$BUCKET/index.json"
aws s3 rm "s3://$BUCKET/index.json"
aws s3 ls "s3://$BUCKET/index.json"
aws s3api list-object-versions --bucket "$BUCKET" --prefix index.json
```

The normal listing shows nothing. The last command should show two versions and a delete marker.

### Delete everything

`aws s3 rm --recursive` is not enough here: it would only add delete markers. The script's `empty` command deletes **every version of everything** in the bucket, so check the name. It needs `boto3` on your laptop.

```bash
aws ec2 terminate-instances --instance-ids "$ID"
aws ec2 wait instance-terminated --instance-ids "$ID"
aws ec2 delete-security-group --group-id "$SG"

echo "$BUCKET"
python code/storage_lab.py empty --bucket "$BUCKET"
aws s3api delete-bucket --bucket "$BUCKET"

aws iam remove-role-from-instance-profile --instance-profile-name lab-11 --role-name lab-11
aws iam delete-instance-profile --instance-profile-name lab-11
aws iam delete-role-policy --role-name lab-11 --policy-name bucket
aws iam detach-role-policy --role-name lab-11 --policy-arn arn:aws:iam::aws:policy/AmazonSSMManagedInstanceCore
aws iam delete-role --role-name lab-11
rm -f index.json

# All three must be empty
aws ec2 describe-instances --filters Name=instance-type,Values=c7gn.xlarge Name=instance-state-name,Values=pending,running,stopping,stopped --query 'Reservations[].Instances[].InstanceId'
aws ec2 describe-volumes --filters Name=status,Values=available --query 'Volumes[].VolumeId'
aws s3api list-buckets --query "Buckets[?Name=='$BUCKET'].Name"
```

A bucket can only be deleted when it is empty. If `delete-bucket` refuses, run `empty` again.

### The same in the other two

The timing part of the script speaks only S3.

**Azure.** `az storage account create` makes the account, with `--enable-hierarchical-namespace true` if you want real folders. *The trap:* decide this first, because you cannot turn it off. `az group delete` removes everything.

**Google Cloud.** `gcloud storage buckets create gs://NAME --location=us-central1` makes a bucket in one region. *The trap:* without `--location` you get the multi-region `US`. For the price list, [this is not the same place](https://cloud.google.com/storage/pricing) as your machine's region, so reading may cost money. `gcloud storage rm --recursive gs://NAME` deletes the bucket with all its versions.

## 9. Where it breaks

**The bill grows, the listing does not.** Old versions or unfinished uploads. Look with `list-object-versions` and `list-multipart-uploads`, then add a lifecycle rule for both.

**`503 Slow Down`.** S3 handles at least [3,500 writes or 11,000 reads per second for each prefix](https://docs.aws.amazon.com/AmazonS3/latest/userguide/optimizing-performance.html), and needs time to grow beyond that. A hundred machines that start together on small files can hit this. Retry with growing waits, or pack.

**A model from two trainings.** Weights and config are two keys, and a reader came between the two writes. Write each model under a new prefix, and change one small pointer object last.

**Fast in the test, slow in training.** The test read from the cache, or the time goes into decoding images. Measure the loader alone, without a cache, before you change the storage.

## Exercises

**1. By hand.** 200,000 audio files of 50 KB, 30 ms latency, 32 requests at a time, 500 MB/s. Compute waiting and transfer, first as files, then as shards of 100 MB.

**2. By hand.** 20,000 scans of 50 MB each, with 20 ms, 64 requests and 1 GB/s. Should you pack them?

**3. Decide.** 5 TB of old training data is read completely about once in six months. Compare Standard and Standard-IA for six months.

**4. Code.** With `ObjectStore(folder, versioning=True)`, write 1,000 bytes to one key five times, then delete it. Start an upload, send one part of 500 bytes, and do not complete it. Predict `visible_bytes()` and `billed_bytes()`.

<details>
<summary>Answers</summary>

**1.** The data is 10 GB. Files: $200{,}000 \times 0.030 / 32 = 187.5$ s of waiting, and $10{,}000 / 500 = 20$ s of transfer. In 100 shards: $100 \times 0.030 / 32 = 0.09$ s of waiting, and the same 20 s.

**2.** No. Waiting is $20{,}000 \times 0.020 / 64 = 6.25$ s, and transfer is $1{,}000 \text{ GB} / 1 \text{ GB/s} = 1{,}000$ s. Packing could save less than 1%. More bandwidth or a local cache would help.

**3.** Standard: $5{,}000 \times 0.023 \times 6 = 690$ dollars. Standard-IA: $5{,}000 \times 0.0125 \times 6 = 375$, plus one read for $5{,}000 \times 0.01 = 50$, together 425. Standard-IA is cheaper, if the objects are not tiny.

**4.** Visible: 0. Billed: $5 \times 1{,}000 + 500 = 5{,}500$ bytes. The delete marker adds no data in our store.
</details>

## Check yourself

<details>
<summary>When does packing small files help, and when not?</summary>

It helps when waiting for requests is a large part of the loading time *and* the GPU waits for the loader. It does not help when the objects are already large, when the data comes from a cache, or when the GPU is the slow part.
</details>

<details>
<summary>Why is "read, compare, then write" in your own code not a conditional write?</summary>

Another writer can change the object between your comparison and your write. The store must check and write in one step.
</details>

## Summary

- A bucket holds whole objects under flat keys. You replace, you do not edit.
- Loading time is waiting (requests) plus transfer (bytes). Compute both before you repair one.
- Pack when objects are far below $L \cdot B / P$. Shuffle before you pack.
- Conditional writes stop lost updates, because the store itself checks.
- A replication rule copies new objects only. A fast shared disk sells speed by size.
- Old versions and unfinished uploads bill without being seen. Set a lifecycle rule on the first day.

**Next: [9.15 Secrets and Keys](15-secrets-and-keys.md).** Your job reads the bucket with a role. Some services still want a password, and it must not end up in git.

## Further reading

- [S3 performance patterns](https://docs.aws.amazon.com/AmazonS3/latest/userguide/optimizing-performance-design-patterns.html). Parallel ranges, retries and caching.
- [WebDataset](https://github.com/webdataset/webdataset). Shards for training, with the shuffle explained.
