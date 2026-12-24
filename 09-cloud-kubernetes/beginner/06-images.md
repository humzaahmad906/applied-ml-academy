# 9.6 Images That Build Fast and Stay Small

You fix one typo in a Python file, build the image again, and wait while the same packages are installed for the twentieth time today. The result weighs gigabytes, and every server has to download it. Both problems come from the same place: which step puts which files into which layer.

By the end you will be able to:

- predict, before you press Enter, which steps of a build will run again
- cut a build tool out of the final image with a second stage
- say which part of the GPU software belongs in the image and which part never does (optional)
- name an image so that it cannot change behind your back
- keep passwords out of every layer

**You need:** [lesson 9.5](05-container-from-scratch.md) for layers. Docker on your own computer is enough for the lab, and no GPU is needed. **Time:** about 2 hours with the lab.

## 1. The problem

A **Dockerfile** is a recipe. Each line is one step, and the result is an image. Here is the recipe most people write first:

```dockerfile
FROM python:3.13
WORKDIR /app
COPY . .
RUN apt-get update && apt-get install -y build-essential
RUN pip install -r requirements.txt
CMD ["python", "app.py"]
```

- `FROM` picks the image to start from.
- `WORKDIR` sets the folder for the next steps.
- `COPY` takes files from your project. The first dot is your project, the second is the current folder in the image.
- `RUN` runs a command *while building* and keeps the changed files as a layer.
- `CMD` says what to start *later*, when a container runs. It adds no files.

It works. But change one character in `app.py`, build again, and the system packages and the Python packages are installed from nothing.

## 2. How the cache decides

Docker keeps the result of every step. Before it runs a step, it asks: have I done exactly this before? The [rules](https://docs.docker.com/build/cache/invalidation/) are short (checked 2026-12-23):

1. For `RUN`, only the text of the command is compared.
2. For `COPY`, the copied files are compared too. Their modification time does not count.
3. As soon as one step does not match, **every step after it runs again**.

Rule 3 is the one that hurts, and there is a good reason for it. Each step starts from the files left by the step before. If those are different, the result might be different, and Docker cannot know.

You can write all three rules as one formula. Each step gets a key:

$$
\text{key}_i = \text{hash}(\text{key}_{i-1},\ \text{instruction}_i,\ \text{files}_i)
$$

A **hash** turns any data into a short fingerprint. Because $\text{key}_{i-1}$ is inside $\text{key}_i$, one change travels down the whole chain, and never up. This is the same trick that Git uses for commits in lesson 1.14 (What a commit stores).

![Which steps run again after one line of code changes](../images/cache-chain.svg)

So the repair costs nothing: **put the steps that change rarely at the top, and the ones that change often at the bottom.**

```dockerfile
FROM python:3.13-slim
WORKDIR /app
RUN apt-get update && apt-get install -y build-essential
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
CMD ["python", "app.py"]
```

The list of packages is copied alone, before the code. Now `pip install` depends on `requirements.txt` and on nothing else from your project.

### Work one out by hand: time

These are example values. Installing (system and Python packages together) takes 180 s, and copying the code takes 2 s. You edit the code 20 times in a day.

- Code first: every edit runs everything. $20 \times (180 + 2) = 3{,}640$ s, about one hour.
- Packages first: every edit runs only the last copy. $20 \times 2 = 40$ s.

The first build of the day, on an empty cache, takes 182 s in both. **Order does not make a build faster. It makes a rebuild faster.** On a build server that starts with an empty disk each time, the good order alone gains nothing (section 8 has a repair).

There is a second gain. When you push an image, only layers that the other side does not have are sent. Say the packages are 900 MB and the code is 5 MB, on a line of 100 Mbit/s, which is 12.5 MB per second. With packages first, an edit sends 5 MB, in 0.4 s. With code first, the packages were installed again and form a new layer, so 905 MB travel, in 72.4 s. (We ignore compression here.)

## 3. What the cache does not notice

Two traps follow from rule 1.

**Old results.** `RUN apt-get update` on a line of its own is stored once and then reused for months. A later line installs packages from an old list, which may point to versions that no longer exist. Keep `apt-get update && apt-get install` in one `RUN`.

**Loose versions.** `RUN pip install torch` has the same text today and next year. On your computer the cache gives you the version of the day you first built. On a new server the same line installs the newest one. Same Dockerfile, two different images. Write exact versions in `requirements.txt`, or use a lock file.

One trap comes from rule 2. `COPY . .` looks at *every* file in the folder. A notebook you saved, a log file, the `.git` folder: each one changes the key. A `.dockerignore` file in the same folder keeps them away from the build:

```
.git
.venv
**/__pycache__
**/*.ipynb
**/*.pt
data/
**/.env
```

A pattern without `**/` matches only in the top folder.

The cache breaks less often, large files stay out of the image, and secrets in `.env` never reach it.

## 4. Build the cache yourself (optional)

> Optional, go deeper. You can skip this now and come back in Intermediate.

[`code/build_cache_lab.py`](../code/build_cache_lab.py) needs no Docker. Its core is the formula from section 2:

```python
def step_key(parent, step, context, stage_keys):
    """Same parent, same instruction, same files: same key. Dates do not count."""
    parts = [parent, step.instruction]
    for path in sorted(context):
        if any(fnmatch(path, pattern) for pattern in step.files):
            parts += [path, context[path]]
    if step.copies_from:
        parts.append(stage_keys[step.copies_from])
    return sha(*parts)


def build(steps, context, cache):
    """Returns (instructions that ran, seconds, MB of the final stage)."""
    ran, seconds, stage_keys = [], 0, {}
    for step in steps:
        key = step_key(stage_keys.get(step.stage, ""), step, context, stage_keys)
        stage_keys[step.stage] = key
        if key not in cache:
            cache.add(key)
            ran.append(step.instruction)
            seconds += step.seconds
    return ran, seconds, sum(step.mb for step in steps if step.stage == "final")
```

Two things to see:

- **There is no line that says "run everything after a miss".** It follows from the chain. If one key is new, the next key contains it, so that one is new too.
- **The hash must mark where each part ends.** The function `sha` in the script adds the length before each part. Without it, the parts "ab" and "c" would give the same fingerprint as "a" and "bc".

> Run it yourself: `python3 code/build_cache_lab.py`

It tries three recipes with three edits: the code, the package list, and a file `notes.txt` that nobody needs in the image. Write down your prediction for each before you look. Then look at two lines. For "code first", all three edits should cost the same, which shows how bad that order is. For `notes.txt`, look at what `.dockerignore` changes.

## 5. Smaller: a second stage

Order did nothing for the size. The image still holds the compilers that `build-essential` brought. They were needed once, to build a package from source, and now they travel to every server.

`RUN apt-get remove build-essential` at the end only adds a whiteout (lesson 9.5). The image stays as big as before.

The clean way is a **multi-stage build**. A Dockerfile may have several `FROM` lines. Each one starts a new, empty stage, and only the last stage becomes your image. You copy over the files you want, and everything else stays behind.

```dockerfile
# syntax=docker/dockerfile:1
FROM python:3.13-slim AS build
RUN apt-get update && apt-get install -y --no-install-recommends build-essential
RUN python -m venv /opt/venv
COPY requirements.txt .
RUN /opt/venv/bin/pip install --no-cache-dir -r requirements.txt

FROM python:3.13-slim
RUN useradd --create-home app
COPY --from=build /opt/venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"
WORKDIR /app
COPY . .
USER app
CMD ["python", "app.py"]
```

All packages go into one folder, a virtual environment, so that one `COPY` can take them. `--no-cache-dir` tells pip not to keep the downloaded files. `USER` makes the service run as a normal user (lesson 9.5 says why).

### Work one out by hand: size

Example values again: base 75 MB, compilers 600 MB, packages 900 MB, code 5 MB.

- One stage: $75 + 600 + 900 + 5 = 1{,}580$ MB.
- Two stages: $75 + 900 + 5 = 980$ MB.

The saving is exactly the compilers, 38%. Of the 980 MB left, 900 are the packages, and no second stage makes *them* smaller. If your packages all come as ready-made **wheels** (built files that need no compiler), then you do not need `build-essential` at all. Delete that line, and one stage is as small as two.

### The broken link

A virtual environment does not contain Python. Its `bin/python` is normally a link to the Python that made it. If the final stage has no Python at that exact path, the copied environment is dead, and the container stops with "no such file". It happens when the two stages start from different images, or when a tool such as `uv` downloaded its own Python in the first stage, outside the folder you copy. **Start both stages from the same Python image, and copy the environment to the same path.**

## 6. GPU images (optional)

> Optional, go deeper. You can skip this now and come back in Intermediate.

A GPU program stands on a stack of software. The useful question is which part belongs to the machine and which to the image.

| Part | Where it lives | Why |
|---|---|---|
| Kernel driver | Host | It is part of the kernel, and all containers share the host's kernel |
| Driver libraries, `nvidia-smi` | Host, added to the container at start | They must match the kernel driver exactly |
| CUDA libraries, cuDNN | Image | They must match what PyTorch was built with |
| PyTorch, your code | Image | They are your program |

(**CUDA** is NVIDIA's software for computing on GPUs. **cuDNN** is its library for neural networks.)

The **NVIDIA Container Toolkit**, [installed on the host](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html), does the second row. It is why this works although the `ubuntu` image contains nothing from NVIDIA:

```bash
docker run --rm --gpus all ubuntu nvidia-smi
```

If this fails, the problem is on the host, and no change to your Dockerfile will help. Test it first.

### CUDA once, not twice

Many guides start from a large CUDA image and then run `pip install torch`. On Linux this usually gives you CUDA twice. The normal PyTorch package lists NVIDIA's libraries as its own dependencies: [version 2.16.0 on PyPI](https://pypi.org/project/torch/2.16.0/) asks for the CUDA 13.2 toolkit packages, cuDNN and NCCL (checked 2026-12-23). pip brings them all. The copy in the base image is dead weight.

So a GPU image can start from the plain Python image:

```dockerfile
FROM python:3.13-slim
WORKDIR /app
RUN pip install --no-cache-dir torch==2.16.0
COPY serve.py .
CMD ["python", "serve.py"]
```

If the service runs on a CPU, change one line:

```dockerfile
RUN pip install --no-cache-dir torch==2.16.0 \
    --index-url https://download.pytorch.org/whl/cpu
```

The difference is large. For Python 3.13 on x86 Linux, the CPU file is a download of 223 MB. The normal file is 547 MB, and the NVIDIA packages come on top (both sizes read from the package servers on 2026-12-23).

When *do* you want an NVIDIA base image? When you compile CUDA code yourself. Then a `devel` image, which has the compilers, is your build stage, and a `runtime` image is your final one. The size of that choice can be seen on Docker Hub. For [`pytorch/pytorch`](https://hub.docker.com/r/pytorch/pytorch/tags) 2.16.0 with CUDA 13.2, the `runtime` tag is 3.46 GB compressed and the `devel` tag is 14.74 GB (checked 2026-12-23). On a line of 1 Gbit/s, or 0.125 GB per second, that is $3.46 / 0.125 \approx 28$ s against $14.74 / 0.125 \approx 118$ s for the download alone, each time a new GPU machine starts.

### Which driver do I need?

The rule is one-sided. **The host's driver must be new enough for the CUDA in the image.** A newer driver runs older CUDA versions. NVIDIA's [table](https://docs.nvidia.com/deploy/cuda-compatibility/minor-version-compatibility.html) says that CUDA 12.x needs driver 525 or newer, and CUDA 13.x needs 580 or newer (checked 2026-12-23).

Take a server with driver 550 and the image above. PyTorch 2.16.0 from PyPI brings CUDA 13.2. That needs 580, and 550 is less, so PyTorch will not find a usable GPU. You can update the driver, or install a PyTorch build for CUDA 12.

The line "CUDA Version" in `nvidia-smi` confuses everyone once. It shows the newest version that the *driver* supports. It does not say what is installed, on the host or in the image.

## 7. Names: tags, digests and registries

A **registry** is a server that stores images. Docker Hub is one, and each cloud has its own. A full name has three parts, `registry/repository:tag`, for example `registry.example.com/team/scorer:1.4`.

A **tag** is a label that can be moved. Whoever owns the repository can push another image under the same tag tomorrow. The tag `latest` is not special: it is what you get when you write no tag, and nobody promises that it is the newest.

A **digest** is the hash of the image's description, which in turn lists the hashes of all layers. Change one byte anywhere, and the digest is different. So a digest can never point to something else:

```bash
docker buildx imagetools inspect python:3.13-slim
docker pull registry.example.com/team/scorer@sha256:<digest>
```

The first command shows the digest of a tag. The second pulls by digest.

Say one server starts `scorer:1.4` today, and another starts it after somebody has pushed a "small fix" under the same tag. You now run two versions with one name, and rolling back to `1.4` does not bring back the old one. **Use tags for people and digests for machines.** Deploy by digest, and write the digest in the log next to each result. Some registries can also refuse to overwrite a tag, for example [Amazon ECR](https://docs.aws.amazon.com/AmazonECR/latest/userguide/image-tag-mutability.html).

A digest in your `FROM` line has a price: you no longer get security fixes by building again. Pin it, and let a scheduled job propose the new digest each week.

### Two kinds of processor

A new Mac has an ARM processor. Most cloud servers are x86. An image built on the Mac is an ARM image unless you say otherwise, and on the server it stops at once with "exec format error". Say what you want:

```bash
docker build --platform linux/amd64 -t scorer:1.4 .
```

(`amd64` is another name for x86 with 64 bits.) This works on the Mac by **emulation**: a program pretends to be the other processor. Docker's documentation warns that this can be [much slower](https://docs.docker.com/build/building/multi-platform/), above all for compiling. For a large image, build on an x86 machine, such as your CI server.

## 8. Tools for daily work

Modern Docker builds with **BuildKit**. Four things are worth knowing:

- **Read the build output.** Steps from the cache are marked `CACHED`. The first step without this mark is where your chain broke.
- **`docker history IMAGE`** lists the steps and the size of each layer. Start with the largest.
- **A cache mount** keeps a download folder between builds, outside the image: `RUN --mount=type=cache,target=/root/.cache/pip pip install -r requirements.txt`. When you add one package, the others are not downloaded again. Leave out `--no-cache-dir` here.
- **A cache in the registry** helps build servers that start empty: `docker buildx build --cache-to type=registry,ref=REPO:cache,mode=max --cache-from type=registry,ref=REPO:cache .` Loading it takes time as well, so measure.

## 9. The lab: three Dockerfiles

We compare three recipes for the same small program on three scores: size, cold build (empty cache) and rebuild after a code edit. The baseline is the first recipe. This runs on your computer and costs no money, but the images take a few gigabytes of disk.

```bash
mkdir image-lab && cd image-lab
printf 'numpy==2.5.5\nscikit-learn==1.10.0\n' > requirements.txt
printf 'import sklearn\nprint(sklearn.__version__)\n' > app.py
```

Save the recipe of section 1 as `Dockerfile.a`, the one of section 2 as `Dockerfile.b` and the one of section 5 as `Dockerfile.c`. Then, for each letter:

```bash
docker pull python:3.13 && docker pull python:3.13-slim
time docker build --no-cache -f Dockerfile.a -t lab:a .
docker run --rm lab:a
docker history lab:a
echo "# edit" >> app.py
time docker build -f Dockerfile.a -t lab:a .
```

> Run it yourself: the block above, with `a`, `b` and `c`.

Keep the test honest:

- Pull the base images first, or the first recipe also pays for the download.
- Most of a cold build is network time, and that varies. Do three rounds in the order a, b, c, a, b, c, and compare the middle values. Write down the smallest and the largest too.
- Check that all three images print the same version.
- For the size, add up the layers in `docker history`. The total in `docker image ls` depends on how your Docker stores images: newer versions keep a [compressed copy as well](https://docs.docker.com/engine/storage/containerd/).

How to read the results:

- **Rebuild:** `b` and `c` should run only the last copy. If they are slow, find the first step without `CACHED`.
- **Cold build:** expect no gain from `b` through its order. If `b` wins, it is because the `slim` base needs less work, or because of the network. If two ranges overlap, call it a tie.
- **Size, `a` against `b`:** two things changed at once, the base image and the order. Order does not change size, so the difference is the base image and pip's download cache.
- **Size, `b` against `c`:** this is the compilers. Now delete the `apt-get` line from `b` and build again. These two packages have ready-made wheels, so it should still work, and then `c` has no advantage left. For this program the second stage was not needed.

Clean up:

```bash
docker rmi lab:a lab:b lab:c
docker builder prune
cd .. && rm -r image-lab
```

## 10. Where it breaks

**Secrets in a layer.** A private package server needs a token. These two ways leak it:

```dockerfile
ARG TOKEN
COPY .netrc /root/.netrc
```

An `ARG` that a step uses can be read with `docker history`. The copied file stays in its layer, even if a later line deletes it. Use a **secret mount**. It exists only while that one `RUN` is working:

```dockerfile
RUN --mount=type=secret,id=token,env=TOKEN ./install_private.sh
```

```bash
docker build --secret id=token,env=TOKEN .
```

If a secret was ever in a pushed image, treat it as public: replace it first, clean up second. Lesson 9.15 is about not having the secret at all.

**Weights in the image.** A 10 GB model inside the image travels to each new machine, and each new model needs a new image. Mount large models or load them at start. Lesson 9.8 mounts the model.

**A health check without its tool.** Slim images have no `curl`. A check that calls `curl` always fails, although the service is healthy. Use Python for the check, or let the platform ask over HTTP.

**Too small.** Alpine images are tiny, but they use another C library, and wheels must be built for it. PyTorch 2.16.0 has no such file on PyPI. For ML packages, `slim` is the safer start.

## Exercises

**1. Predict.** The recipe of section 2 is in the cache. Which steps run again if you (a) edit `app.py`, (b) add a package, (c) run `touch app.py`, (d) change the `CMD` line? (Answer: (a) `COPY . .` and what follows. (b) `COPY requirements.txt` and everything after it, but not `apt-get`. (c) Nothing, because the modification time does not count. (d) Only `CMD`, which takes no time.)

**2. By hand.** Installing takes 180 s, of which 60 s are system packages. Copying takes 2 s. In one day you edit the code 20 times and `requirements.txt` 3 times. How long do you wait with "packages first"? (Answer: $20 \times 2 + 3 \times (120 + 2) = 40 + 366 = 406$ s.) The 3 package edits cost 90% of it, so a cache mount is the next thing to try.

**3. Driver (optional, section 6).** A server has driver 535. Can it run an image with CUDA 12.8? With CUDA 13.2? (Answer: yes for 12.8, because 12.x needs 525 or newer, although features that need a newer driver may be missing. No for 13.2, which needs 580.)

**4. Change the code (optional, section 4).** Add a recipe to `build_cache_lab.py` where the code is copied in the *first* stage, before the packages. How long does a code edit take now, and why did two stages not help? (Answer: everything after the copy runs again: copy 2, compilers 60, packages 120, then the copy between stages 10 and the final code copy 2. That is 194 s. Stages repair size. Order repairs time.)

## Check yourself

<details>
<summary>Your build is slow on the CI server, although the order is perfect. Why?</summary>

The server probably starts with an empty cache. Order helps only if there is a cache. Load one from the registry, and measure if that is faster.
</details>

<details>
<summary>(Optional part.) The image has CUDA, and PyTorch still finds no GPU. What do you check first?</summary>

Whether `docker run --rm --gpus all ubuntu nvidia-smi` works on that host. If not, the driver, the toolkit or the `--gpus` flag is missing. If yes, compare the driver version with the CUDA version of your PyTorch.
</details>

<details>
<summary>When does a second stage not help?</summary>

When nothing in the first stage is thrown away. If all packages are ready-made wheels, there are no compilers to leave behind.
</details>

## Summary

- A step is reused if its text, its files and everything before it are the same. So put what changes often at the end.
- Order saves rebuild time, 40 s against 3,640 s in our example. A second stage saves size, 980 MB against 1,580 MB. They solve different problems.
- Pin versions, use `.dockerignore`, and deploy by digest.
- (Optional part.) On a GPU machine the driver is on the host and must be new enough. CUDA comes into the image once, usually with PyTorch.
- What was in a layer stays in the image. Use secret mounts.

**Next: [9.7 Running a Model Service](07-running-a-service.md).** The image is ready. Now it has to answer requests, and to stop without losing any.

## Further reading

All pages opened on 2026-12-23.

- [Build cache invalidation](https://docs.docker.com/build/cache/invalidation/) and [Optimize cache usage](https://docs.docker.com/build/cache/optimize/). The exact rules, and cache mounts.
- [Multi-stage builds](https://docs.docker.com/build/building/multi-stage/) and [Build secrets](https://docs.docker.com/build/building/secrets/).
- [Using uv in Docker](https://docs.astral.sh/uv/guides/integration/docker/), if you do not use pip.
- [CUDA compatibility](https://docs.nvidia.com/deploy/cuda-compatibility/minor-version-compatibility.html), for the driver table and its exceptions.
