# 9.5 A Container from Linux Parts

"A container is a light virtual machine." The sentence is everywhere, and it misleads you the first time something breaks. In this lesson we take a container apart until only normal Linux features are left. Then we put one together ourselves in Python.

By the end you will be able to:

- say which parts of Linux make a container, and what each one does
- work out by hand how long a job takes under a CPU limit
- explain why deleting a file does not make an image smaller
- say which kernel feature stands behind each common `docker run` flag
- say what a container does not protect you from

**You need:** lesson 9.2 for processes, signals and permissions, and a little of 9.4 for ports. For the lab you need a Linux virtual machine that you can throw away. One of the two scripts runs on any computer. **Time:** about 3 hours with the lab.

## 1. The problem

Start a container on a Linux server, then look at the server's own process list:

```bash
docker run -d --name demo python:3.13-slim sleep 600
ps -ef | grep "sleep 600"
```

The `sleep` is in the list, next to the server's own programs. (`docker rm -f demo` removes it later.)

A virtual machine (VM) does not behave like this. A VM runs its own kernel on virtual hardware. (The **kernel** is the core of the operating system: it starts processes, shares out memory and talks to the hardware.) From the server you see one process, the VM.

So the "light VM" idea predicts the wrong thing. It also cannot explain why `uname -r`, which prints the kernel version, says the same inside and outside, or why the `sleep` is process number 1 inside and has some large number outside.

Here is a better sentence: **a container is a normal process that has been given a limited view and a limited budget.**

![One process, seen from the host and from inside the container](../images/container-two-views.svg)

Four Linux features do the work:

| Feature | Question it answers |
|---|---|
| Namespaces | What can this process see? |
| Control groups (cgroups) | How much can it use? |
| A changed root directory | Which files are "all the files"? |
| Layers | How can a hundred containers share one set of files? |

On a Mac or on Windows there *is* a VM: Docker Desktop runs all your containers in one Linux VM, so `ps` on a Mac does not show the `sleep`. The "host" in this lesson is always the Linux machine.

## 2. Namespaces: a limited view

Every process belongs to a set of **namespaces**. A namespace is one separate copy of something that is normally shared by the whole machine. The [manual page](https://man7.org/linux/man-pages/man7/namespaces.7.html) lists eight types. These five matter most:

| Namespace | What gets a separate copy |
|---|---|
| PID | The process numbers |
| Mount | The list of mounted file systems |
| Network | Network cards, addresses, routes, ports |
| UTS | The host name |
| User | User and group numbers |

Your login shell is in namespaces too. `ls -l /proc/self/ns` lists them.

**The PID namespace.** The first process in a new PID namespace gets number 1. It sees only the processes in its own namespace and in the ones below it. The parent namespace still sees everything, under other numbers. That solves the puzzle.

**The network namespace.** A new one contains only a loopback card, and even that is switched off. No route leads out. Docker then makes a virtual cable: one end inside the container, the other end on a bridge on the host. So two containers can both listen on port 8080, and `localhost` inside a container is the container itself.

**The user namespace.** It translates user numbers. The translation is a short table, and each line has three numbers: first number inside, first number outside, how many. For example:

```
0 100000 65536
```

- User 0 (root) inside is user $100000 + 0 = 100000$ outside, a user with no rights.
- User 1000 inside is user 101000 outside.
- User 70000 inside does not exist, because only 0 to 65535 are mapped.

So a process can be root inside and nobody outside. This is a strong protection, but Docker's documentation says it is [available and not enabled by default](https://docs.docker.com/engine/security/) (checked 2026-12-23). In a default Docker container, **root inside is the same user 0 as root outside**. If a folder of the host is mounted into it, the container writes there as root. So run your service as a normal user, as lesson 9.7 does.

### Making one (optional)

> Optional, go deeper. You can skip this now and come back in Intermediate.

The system call is `unshare`: "from now on, do not share this with the others". Python has it since 3.12, as [`os.unshare`](https://docs.python.org/3/library/os.html#os.unshare):

```python
os.unshare(os.CLONE_NEWPID | os.CLONE_NEWNS | os.CLONE_NEWUTS
           | os.CLONE_NEWNET | os.CLONE_NEWIPC)
child = os.fork()
```

(`NEWNS` is the mount namespace. IPC is one more type, for shared memory between processes.)

Why the `fork`? A process never changes its own number, because programs would break if it did. So `unshare` with `CLONE_NEWPID` does not move the caller. It puts the *next child* in the new namespace, as number 1.

## 3. Cgroups: a limited budget

Namespaces hide things, but a process that sees only itself can still use all the memory of the server.

Limits come from **control groups**, or cgroups. A cgroup is a folder under `/sys/fs/cgroup`. As root, you write the limit into one file and the process number into another:

```bash
mkdir /sys/fs/cgroup/demo
echo "50000 100000" > /sys/fs/cgroup/demo/cpu.max
echo 67108864 > /sys/fs/cgroup/demo/memory.max
echo $$ > /sys/fs/cgroup/demo/cgroup.procs
```

Children of the process land in the same group. This is version 2 of cgroups, and the [kernel documentation](https://docs.kernel.org/admin-guide/cgroup-v2.html) describes every file.

The three limits you will use fail in three different ways:

| File | At the limit |
|---|---|
| `cpu.max` | The process is paused until the next period. It gets slow |
| `memory.max` | The kernel frees what it can, then kills a process in the group |
| `pids.max` | Starting a new process fails with an error |

### Work one out by hand: the CPU limit

`cpu.max` holds two numbers in microseconds: a **quota** and a **period**. "50000 100000" means 50 ms of CPU time in every 100 ms. This is exactly what `docker run --cpus=0.5` sets.

A request needs 200 ms of CPU time, on one thread. How long does the user wait? Follow the clock:

| Period | Runs | Work done so far |
|---|---|---|
| 0 to 100 ms | 0 to 50 | 50 ms |
| 100 to 200 ms | 100 to 150 | 100 ms |
| 200 to 300 ms | 200 to 250 | 150 ms |
| 300 to 400 ms | 300 to 350 | 200 ms, finished |

The answer is **350 ms**. For 150 of them the process stood still, although the CPU may have been idle. This is called **throttling**.

Do more threads help? Let four threads share the work perfectly, on a machine with at least four cores. All of them spend from the same quota, so 50 ms is gone after $50 / 4 = 12.5$ ms. Then all four wait 87.5 ms. The work needs four periods again and ends at $300 + 12.5 = 312.5$ ms.

So four threads gain only 37.5 ms. This matters for ML code, because libraries often start one thread for each core they see, and they see the cores of the whole server. Python's `os.cpu_count()` returns the CPUs of the system, not your quota. On a 64-core server with `--cpus=2`, a library may start 64 threads that burn 200 ms of quota in about 3 ms and then sleep for the other 97. **Set the thread count yourself** when you set a CPU limit, for example with `OMP_NUM_THREADS`.

The file `cpu.stat` in the same folder has a counter, `nr_throttled`, that goes up when the group is paused. If a service is slow and its average CPU use looks fine, read this counter first.

### The memory limit

When the group reaches `memory.max`, the kernel first takes back memory that can be read again, such as cached files. If that is not enough, the **OOM killer** (out of memory) ends a process of the group with SIGKILL.

SIGKILL cannot be caught, so your program prints no error and saves nothing. You see only the exit code: $128 + 9 = 137$, the rule for signals from lesson 9.2. Note that 137 says "killed by signal 9", not "out of memory". To be sure, read `oom_kill` in the file `memory.events`, or ask Docker with `docker inspect --format '{{.State.OOMKilled}}' NAME`.

## 4. A new root directory (optional)

> Optional, go deeper. You can skip this now and come back in Intermediate.

The process now has a private list of mounts, but it started as a copy of the host's. We want `/` to mean our own folder.

The old call `chroot` changes where `/` points, but the old files are still mounted, and root has known ways to reach them again. Container programs use `pivot_root` instead, in two steps:

1. Make our folder the new root mount, and move the old root to a folder inside it.
2. Unmount the old root.

After step 2 no path leads to the host's files. In our script:

```python
subprocess.run(["pivot_root", str(merged), str(old)], check=True)
os.chdir("/")
unmount("/.old_root")
os.rmdir("/.old_root")
```

One line must come before all this:

```python
mount(None, "/", None, MS_REC | MS_PRIVATE)
```

On many systems, mounts spread from one mount namespace to another. Without this line, our mounts would appear on the host too.

We also need a fresh `/proc`, because `ps` simply reads that folder. With the old one, `ps` shows the host's processes, although the PID namespace works.

## 5. Layers: many containers, one set of files

Copying a full root folder for each container would be slow and wasteful. So container files are stacked in **layers**:

- The **image** is a list of layers. They are read-only and shared.
- Each **container** adds one thin layer on top that it can write to.

A file system called [**overlayfs**](https://docs.kernel.org/filesystems/overlayfs.html) shows the stack as one folder. When you read a file, the topmost copy wins. What about changes?

- **Change a file from the image.** The whole file is copied up to the writable layer first, and the copy is changed. This is **copy on write**. Changing one byte of a 2 GB file copies 2 GB.
- **Delete a file from the image.** The lower layer is read-only, so nothing can be erased. The top layer gets a marker instead, called a **whiteout**, that says "pretend this is not here".

When you remove the container, its top layer is deleted, with everything the program wrote.

### Work one out by hand: the file that stays

An image is built step by step, and each step becomes a layer. The base has 75 MB. The first step downloads a 300 MB file. The second step deletes it.

| Layer | Contains | Size |
|---|---|---|
| Base | the system | 75 MB |
| Step 1 | `data.tar` | 300 MB |
| Step 2 | a whiteout for `data.tar` | about 0 |

A container sees 75 MB of files. The image weighs **375 MB**. Every machine that pulls it downloads the hidden 300 MB, and anyone can unpack layer 1 and read the file.

If one step downloads the file, uses it and deletes it, the layer is recorded only at the end of the step. The file was never in it, and the image is 75 MB. That is why Dockerfiles have long lines joined with `&&`. It is also why a password in a layer is a leak even if the next line removes it.

### Build it (optional)

> Optional, go deeper. You can skip this now and come back in Intermediate.

[`code/layers_lab.py`](../code/layers_lab.py) does all of this with dictionaries. A layer maps a path to its content. A deleted file is stored as the [image standard](https://github.com/opencontainers/image-spec/blob/main/layer.md) stores it: an empty file with the prefix `.wh.` in the same folder.

```python
def merge(layers):
    """The files a container sees. Layers are given from bottom to top."""
    view = {}
    for layer in layers:
        # First the deletions, which touch only the layers below...
        view = {p: data for p, data in view.items() if not hidden_by(p, layer)}
        # ...then the files of this layer. The markers themselves stay invisible.
        for path, data in layer.items():
            if not posixpath.basename(path).startswith(WHITEOUT):
                view[path] = data
    return view
```

Two details are worth a look:

- **The order inside the loop.** A whiteout hides only what is *below* it. If one layer deletes a file and writes it again, the new file must survive. So deletions come first.
- **`hidden_by` walks up the path.** A whiteout for `cache` must also hide `cache/a/b.bin`.

> Run it yourself: `python3 code/layers_lab.py`

It builds the hand example twice, with KB in place of MB. Compare "visible" and "stored" for the two images, then look at what a one-byte edit copies.

## 6. Put the parts together (optional)

> Optional, go deeper. You can skip this now and come back in Intermediate.

[`code/mini_container.py`](../code/mini_container.py) is a small `docker run`. Its steps:

1. Make a cgroup and write the limits.
2. Fork. The child writes `0` to `cgroup.procs`, which means "me", so all that follows is under the limits.
3. Call `unshare`, then fork again. The grandchild is number 1 in the new PID namespace.
4. The grandchild sets the host name, mounts the overlay, a new `/proc` and a tiny `/dev`, and swaps the root.
5. It replaces itself with your command, using `exec`. The command *is* now process 1.
6. When it ends, the parent prints two cgroup files and removes the group.

> **This is not a safe sandbox.** Use a VM that you can delete, with nothing in it that you care about. The script needs root, and root inside is root outside. It blocks no system call and takes away no right. Never run code in it that you do not trust.

You need a folder with a small Linux system. Alpine Linux publishes one of about 4 MB. In an x86 VM, from the course folder (ARM has its own `aarch64` file):

```bash
curl -O https://dl-cdn.alpinelinux.org/alpine/v3.25/releases/x86_64/alpine-minirootfs-3.25.1-x86_64.tar.gz
echo "b1382140c8e6c1b83d2aa7a1e2f1ea96d049110e9e75f79ea64af63ec0fa5a53  alpine-minirootfs-3.25.1-x86_64.tar.gz" | sha256sum -c
mkdir -p ~/rootfs
sudo tar -xzf alpine-minirootfs-3.25.1-x86_64.tar.gz -C ~/rootfs
```

> Run it yourself: `sudo python3 code/mini_container.py ~/rootfs -- /bin/sh`

Try these inside. Say first which part is responsible:

- `ps`: you should see only the shell and `ps` itself. If you see the whole machine, `/proc` is the old one.
- `hostname` and `ip addr`: a new name, and a network with only a loopback card.
- `touch /hello`, then `exit`, then start again and look for the file. The writable layer was deleted.
- `tail /dev/zero`: `tail` looks for the end of a line that never comes and keeps everything in memory. The kernel should kill it at 64 MB. After `exit`, look for `oom_kill` in the printed `memory.events`.

## 7. The tool people use: `docker run`

Every common flag is one of the parts above:

| Flag | What it sets |
|---|---|
| `--cpus=0.5` | `cpu.max` of the cgroup |
| `--memory=64m` | `memory.max` |
| `--pids-limit=100` | `pids.max` |
| `--network host` | No new network namespace |
| `-v /data:/data` | One more mount in the mount namespace |
| `--read-only` | The root is mounted read-only |
| `--user 1000` | The user number of the process. It does not make a user namespace |
| `--rm` | Delete the writable layer at the end |
| `--init` | A tiny program becomes process 1 (section 9) |
| `--cap-drop`, `--security-opt` | Which special rights and system calls are allowed |

One flag needs a warning. `--privileged` gives all special rights and all devices of the host. The [Docker documentation](https://docs.docker.com/reference/cli/docker/container/run/) says that such a container is not a securely sandboxed process and can take control of the host. If a guide tells you to add it, find out which single right is missing instead.

With `--memory=64m` alone, Docker also allows the same amount of swap. For a hard limit, set `--memory-swap` to the same value.

## 8. The lab: check the 350 ms

Test it on a Linux machine with Docker. The baseline is the same program without a limit.

```bash
cat > quota.py <<'EOF'
import statistics
import time


def burn(seconds):
    """Use this much CPU time, and return how long it took on the clock."""
    clock, cpu = time.perf_counter(), time.process_time()
    while time.process_time() - cpu < seconds:
        pass
    return (time.perf_counter() - clock) * 1000


waits = []
for _ in range(20):
    time.sleep(0.3)            # let the quota fill up again
    waits.append(burn(0.2))
print(f"median {statistics.median(waits):.0f} ms, "
      f"from {min(waits):.0f} to {max(waits):.0f} ms")
print(open("/sys/fs/cgroup/cpu.stat").read())
EOF
```

> Run it yourself: `docker run --rm -i python:3.13-slim python - < quota.py`, then the same with `--cpus=0.5` after `--rm`.

The program burns CPU time, not a fixed number of loops, so a fast and a slow computer do the same work. The pause matters: without it, a round can start with an empty quota, and the average moves to 400 ms, which is 200 ms at half speed.

How to read it:

- **Without a limit, clearly above 200 ms:** other programs are using the machine. Stop them first, or the comparison means nothing.
- **With the limit, between 300 and 350 ms:** the model is right. The spread comes from where in a period each round starts.
- **With the limit, still near 200 ms:** the limit did not arrive. Check `nr_periods` and `nr_throttled` in the output. If they are missing or zero, the container has no quota.

Then see the memory limit:

```bash
docker run --name big --memory=64m --memory-swap=64m python:3.13-slim \
  python -c "x = b'x' * 200_000_000; print('still alive')"
echo $?
docker inspect --format '{{.State.OOMKilled}}' big
docker rm big
```

Look for exit code 137 and the missing message. Now replace `b'x' * 200_000_000` with `bytes(200_000_000)`, which means 200 MB of zeros. Python asks Linux for memory that is already zero and writes nothing into it, and Linux gives out real memory only when it is first written. The program may survive. (`bytearray(200_000_000)` does not show this: Python writes the zeros itself, so the memory is used at once.) So a program can ask for more than its limit and die much later, at a line that looks harmless.

## 9. Where it breaks

**The process that ignores `docker stop`.** `docker stop` sends SIGTERM and, after 10 seconds by default, SIGKILL. A normal process without a handler dies from SIGTERM at once. Process 1 is special: the kernel protects the first process of a PID namespace, and [drops signals](https://man7.org/linux/man-pages/man7/pid_namespaces.7.html) for which it has set no handler. So your program, now number 1, does not hear SIGTERM. Ten seconds later it is killed in the middle of its work. Handle SIGTERM in your program, as lesson 9.7 does, or use `--init`: a tiny program at number 1 that passes signals on.

**The shared kernel.** This is the real price of being light. A container talks to the same kernel as everything else on the server, through hundreds of system calls. If one of those calls has a security hole, a process in a container may get out. Docker lowers the risk: it drops most special rights and blocks some system calls by default. For code written by strangers, or by a model, put a VM around it, or use a tool that gives each container its own kernel. Lesson 8.15 (Coding agents and the box they run in) goes further.

**The Docker socket.** Whoever may talk to the Docker daemon can start a container with the host's `/` mounted in it. That is full control of the server. Treat the right to use Docker like root.

## Exercises

**1. By hand.** The limit is 50 ms per 100 ms, and the quota is full. A 200 ms request arrives 30 ms after the start of a period. How long does it take? (Answer: it runs from 30 to 80, 100 to 150, 200 to 250 and 300 to 350. It ends at 350 and started at 30, so 320 ms.)

**2. By hand.** The same 200 ms of work on one thread, with `cpu.max` set to "100000 200000". That is also half a CPU. How long does it take from the start of a period? (Answer: 0 to 100, then 200 to 300, so 300 ms. A longer period gives fewer pauses, but each one is longer: 100 ms.)

**3. By hand.** An image has 900 MB of packages in one layer. The next step is `RUN chmod -R a+rX /opt/packages`, and it changes every file. How big is the image, and why? (Answer: about 1,800 MB. In an image, a file whose permissions change is stored again in full in the new layer. Set permissions in the step that creates the files.)

**4. Harder (optional, section 6).** Take the line that mounts `/proc` out of `mini_container.py` and run `ps` in the VM. Then put it back and remove `os.CLONE_NEWNET` instead, and look at `ip addr`. Explain both. (Answer: without the mount, `/proc` is an empty folder from the root file system, so `ps` has nothing to read. Without the flag, the container shares the host's network and sees all its cards.)

## Check yourself

<details>
<summary>A service uses 30% of its CPU limit on average and has slow requests. How can the limit be the cause?</summary>

The quota is per 100 ms, and the average hides it. A short burst on many threads empties the quota in a few milliseconds and then waits for the next period. Read `nr_throttled`.
</details>

<details>
<summary>A container ended with code 137. What do you know?</summary>

It was killed by signal 9. It may be the memory limit, or a `docker stop` that took too long, or somebody's `kill -9`. `OOMKilled` or `memory.events` tells you which.
</details>

## Summary

- A container is a normal process with a limited view (namespaces), a limited budget (cgroups) and its own root directory.
- A CPU limit pauses, a memory limit kills. Under half a CPU, 200 ms of work takes 350 ms.
- Image layers are read-only and shared. A change copies the whole file up, and a deletion only hides.
- Process 1 does not hear SIGTERM unless it has a handler.
- All containers share one kernel. That makes them light, and a weaker wall than a VM.

**Next: [9.6 Images That Build Fast and Stay Small](06-images.md).** You know what a layer is. Now you decide what goes into each one, and in which order.

## Further reading

All pages opened on 2026-12-23.

- [`namespaces(7)`](https://man7.org/linux/man-pages/man7/namespaces.7.html), [`pid_namespaces(7)`](https://man7.org/linux/man-pages/man7/pid_namespaces.7.html) and [`user_namespaces(7)`](https://man7.org/linux/man-pages/man7/user_namespaces.7.html).
- [`pivot_root(2)`](https://man7.org/linux/man-pages/man2/pivot_root.2.html), with an example program in C that does what section 4 does.
- [CFS bandwidth control](https://docs.kernel.org/scheduler/sched-bwc.html), the kernel's own text on quota, period and throttling.
