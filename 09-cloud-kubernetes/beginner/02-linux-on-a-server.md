# 9.2 Linux on a Server

A training job that works for you can fail for the server. The code is the same and the file is the same. What changed is **who** is asking. On a server, programs run under different users, and are stopped by other programs. This lesson explains the rules behind that, so that you can work out the cause of a refusal instead of guessing.

By the end you will be able to:

- explain any "Permission denied" by walking the path, one directory at a time
- predict the mode of a new file from the umask
- write a worker that saves its state when it is asked to stop
- read an exit code such as 137 or 143
- say why a program has "too many open files", and why a disk can be full of nothing

**You need:** the shell and the basic letters `r`, `w` and `x` from lesson 1.13 (The shell). **Time:** about 2.5 hours with the lab.

The script is [`code/permissions_lab.py`](../code/permissions_lab.py). It uses only the standard library.

## 1. The problem

Maya prepares a dataset on a shared server. A training job will read it. The job runs under its own user, `trainer`, so that a mistake in the job cannot damage Maya's files. Maya makes the file readable for everybody:

```bash
chmod 644 /home/maya/data/train.csv
```

The job starts and dies at once: `Permission denied: '/home/maya/data/train.csv'`.

Maya looks again. The mode is `-rw-r--r--`, so everyone may read. Then Maya tries the famous repair, `chmod 777 train.csv`. Now everybody may even change the file, and the job still fails with the same message.

The message names the file, but the file is not the problem. The problem is Maya's home directory, which has mode 700. Nobody but Maya may pass through it. The kernel (the core of the system, which every program must ask for files) never got as far as the file.

## 2. The kernel knows numbers, not names

To the kernel, a user is a number, the **uid**. A group is a number too, the **gid**. The names live in the files `/etc/passwd` and `/etc/group`, and are there for people. User 0 is **root**, the administrator.

Every running program is a **process**. It carries:

- one uid, normally that of whoever started it
- one main gid, and a list of extra groups

Every file and directory carries one owner, one group and a mode. A permission check compares the numbers on the process with the numbers on the file.

```bash
id                    # your own numbers
ps -o user,group,pid,cmd -p 4821   # who process 4821 runs as
stat -c '%U %G %a %n' train.csv    # owner, group, mode, name
```

Two consequences:

- **A file can change hands.** On another server, uid 1000 may be a different person. The numbers travel with the disk, the names do not.
- **A new group needs a new login.** The groups are attached to a process when you log in, and passed on to its children. After `sudo usermod -aG mldata trainer`, a shell that is already open does not have the group. Log in again, or restart the service.

## 3. The check, step by step

Modes were introduced in lesson 1.13. Here we need two facts that a first look usually skips.

### Fact 1: every directory on the way is a gate

The letters mean different things on a directory:

| Letter | On a file | On a directory |
|---|---|---|
| `r` | read the content | list the names inside |
| `w` | change the content | add, rename and remove names (needs `x` too) |
| `x` | run it as a program | pass through it to something inside |

To open `/home/maya/data/train.csv`, the kernel starts at `/` and goes one name at a time. It needs `x` on `/`, on `home`, on `maya` and on `data`. Only then does it look at `r` on `train.csv`. The first missing `x` ends the walk, and the program gets the error `EACCES`, printed as "Permission denied" ([path_resolution(7)](https://man7.org/linux/man-pages/man7/path_resolution.7.html)).

![The walk stops at the directory maya, before the file is looked at](../images/path-walk.svg)

With `x` and without `r` on a directory, you may open a file whose name you know, but you cannot list the names.

One more thing follows. **Deleting a file changes the directory, not the file.** So the right to delete depends on `w` and `x` on the directory.

### Fact 2: only the first matching class counts

The nine letters are three classes: owner, group, other. The kernel picks **one** class and stops:

1. Is your uid the owner? Use the owner bits.
2. If not, is the file's group one of your groups? Use the group bits.
3. If not, use the other bits.

It does not add the classes up, and it does not try the next class if the first refuses. We can see that with a strange mode, **0477**.

| Class | Digit | Bits | Rights |
|---|---|---|---|
| owner | 4 | 100 | `r--` |
| group | 7 | 111 | `rwx` |
| other | 7 | 111 | `rwx` |

Maya owns the file and wants to write. Step 1 matches, the owner bits are `r--`, and the answer is no. A complete stranger falls through to step 3 and may write. The owner has fewer rights than a stranger. Nobody wants this mode, but it proves the rule. (Maya can still run `chmod`, because changing the mode belongs to the owner, whatever the bits say.)

## 4. Where modes come from: the umask

You rarely choose the mode of a new file. The program asks for one, usually **666** for a file and **777** for a directory. Then the **umask** of the process switches bits off. Every bit that is 1 in the umask becomes 0 in the result:

$$
\text{mode} = \text{requested} \;\&\; \sim\text{umask}
$$

Here $\&$ means "1 only if both are 1", and $\sim$ flips every bit.

**By hand, with umask 027:**

| | Owner | Group | Other | Result |
|---|---|---|---|---|
| umask 027 | 000 | 010 | 111 | |
| flipped | 111 | 101 | 000 | |
| file asks for 666 | 110 | 110 | 110 | |
| both | **110** | **100** | **000** | **640** |
| directory asks for 777 | 111 | 111 | 111 | |
| both | **111** | **101** | **000** | **750** |

So with umask 027 your group may read, and strangers get nothing. With the common umask 022, a file becomes 644 and a directory 755.

People often say "subtract the umask". That works for 022 and fails for others. With umask 033, subtraction gives a file $666 - 033 = 633$, which would let the group write. By bits, 6 is `110`, and switching off `011` leaves `100`, which is 4. The true result is **644**.

A service does not read your `.bashrc`, so it does not get your umask.

## 5. A shared folder that stays shared

Now we can repair Maya's problem. The best plan is a folder outside any home, and a group for the people and jobs that need it:

```bash
sudo groupadd mldata
sudo usermod -aG mldata trainer
sudo mkdir /srv/datasets
sudo chown maya:mldata /srv/datasets
sudo chmod 2750 /srv/datasets
```

Read 2750 from the right. Others get 0, nothing. The group gets 5, so members can list and enter. Maya gets 7. The 2 in front is the **setgid** bit. On a directory it means that new files inside take the group of the directory, not the group of the person who makes them ([inode(7)](https://man7.org/linux/man-pages/man7/inode.7.html)). Without it, Maya's new files would belong to Maya's own group, and `trainer` would be refused again next week.

A 1 in front is the **sticky** bit. `/tmp` uses it, with mode 1777. Everybody may create files there, but only the owner of the file, the owner of the directory or root may delete or rename one.

## 6. Build it

> Optional, go deeper: the Python code. Read on from "On a real machine, `namei -l` does the same walk for you" in any case. You need those two commands in the lab.

A **permission check** fits in a few lines. An **inode** is the record that the kernel keeps for each file. Our toy version has a name, an owner, a group and a mode. This picks the class:

```python
def class_bits(uid, gids, node):
    if uid == node.owner:
        return "owner", (node.mode >> 6) & 7
    if node.group in gids:
        return "group", (node.mode >> 3) & 7
    return "other", node.mode & 7
```

`>> 6` moves the nine bits six places to the right, so that the owner's three bits are last. `& 7` keeps only those three. The `if` lines **return**, so a later class is never asked. That is fact 2.

Fact 1 is a loop over the parents:

```python
def first_refusal(uid, gids, path_entries, want):
    *parents, target = path_entries
    for directory in parents:
        reason = refusal(uid, gids, directory, "x")
        if reason:
            return reason
    return refusal(uid, gids, target, want)


def can_access(uid, gids, path_entries, want):
    return first_refusal(uid, gids, path_entries, want) is None
```

`refusal` checks one inode, and names the class and the missing letters. That reason is what the real error message leaves out.

> Run it yourself: `python code/permissions_lab.py walk`

First read the six cases in `walk_demo` and write down your answers. If one is wrong, look at which class the script names.

On a real machine, `namei -l` does the same walk for you and shows every step:

```bash
sudo namei -l /home/maya/data/train.csv
```

Read the lines from the top. For each directory, find the one class that applies to the user of the **job**, not to you, and look for `x`. The first line without it is your answer. You can then test as the real user:

```bash
sudo -u trainer head -c 100 /home/maya/data/train.csv
```

## 7. Processes and signals

A server has no window with a close button. A process is stopped by a **signal**, a small numbered message from the kernel or from another process.

| Signal | Number | Who sends it | Can the program react? |
|---|---|---|---|
| SIGHUP | 1 | the terminal, when it goes away | yes |
| SIGINT | 2 | Ctrl+C | yes |
| SIGKILL | 9 | `kill -9`, or the kernel when memory runs out | **no** |
| SIGTERM | 15 | plain `kill`, systemd, Docker, Kubernetes | yes |

For all four, the default is that the process ends. A program may install its own function, a **handler**, to do something else first. For SIGKILL this is impossible: it cannot be caught, blocked or ignored ([signal(7)](https://man7.org/linux/man-pages/man7/signal.7.html)).

Ctrl+C and `kill` are different signals, and Python treats them differently. SIGINT becomes a `KeyboardInterrupt`, so `finally` blocks run. SIGTERM has no handler in Python unless you install one, so the process ends on the spot and `finally` blocks do **not** run. A program that saves nicely on Ctrl+C may lose its work on a server, where most tools send SIGTERM.

The usual way to stop a service is a contract in two steps: send SIGTERM, wait a while, then send SIGKILL. The wait is yours for saving. In systemd it is 90 seconds unless somebody changed it ([systemd-system.conf(5)](https://man7.org/linux/man-pages/man5/systemd-system.conf.5.html)).

### A handler that is safe

A handler can run between any two lines of your program, for example halfway through a write. So the handler should do almost nothing. It leaves a note, and the main loop reads the note at a safe point:

```python
received = []

def remember(signum, frame):
    received.append(signum)

signal.signal(signal.SIGTERM, remember)

while done < total and not received:
    time.sleep(seconds)            # stands for one step of real work
    done += 1
    if done % every == 0:
        save_state(path, done)
save_state(path, done)
```

One step must be shorter than the wait before SIGKILL. If a step takes ten minutes, the loop does not look at the note in time.

`save_state` has its own trap. If the process is killed while writing `state.json`, the file is cut in half and the old state is gone too. So the function writes to a second name, and then renames it. A rename within one file system replaces the old name in one step, so a reader sees the old file or the new one, never a mixture.

**How much can we lose?** Suppose we save every 10 steps, and the process is stopped during step 48. With SIGTERM, step 48 is finished and saved, and nothing is lost. With SIGKILL, the last save was at step 40. Steps 41 to 47 were finished and are gone, so we lose 7 steps, plus the part of step 48. Lesson [9.9](09-renting-machines.md) works out how often to save when machines can disappear.

## 8. Exit codes

When a process ends, it leaves a number from 0 to 255 for its parent. Zero means success. If a signal ended the process, the shell reports **128 plus the signal number**.

| Code | Meaning | First thing to check |
|---|---|---|
| 126 | the file was found, but may not be executed | the `x` bit |
| 127 | the command was not found | `PATH`, a typing mistake |
| 137 | $128 + 9$, SIGKILL | the memory: `sudo dmesg \| grep -i oom` |
| 143 | $128 + 15$, SIGTERM | who stopped it, for example a deploy |

For code 137, the program's own log says nothing, because the program had no chance to write. When memory runs out, the kernel picks a process and kills it. The evidence is in the kernel's log.

Our worker returns 143 itself after a clean stop. That way, whoever started it can tell "finished" (0) from "stopped early, continue later" (143).

## 9. Open files have a limit

Each open file, network connection or pipe takes one entry in a table of the process, a **file descriptor**. The table has a limit. Past it, the next `open` fails with "Too many open files".

There are two limits. The **soft** limit is the one that applies. The process may raise it up to the **hard** limit. For services, systemd uses 1,024 soft and 524,288 hard by default ([systemd-system.conf(5)](https://man7.org/linux/man-pages/man5/systemd-system.conf.5.html)).

Take a service at that soft limit, with an example of 24 files open for itself. It can hold $1{,}024 - 24 = 1{,}000$ connections. Client 1,001 fails, with plenty of memory left.

```bash
grep 'open files' /proc/4821/limits   # the limits of process 4821
sudo ls /proc/4821/fd | wc -l         # how many it uses now
```

Look at the process itself, not at `ulimit -n` in your shell. A service does not get its limits from there. For a service, set `LimitNOFILE=` in its unit file (lesson [9.3](03-remote-work.md)).

But first ask **why** the number is high. If it grows for days while the traffic stays the same, something opens files and never closes them. Raising the limit only moves the crash to next week.

**A disk full of nothing.** Descriptors explain another puzzle. `df` says that the disk is full, but `du` cannot find the files. When you delete a file that a process still holds open, only the name goes away. The space is freed when the last descriptor closes. Find it with `sudo lsof +L1`, which lists open files that have no name left, then restart that process.

## 10. Lab

You need a Linux machine that you may break. A virtual machine on your own computer costs nothing. [Multipass](https://documentation.ubuntu.com/multipass/latest/) makes Ubuntu machines on Linux, macOS and Windows. We use the same one in lessons 9.3 and 9.4.

> **What this can cost:** nothing, if the machine runs on your own computer. A rented machine bills until you delete it (lesson [9.9](09-renting-machines.md)).

```bash
multipass launch --name lab
multipass transfer code/permissions_lab.py lab:permissions_lab.py
multipass shell lab
```

**Part A: repeat Maya's day.** Inside the machine:

```bash
sudo useradd --create-home maya
sudo useradd --create-home trainer
sudo chmod 700 /home/maya
sudo -u maya mkdir /home/maya/data
echo "a,b" | sudo -u maya tee /home/maya/data/train.csv
sudo chmod 644 /home/maya/data/train.csv
sudo -u trainer cat /home/maya/data/train.csv
```

The last command should be refused. Find the cause with `namei -l`. Then make three repairs, one at a time, and undo each before the next: (1) `chmod 777` on the file, (2) `chmod 711` on the home directory, (3) the shared folder of section 5, with the file **copied** there. For each, test twice: can `trainer` read the file, and can a third user read it?

Repair 1 should change nothing. Repair 2 should let `trainer` in, but also everybody else who knows the path. Only repair 3 separates the two users. If repair 3 fails, check the group of the file. If you used `mv` instead of `cp`, exercise 2 explains it.

**Part B: a polite stop and a hard one.**

> Run it yourself: `python3 permissions_lab.py work state.json & wait $!; echo "exit code $?"`

It works for about 100 seconds and prints its process id. Open a second shell with `multipass shell lab`, and stop it during step 15 or so with `kill <pid>`. Read `state.json` and the exit code. Start it again: it should continue from the saved step. Now stop it with `kill -9 <pid>`, not directly after a multiple of ten, and look at both again.

- After SIGTERM, the state should hold the last finished step, and the code should be 143.
- After SIGKILL, the state should hold an older multiple of ten, or the number it started from, and the code should be 137.
- If SIGTERM also loses steps, the signal probably went to another process, for example a shell around the program. Lesson [9.7](07-running-a-service.md) returns to this.

**Delete everything:** leave the machine with `exit`. Keep it for the next two lessons, or run `multipass delete lab`, then `multipass list`, which must no longer show it. Older versions keep deleted machines until you also run `multipass purge`.

## 11. Where this picture breaks

**Root ignores most of it.** Root may read and write any file, whatever the mode says. Only executing needs at least one `x` bit somewhere on the file. So a test as root proves nothing about the job. "It works with sudo" is not a repair.

**Modes are not the only guard.** If the path is clean and the refusal stays, look further:

| What you see | Possible cause | Where to look |
|---|---|---|
| "Read-only file system" | the disk is mounted read-only, perhaps after an error | `findmnt`, `dmesg` |
| refused, but modes are right | extra rules (SELinux or AppArmor) limit the program | the kernel log |
| a script with `x` that does not start | the disk is mounted with `noexec` | `findmnt` |

**Root is not always root.** A network disk or a container can translate user 0 to a harmless user, and then even root is refused.

**Some processes do not die.** A process in state `D` in `ps` waits inside the kernel, often for a disk or a network share. Usually not even SIGKILL works until that wait ends. State `Z`, a zombie, is already dead, and only waits for its parent to read its exit code.

## Exercises

**1. By hand.** The umask is 077. What modes do a new file and a new directory get? When is this a good choice?

**2. Diagnose.** `/srv/datasets` has mode 2750 and belongs to `maya:mldata`. Maya moves `/home/maya/new.csv` there with `mv`. The file has mode 640 and belongs to `maya:maya`. `trainer` is in `mldata`. Can `trainer` read it?

**3. Decide.** `/work` belongs to Maya and has mode 755. In it lies `result.bin`, owned by root, mode 600. Can Maya read it? Can Maya delete it? What if the directory were `/tmp`?

**4. Code (optional, section 6).** Write `can_delete(uid, gids, path_entries)` with the functions of this lesson. Remember the sticky bit.

<details>
<summary>Answers</summary>

**1.** 600 and 700. Only the owner gets anything. Good for keys and private data, bad for files that a team or a service must read.

**2.** No. The directory lets `trainer` through as a member of the group. The file belongs to group `maya`, and `trainer` is not in it. So the class is "other", with 0. The setgid bit works when a file is **created**. `mv` within one file system keeps the same inode, with its old group. Use `chgrp mldata`, or copy the file.

**3.** Maya cannot read it: Maya is "other" for that file, with 0. Maya can delete it, because Maya owns `/work` and has `w` and `x` there. In `/tmp` the sticky bit asks for the owner of the file, the owner of the directory or root. Maya is none of them, so the answer is no.

**4.**

```python
def can_delete(uid, gids, path_entries):
    *parents, target = path_entries
    if not can_access(uid, gids, parents, "wx"):
        return False
    directory = parents[-1]
    sticky = directory.mode & 0o1000
    return not sticky or uid in (0, directory.owner, target.owner)
```
</details>

## Check yourself

<details>
<summary>A file has mode 644 and a user still gets "Permission denied" for reading. What do you check first?</summary>

Every directory on the path, from `/` down, for `x` in the class that applies to that user. `namei -l` shows them all.
</details>

<details>
<summary>Why does our signal handler not save the state itself?</summary>

It can run at any moment, also in the middle of a step or of another save. So it only leaves a note. The loop saves at a point where the state is complete.
</details>

<details>
<summary>Why is `chmod 777` a bad repair, even when it works?</summary>

It gives every user the right to change the file or directory. It also hides which right was missing, so the same fault comes back with the next file.
</details>

## Summary

- The kernel compares numbers: the uid and groups of the process with the owner, group and mode of the file.
- Every directory on the path needs `x`. The first refusal ends the walk.
- Only the first matching class counts. The umask only switches bits off.
- SIGTERM can be handled, SIGKILL cannot. Save when asked, and also save regularly.
- 137 and 143 are 128 plus the signal. For 137, read the kernel log.
- An open file holds a descriptor and its disk space, even after its name is deleted.

**Next: [9.3 Remote Work That Survives](03-remote-work.md).** You close the laptop and a six-hour run ends. We find out which signal did it, and hand the run to something that stays.

## Further reading

- [path_resolution(7)](https://man7.org/linux/man-pages/man7/path_resolution.7.html).
- [signal(7)](https://man7.org/linux/man-pages/man7/signal.7.html). All signals and their defaults.
- [Python's `signal` module](https://docs.python.org/3/library/signal.html). What a handler may do.
- [umask(2)](https://man7.org/linux/man-pages/man2/umask.2.html). The formula of section 4, in the original.

The linked pages were checked on 23 December 2026.
