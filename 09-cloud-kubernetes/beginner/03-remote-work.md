# 9.3 Remote Work That Survives

You start a training run on a server at noon. It needs six hours. At one o'clock you close the laptop and go home. In the evening you connect again, and the run is gone. There is no error message and no result.

Nothing was wrong with the code. The run belonged to your connection, and ended with it. This lesson moves the run to an owner that stays, and then deals with crashes, reboots, large copies and new disks.

By the end you will be able to:

- explain which signal ended the run, and choose between tmux and systemd
- write a unit file, and predict when systemd will give up restarting it
- reach a notebook on a server without opening it to the internet
- estimate a copy before you start it, and explain what `rsync` sends the second time
- add a disk without destroying one
- read `nvidia-smi` without being fooled (optional)

**You need:** [lesson 9.2](02-linux-on-a-server.md), above all signals and exit codes. **Time:** about 3 hours with the lab.

The script is [`code/sync_lab.py`](../code/sync_lab.py). It uses only the standard library.

## 1. What killed the run

When you log in with `ssh`, the server starts a shell for you on a **terminal**. That terminal is only software, and it exists for this one connection. The shell starts your program, so the program hangs on the same terminal.

When the connection ends, this happens:

1. The SSH server closes the terminal.
2. The kernel sends **SIGHUP** ("hang up") to the shell.
3. The shell passes SIGHUP on to its jobs, and exits ([bash(1)](https://man7.org/linux/man-pages/man1/bash.1.html)).
4. Your program has no handler for SIGHUP. The default is to end.

A closed laptop does not say goodbye, and the server may notice only after some minutes. So the run sometimes lives a little longer than the connection.

`nohup python train.py &` makes the program ignore SIGHUP. It works, but the run is then hard to watch and control. There are two better owners.

## 2. Two owners that stay

**tmux** is a program that keeps terminals alive on the server. Your shell runs inside a tmux session, and the session belongs to the tmux server process, not to your connection. When you disconnect, only the window onto it closes.

```bash
tmux new -s train        # make a session named train, then start the run in it
# press Ctrl+b, then d   # leave it running
tmux attach -t train     # come back later, from any computer
```

**systemd** is the first process on most Linux servers. It starts services at boot, restarts them, and collects their output. Your run becomes one of its services.

| The run was started | Connection lost | Program crashes | Server reboots |
|---|---|---|---|
| in the SSH shell | ends | ends | ends |
| in tmux | goes on | ends | ends |
| as a systemd service | goes on | starts again, if you ask for it | starts again, if enabled |

Use tmux for work that you watch and change. Use systemd for everything that must be there tomorrow without you.

The last row says "starts **again**", not "continues". systemd starts the same command from the beginning. Only a program that saves its state, like the worker of lesson 9.2, continues where it was.

One trap with tmux: a server can be set to end everything that a user started when that user logs out. The setting is `KillUserProcesses` in [logind.conf(5)](https://man7.org/linux/man-pages/man5/logind.conf.5.html). The manual gives "yes" as the default, and distributions may choose otherwise. Test it once with a harmless `sleep 600`.

## 3. A unit file, line by line

We hand the worker from lesson 9.2 to systemd. A service is described in a **unit file**. This one goes to `/etc/systemd/system/toy-train.service`:

```ini
[Unit]
Description=Toy training run
StartLimitIntervalSec=600
StartLimitBurst=5

[Service]
User=trainer
StateDirectory=toy-train
ExecStart=/usr/bin/python3 /opt/toy-train/permissions_lab.py work /var/lib/toy-train/state.json --total 1200
Restart=on-failure
RestartSec=10
SuccessExitStatus=143
TimeoutStopSec=120

[Install]
WantedBy=multi-user.target
```

- **`User`**: not root. If the job goes wrong, `trainer` can damage less.
- **`StateDirectory`**: systemd creates `/var/lib/toy-train`, and gives it to that user.
- **`ExecStart`**: no shell reads this line and your `.bashrc` is not loaded. For a virtual environment, write the full path of its Python.
- **`Restart=on-failure`**: start again after an exit code other than 0, or after a signal such as SIGKILL. Not after a clean end.
- **`SuccessExitStatus=143`**: our worker returns 143 after a polite stop. Without this line, every `systemctl stop` would be shown as a failure.
- **`TimeoutStopSec`**: the wait between SIGTERM and SIGKILL. It must be longer than your slowest step plus one save.
- **`WantedBy`**: `enable` uses this line to start the service at boot.

```bash
sudo systemctl daemon-reload           # read the changed file
sudo systemctl enable --now toy-train  # start now, and at every boot
systemctl status toy-train
```

A service that was started but not enabled works perfectly until the first reboot.

## 4. When does systemd give up?

Restarting is useful for a fault that passes, such as a network that is not up yet. For a typing mistake in the code it is useless. So systemd counts starts. If a unit is started more than `StartLimitBurst` times within `StartLimitIntervalSec`, the next start is refused, and systemd stops trying ([systemd.unit(5)](https://man7.org/linux/man-pages/man5/systemd.unit.5.html)). The first start counts too.

Let $d$ be the time from one start to the next: how long the program runs before it fails, plus `RestartSec`. The starts come at $0, d, 2d, \dots$ With a burst of $B$, the first start that can be refused is number $B + 1$, at time $B \times d$. It is refused only if it still falls inside the interval $I$:

$$
B \times d \le I
$$

If not, the counting begins again and the limit is **never** reached.

**Three settings by hand.** The program fails at once, so $d$ is just `RestartSec`.

| Setting | $B$ | $d$ | $I$ | $B \times d$ | What happens |
|---|---|---|---|---|---|
| A: our first lab | 4 | 5 s | 60 s | 20 s | starts at 0, 5, 10, 15; the one at 20 is refused |
| B: with `RestartSec=5` | 5 | 5 s | 10 s | 25 s | never gives up |
| C: only `Restart=on-failure` | 5 | 0.1 s | 10 s | 0.5 s | gives up after half a second |

B and C use the defaults of systemd: five starts in 10 seconds, 100 ms between them.

Setting A gives 4 starts, so **3 restarts**. B looks careful, but a broken program starts $86{,}400 / 5 = 17{,}280$ times a day, and the unit never reaches the state "failed" that an alarm would notice. C has the opposite fault. If a database needs 30 seconds to come back, your service uses up its five starts in half a second and then stays down.

So choose two numbers. **How long may the thing I depend on be away?** The last allowed start comes at $(B-1) \times d$, and that must be later. **How soon do I want to know that it is really broken?** That is about $B \times d$. Our `toy-train` waits 10 s and allows 5 starts, so it survives a gap of about 40 seconds and gives up at 50.

After it gives up, repair the cause, then run `sudo systemctl reset-failed toy-train` and start it.

## 5. Logs and timers

systemd collects what the service prints in the **journal**:

```bash
journalctl -u toy-train -f                  # follow it live
journalctl -u toy-train -b -1 -n 50         # last 50 lines before the last reboot
journalctl -u toy-train --since "1 hour ago"
```

If a Python service seems silent, its output is probably waiting in a buffer. Set `Environment=PYTHONUNBUFFERED=1` in the unit.

For work at fixed times there is the older `cron`, and there are systemd **timers**. A timer is a second file beside the service, here `nightly.timer`, which starts `nightly.service`:

```ini
[Timer]
OnCalendar=*-*-* 03:00:00
Persistent=true

[Install]
WantedBy=timers.target
```

Timers have three advantages ([systemd.timer(5)](https://man7.org/linux/man-pages/man5/systemd.timer.5.html)). The output goes to the journal. If last night's run is still active, a second one is not started beside it. With `Persistent=true`, a run that was missed while the server was off is made up at the next boot. Check the server's time zone with `timedatectl`.

## 6. A tunnel instead of an open door

Lesson 1.17 (GitHub, SSH keys and pull requests) explains how a key proves who you are. Servers use the same thing: your public key is one line in `~/.ssh/authorized_keys` on the server. Put the connection details in `~/.ssh/config` on your laptop:

```text
Host trainbox
    HostName 203.0.113.42
    User ubuntu
    IdentityFile ~/.ssh/id_ed25519
    ServerAliveInterval 30
```

Now `ssh trainbox` is enough, also for `rsync`. The last line sends a small message when the connection is quiet for 30 seconds, so that it is not dropped on the way.

On the first connection, SSH shows the fingerprint of the server's own key. If it later warns that this key has changed, either the server was rebuilt or somebody stands in between. Find out which before you delete the old entry.

**Now the notebook.** Jupyter runs on the server, on port 8888. The tempting repair is to open that port to the internet. But a notebook runs any code that you type, so whoever gets in has a shell. Let it listen on `127.0.0.1` only, and bring the port to you through SSH:

```bash
ssh -N -L 8888:127.0.0.1:8888 trainbox
```

Read `-L` from left to right: listen on port 8888 of my laptop, and send everything to `127.0.0.1:8888` **as seen from the server**. Open `http://127.0.0.1:8888` in your browser. Nobody outside can reach it.

## 7. Moving a lot of data

First calculate. Networks are measured in **bits** per second, files in **bytes**, and one byte is 8 bits. For 200 GB at 100 Mbit/s:

$$
\frac{200 \times 10^9 \times 8}{100 \times 10^6} = 16{,}000 \text{ s} \approx 4.4 \text{ hours}
$$

That is the best case. Now 4 GB of it change. If we could send only those: $4 \times 10^9 \times 8 / 10^8 = 320$ s, a little over five minutes. This is the job of `rsync`:

```bash
rsync -a --partial --info=progress2 ./dataset/ trainbox:/srv/datasets/images/
```

`-a` keeps modes and times. `--partial` keeps a half-sent file, so a broken copy of one large file does not begin from zero. The slash after `dataset` means "the content of this directory". Without it, you get `images/dataset`.

It saves work at two levels:

1. **Whole files.** If size and time of last change are the same on both sides, the file is skipped without being read. A file that changed but kept both is missed. With `--checksum`, every file is read and compared.
2. **Parts of files.** If a file did change, only the new parts are sent.

### Fixed blocks, and how they fail (optional)

> Optional, go deeper. You can skip this now and come back in Intermediate.

Cut the old file into blocks of equal size and compute a **hash** of each, a short fingerprint. The other side does the same for the new file. Where the hashes of block $n$ agree, nothing is sent.

This works when bytes are changed in place or added at the end. Now insert **one byte at the front**. Every later byte moves one place, so every block has new content, and the whole file is sent again.

![One inserted letter breaks all fixed blocks, while a rolling search finds them again](../images/fixed-and-rolling-blocks.svg)

The old blocks are all still there, only not at the places where we looked. So we must look for them at **every** position. With blocks of 1,024 bytes that means hashing 1,024 bytes for each single step.

### A checksum that rolls (optional)

> Optional, go deeper. You can skip this now and come back in Intermediate.

rsync solves this with a weak but quick checksum of two sums ([the original report](https://rsync.samba.org/tech_report/node3.html)). For a window of $S$ bytes $x_1 \dots x_S$:

$$
a = \sum_{i=1}^{S} x_i \qquad\qquad b = \sum_{i=1}^{S} (S - i + 1)\, x_i
$$

(Both are kept modulo $2^{16}$, which we leave out here.) Take the window 1, 2, 3, 4:

- $a = 1 + 2 + 3 + 4 = 10$
- $b = 4 \times 1 + 3 \times 2 + 2 \times 3 + 1 \times 4 = 20$

Now move one step: 1 leaves and 5 enters.

- $a' = a - 1 + 5 = 14$
- $b' = b - S \times 1 + a' = 20 - 4 + 14 = 30$

Why is $b'$ right? The leaving byte was counted $S$ times, so we take it away $S$ times. Every byte that stays moves forward and is counted once more, and the new byte is counted once. Together that is exactly $a'$. Check it directly on 2, 3, 4, 5: $8 + 9 + 8 + 5 = 30$.

Each step now costs a few additions, whatever the block size. The weak sum is easy to fool, so a match is only a hint. When it agrees with a known block, we compute the strong hash to be sure:

```python
candidates = known.get(sums)
found = candidates.get(strong(new[position:position + size])) if candidates else None
if found is not None:
    delta.append(found)            # "copy your block number `found`"
    position += size
else:
    literal.append(new[position])  # a byte that we must send
    sums = roll(*sums, new[position], new[position + size], size)
    position += 1
```

This is the heart of `rolling_delta`. The full function also handles the end of the file.

> Run it yourself: `python code/sync_lab.py`

It makes a random file of 256 blocks, applies four changes, and sends each with both methods. It also rebuilds the new file from the old one and the delta, and stops with an error if they differ. Compare the two methods line by line. For the first three changes, rolling should win nothing. For the inserted byte, fixed blocks should send everything and rolling almost nothing. The count leaves out the checksums themselves, which are a real cost: for a file that changed completely, all that extra work is wasted.

It cannot help much with compressed files either. Change one line and compress again, and most of the bytes after it are usually different.

## 8. Adding a disk without destroying one

A new disk is a row of empty blocks. It needs a **file system**, then a place in the directory tree. The command that makes a file system, `mkfs`, erases what was there. So first look, and prove that the disk is empty.

```bash
lsblk -f                          # all disks, with file systems and mount points
sudo file -s /dev/nvme1n1         # the answer "data" means: no file system found
sudo mkfs.ext4 /dev/nvme1n1       # ERASES this disk
sudo mkdir -p /mnt/data
sudo mount /dev/nvme1n1 /mnt/data
sudo blkid /dev/nvme1n1           # shows its UUID
```

If `file -s` names a file system, **stop**: somebody's data is on it. Do not copy the device name from a guide, this one included. Names can change between reboots, which is why the permanent entry in `/etc/fstab` uses the UUID, the disk's own number:

```text
UUID=<the UUID from blkid>  /mnt/data  ext4  defaults,nofail  0  2
```

Without `nofail`, the server treats this disk as required for booting. If the disk is missing or the line has a mistake, the machine can stop in an emergency shell, before SSH is up. With `nofail`, the boot goes on ([systemd.mount(5)](https://man7.org/linux/man-pages/man5/systemd.mount.5.html)). Test the line while you are still logged in:

```bash
sudo findmnt --verify
sudo umount /mnt/data && sudo mount -a && findmnt /mnt/data
```

`nofail` moves the danger somewhere else. If the disk is missing, `/mnt/data` is an ordinary empty directory on the system disk, and your job happily fills that one. Put `RequiresMountsFor=/mnt/data` in the `[Unit]` part of the service. Then it does not start without the disk.

## 9. Is the GPU really working? (optional)

> Optional, go deeper. You can skip this now and come back in Intermediate.

`nvidia-smi` shows memory, processes and **GPU-Util**. The last number is easy to misread. NVIDIA defines it as the percentage of time in which one or more kernels (programs on the GPU) were running ([manual](https://docs.nvidia.com/deploy/nvidia-smi/index.html)). It says **how often** the GPU was busy, not **how much** of it.

Two examples by hand:

- Each training step waits 60 ms for data and computes 40 ms. GPU-Util is about $40 / (60 + 40) = 40\%$. The GPU waits for the loader. More loader processes or packed files help (lesson [9.14](../intermediate/14-storage.md)). With a GPU twice as fast, a step takes $60 + 20 = 80$ ms, not 50.
- A tiny kernel runs all the time, and uses a small part of the chip. GPU-Util is 100%. The job is still slow.

So low GPU-Util points to a problem, but high GPU-Util proves nothing. Watch the power next to it, and above all your own count of samples per second:

```bash
nvidia-smi --query-gpu=utilization.gpu,memory.used,power.draw,power.limit --format=csv -l 5
```

## 10. Lab

Use the machine `lab` from lesson 9.2, or make it again.

> **What this can cost:** nothing on your own computer. A rented server and its disk bill until you delete them.

**Part A: count the restarts.** Inside the machine, write `/etc/systemd/system/broken.service` with `sudo nano`:

```ini
[Unit]
StartLimitIntervalSec=60
StartLimitBurst=4

[Service]
ExecStart=/bin/sh -c 'echo started; exit 1'
Restart=on-failure
RestartSec=5
```

Predict first: how many lines "started", and after how many seconds is it over?

> Run it yourself: `sudo systemctl daemon-reload; sudo systemctl start broken; sleep 40; journalctl -u broken -o cat | grep -c '^started$'`

The rule of section 4 says 4. If you get more, an earlier test may be in the same journal. The restart counter in the journal can be one higher than the restarts that ran, because systemd counts a restart when it plans it, and the limit refuses it afterwards. Then change `RestartSec` to 20, predict again, and test. $4 \times 20 = 80 > 60$, so it should not give up. Stop it with `sudo systemctl stop broken`.

**Part B: survive.** From your laptop, run `multipass transfer code/permissions_lab.py lab:permissions_lab.py`. Inside the machine:

```bash
id trainer || sudo useradd --create-home trainer
sudo install -D -m 644 permissions_lab.py /opt/toy-train/permissions_lab.py
```

Install the unit of section 3 and enable it. Now try to lose the run in three ways, and read `/var/lib/toy-train/state.json` before and after each:

1. Close the terminal window. The number should keep growing.
2. `sudo systemctl kill --signal=SIGKILL toy-train`. After about 10 seconds it should start from the last regular save.
3. `sudo reboot`, wait, and connect again. It should continue from the step that was saved at SIGTERM. If it begins at zero, the state was not saved. If it does not run at all, it was not enabled.

**Part C: a disk that you may destroy.** Use a file that pretends to be a disk:

```bash
truncate -s 1G disk.img
DISK=$(sudo losetup --find --show disk.img); echo "$DISK"
```

Do all of section 8 with `"$DISK"` in place of `/dev/nvme1n1`, including the `fstab` line with `nofail`. Then reboot. The pretend disk is not connected again by itself, so the machine should start without it, and `/mnt/data` should be an empty directory.

**Delete everything:**

```bash
sudo systemctl disable --now toy-train
sudo systemctl stop broken
sudo rm /etc/systemd/system/toy-train.service /etc/systemd/system/broken.service
sudo systemctl daemon-reload
sudo nano /etc/fstab        # remove your line
rm disk.img
```

`systemctl list-unit-files 'toy-train*' 'broken*'` must list no units. Or delete the whole machine with `multipass delete lab`, if you do not go on to lesson 9.4.

## Exercises

**1. By hand.** A service loads a model for 60 s and then crashes. `RestartSec=5`, burst 4, interval 60 s. Does systemd ever give up? Which interval would you set?

**2. By hand (optional, section 7).** The window 2, 0, 1 has $a = 3$. Compute $b$. Then 2 leaves and 4 enters. Compute both sums by rolling, and check them directly.

**3. Diagnose.** (a) A service ran for months and is gone after a reboot, without an error. (b) A job writes to `/mnt/data`, and the system disk fills up. (c, optional, section 9) GPU-Util is 100%, power is far below the limit, and training is slow.

**4. Code (optional, section 7).** In `sync_lab.py`, add a fifth change: the two halves of the file swapped. Predict what each method sends, then run it.

<details>
<summary>Answers</summary>

**1.** $d = 60 + 5 = 65$ s, so $B \times d = 260$ s, which is more than 60. It never gives up. Any interval above 260 s works, for example 600 s.

**2.** $b = 3 \times 2 + 2 \times 0 + 1 \times 1 = 7$. Rolling: $a' = 3 - 2 + 4 = 5$, and $b' = 7 - 3 \times 2 + 5 = 6$. Directly on 0, 1, 4: $a = 5$ and $b = 0 + 2 + 4 = 6$.

**3.** (a) Started, never enabled. (b) The disk is not mounted, and the directory is on the system disk. Mount it, move the files, and add `RequiresMountsFor`. (c, optional, section 9) The GPU is always busy, but with small work. Try larger batches, and measure samples per second.

**4.** The swap point is at a block border (128 of 256 blocks). Fixed: block $n$ meets a different block everywhere, so everything is sent. Rolling: every block is found at its new place, so no new data is sent.
</details>

## Check yourself

<details>
<summary>Why does a run in tmux survive a lost connection, but not a reboot?</summary>

The terminal inside tmux belongs to a process on the server, so no SIGHUP comes when you disconnect. A reboot ends that process too, and nobody starts it again.
</details>

<details>
<summary>(Optional part.) Why does rsync use a weak checksum and a strong one?</summary>

The weak one can be moved by one byte for almost no cost, so it can test every position. It can be wrong, so the strong one confirms each match.
</details>

## Summary

- A lost connection sends SIGHUP. tmux protects against that, systemd also against crashes and reboots, and only saved state lets the work continue.
- systemd gives up only if burst times delay fits inside the interval. Calculate it.
- Reach private tools through an SSH tunnel, not through an open port.
- Bits are not bytes. Calculate a copy before you start it. rsync finds moved blocks with a checksum that rolls.
- Prove that a disk is empty before `mkfs`. Use the UUID and `nofail`, and test before the reboot.
- High GPU-Util does not mean that the GPU works hard.

**Next: [9.4 Networks](04-networks.md).** The service runs and answers on the server itself, but from outside there is only silence. We find out which of four layers is to blame.

## Further reading

- [systemd.service(5)](https://man7.org/linux/man-pages/man5/systemd.service.5.html). The table of exit causes under `Restart=` is worth a look.
- [The rsync algorithm](https://rsync.samba.org/tech_report/tech_report.html), by Andrew Tridgell and Paul Mackerras.
- [ssh_config(5)](https://man7.org/linux/man-pages/man5/ssh_config.5.html).

The linked pages were checked on 23 December 2026.
