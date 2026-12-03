# Homework: Module 24, Cloud & Linux Fundamentals

One block per lesson. Read the lesson first, then do the task.

## 01. Linux Essentials

Lesson: [01-linux-essentials.md](01-linux-essentials.md)

Open a Linux shell (a cloud VM, a container, or a virtual machine on your own computer all work). Then:

1. Run `pwd` to confirm where you are, then `cd ~` to go home.
2. Create a workspace: `mkdir practice && cd practice`.
3. Make a file with some text: `echo "hello linux" > greeting.txt`, then read it back with `cat greeting.txt`.
4. Copy it (`cp greeting.txt copy.txt`), list the directory with `ls -la`, then delete the copy with `rm copy.txt`.
5. Search for your text across the folder: `grep -r "hello" .`

If every step behaved the way you expected, you have the core Linux workflow down.

## 02. Users, Permissions, and Processes

Lesson: [02-users-permissions-processes.md](02-users-permissions-processes.md)

On a Linux shell:

1. Run `whoami` and `id` to see who you are and which groups you belong to.
2. Create a script: `echo 'echo hello' > run.sh`. Try `./run.sh` — it will likely fail because the file isn't executable.
3. Fix it with `chmod +x run.sh`, then run `./run.sh` again. Check the new permissions with `ls -l run.sh`.
4. Open `top`, watch it for a few seconds, and identify the process using the most CPU. Press `q` to exit.
5. In one terminal, start a long-running command like `sleep 300`. In another, find its PID with `ps aux | grep sleep` and stop it with `kill <PID>`.

If you can create a file, adjust its permissions, and start and stop a process on demand, you've got the essentials.

## 03. Compute: Virtual Machines

Lesson: [03-compute-vms.md](03-compute-vms.md)

You don't need to spend real money to think this through. Pick a small project you'd like to run in the cloud — say, a personal website, or a script that processes a batch of images.

1. Write down what it needs: roughly how many CPUs, how much memory, and whether it needs a GPU.
2. Match it to an instance family (general, compute, memory, or accelerated) and justify the choice in one sentence.
3. Decide on a pricing model. Would on-demand, reserved, or spot fit best, and why?
4. If your provider offers a free tier, launch the smallest eligible Linux VM, connect to it with `ssh`, run `htop` to inspect its resources, then **stop or terminate it** so you're not billed.

Being able to reason from "what my job needs" to "which machine to rent" is the whole skill.

## 03b. Remote Work, Services, and GPU Basics

Lesson: [03b-remote-work-and-services.md](03b-remote-work-and-services.md)

Using a Linux VM (a cheap CPU instance is fine for everything except the GPU step):

1. Generate an `ed25519` key on your laptop, add it to the VM, and set up an `~/.ssh/config` alias so you can connect with a single short word.
2. `rsync` a folder from your laptop to the VM, then add one file locally and rsync again — confirm it only transfers the new file.
3. Start a `tmux` session, run a long command like `sleep 600` inside it, detach, disconnect your SSH session entirely, reconnect, and reattach to find it still running.
4. Write a `cron` line that appends the date to a log file every minute. Watch the log grow, then remove the line.
5. If you have a GPU instance, run `watch -n1 nvidia-smi` in one pane while a small training script runs in another, and watch GPU-Util and memory move.

These are the moves you'll repeat every single day on a remote machine — worth getting into your fingers now.

## 04. Storage and Object Stores

Lesson: [04-storage-and-object-stores.md](04-storage-and-object-stores.md)

Reason through the storage for a small photo-sharing app:

1. The app runs on a VM and needs a disk to boot from and to hold its program files. Which storage type, and why?
2. Users upload millions of photos that must be stored cheaply and served to browsers worldwide. Which storage type?
3. Some photos are viewed constantly (recent uploads); others are years old and rarely opened. How would storage classes help, and which would you assign to each?
4. If you have access to a cloud account with a free tier, create a bucket, upload a file with the provider's copy command, list the bucket to confirm it's there, then download it back and delete it.

If you can defend each choice in one sentence, you understand cloud storage.

## 05. Networking Basics

Lesson: [05-networking-basics.md](05-networking-basics.md)

From any Linux machine with internet access:

1. Look up an address: run `dig example.com +short` (or `nslookup example.com`) and note the IP it returns.
2. See who's listening locally: run `ss -tlnp` and identify at least one service and the port it's on.
3. Make a real request: `curl -I https://example.com` — the `-I` shows just the response headers, confirming a successful connection on port 443.
4. Reason through a scenario: you launch a web server on a cloud VM but visitors get a timeout. List three networking causes to check, in order, and how you'd rule each one out.

If you can trace a connection from name to IP to port to firewall rule, networking will stop feeling like a black box.

## 06. IAM and Security

Lesson: [06-iam-and-security.md](06-iam-and-security.md)

You don't need to configure a live account to practice the thinking:

1. Pick a small system — say, a web app that reads user photos from a bucket and writes records to a database. List every distinct identity involved (the app, the deploy process, you as an admin).
2. For each identity, write the *minimum* set of permissions it needs in one line. Notice how narrow they can be.
3. Find one secret in that system (a database password) and describe where it should live — and three places it should *never* live.
4. If you have a cloud account, check whether MFA is enabled on your root/owner login. If it isn't, enabling it is the highest-value five minutes you'll spend all week.

If you can describe a system as a set of narrow identities and well-guarded secrets, you're thinking about security the right way.

## 07. Cost and Trade-offs

Lesson: [07-cost-and-tradeoffs.md](07-cost-and-tradeoffs.md)

Design the cheapest sensible setup for a small project — say, a personal blog with occasional traffic spikes and a modest database:

1. For each piece (web serving, database, file/image storage), decide between on-demand, reserved, serverless, or managed, and justify it in one sentence.
2. Identify the one resource most likely to cause a surprise bill if you forget about it, and name the specific habit that would catch it.
3. If you have a cloud account, set a monthly budget alert right now — pick a low threshold. It takes a few minutes and is the best insurance against a runaway bill.
4. Open the provider's pricing calculator and estimate your design's monthly cost. Then try halving the biggest line item by changing one decision, and see how much you save.

If you can turn a project description into a cost-aware set of choices — and you've set an alert to catch your own mistakes — you're ready to use the cloud responsibly.
