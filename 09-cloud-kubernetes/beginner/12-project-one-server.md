# 9.12 Project 2: One Service on One Server

The clinic from lesson 9.1 writes again: "The model is good. Please put it on one server for us, reachable at port 80. A colleague must be able to repair it at night, so we need a page of instructions. And next month there will be a new version."

You build the server from a file, release a version, go back, let a script break something, and repair it with your own runbook. Then you delete the server and build it again.

**You need:** lessons 9.2 to 9.11, Multipass (lesson [9.2](02-linux-on-a-server.md)), an SSH key, and three things from [Project 1](08-project-model-image.md): the image, the registry and `model/model.json`. **Time:** one to two days. **Cost:** none. An optional part on a rented machine costs money.

**What was tested and what was not.** The pure functions were checked on toy input, and a release and a way back were played against a pretend server. **No virtual machine was started, no container ran, and no fault was planted on a real server.** The files were written from the documentation, so expect to repair something.

> **No virtual machine possible?** Any Linux computer that may be wiped will do: run the steps of `server.yaml` there by hand. Without one, do parts 1, 5 and 6 with the `compose.yaml` of Project 1 on your laptop. Change `IMAGE` by hand, and watch `http://127.0.0.1:8080`. Read the rest. Say in your report that the restart and the rebuild are not shown.

## The task

![A request passes the firewall and nginx and reaches the container. Image and model come from the laptop through SSH](../images/one-server.svg)

**nginx** is a web server. It takes port 80 and passes each request to the container. The files are in [`code/project_server/`](../code/project_server/):

| File | Job |
|---|---|
| `server.yaml` | describes the machine |
| `proxy.conf` | tells nginx where to send requests |
| `compose.yaml` | describes the container |
| `release.py` | brings a new version, and goes back |
| `watch.py` | sends requests and finds the gap |
| `drill.py` | breaks one thing, and checks your repair |
| `runbook.md` | the empty form |

The Python scripts run on your laptop.

## The pass mark

| Check | Bar |
|---|---|
| Way in | port 80 answers from your laptop, ports 8080 and 5001 do not |
| Same answers | 20 rows agree with your laptop within $10^{-9}$ |
| Which version | the digest that runs is the last line of `releases.txt` |
| Release | one command brings a new digest, one brings the old one back, and you know the gap in seconds |
| Restart | after `sudo reboot` it answers without you |
| Drill | two planted faults, found and repaired with your runbook, with the minutes |
| Built again | you delete the server, and all checks pass again from files and runbook alone |

`python drill.py check` tests the first three, and what a hurried repair forgets.

## Part 1: Draw first

Take the eight places of lesson [9.1](01-the-job.md). For each, write down **which file decides it** and **which command checks it** on this server. Look into the files, and compare only then.

<details>
<summary>One possible table</summary>

| Place | Decided by | Check |
|---|---|---|
| 1 name | nothing yet, the clinic uses the address | `multipass info shop` |
| 2 route | Multipass | `ssh ubuntu@ADDRESS true` |
| 3 firewall | `server.yaml` | `sudo ufw status` |
| 4 port | `proxy.conf` (80), `compose.yaml` (8080) | `sudo ss -tlnp` |
| 5 program | `server.yaml` (nginx), `compose.yaml` and `.env` (container) | `systemctl status nginx`, `sudo docker ps -a` |
| 6 model | the container | `curl -i http://ADDRESS/ready` |
| 7 data | mode and owner of `/srv/model/model.json` | `namei -l /srv/model/model.json` |
| 8 answer | the digest and the model file | `python release.py same` |
</details>

There are two programs here, so places 4 and 5 appear twice: once for nginx, once for the container. One request tells you which half is broken:

| `curl -i --connect-timeout 5 http://ADDRESS/ready` | What it means |
|---|---|
| timeout | nothing came back: places 1 to 3 |
| refused | the machine answers, but nobody listens on port 80 |
| 502 | nginx works, and got no answer from the container |
| 503 | the container works, and has no model |
| 200 | places 1 to 7 are fine for this request. Ask about place 8 |

Keep this table for your runbook.

## Part 2: A machine from a file

**cloud-init** is a program inside most cloud images. At the first start of a machine it reads a file and sets the machine up. `server.yaml` is such a file. This is its middle part:

```yaml
packages: [docker.io, docker-compose-v2, nginx, ufw]
runcmd:
  - install -d -o ubuntu -g ubuntu -m 755 /srv/app /srv/model
  - ufw allow 22/tcp
  - ufw allow 80/tcp
  - ufw --force enable
```

(Shortened.) `install -d` makes the two folders and gives them to the user `ubuntu`. Port 22 is allowed **before** the firewall is switched on. In the other order you could lock yourself out.

The file also writes `/etc/course-lab`. `drill.py` refuses every server without this marker.

Your **public** key and the nginx file are still missing. `render` fills them in:

```bash
cd code/project_server
python release.py render ~/.ssh/id_ed25519.pub
multipass launch 24.04 --name shop --cpus 2 --memory 2G --disk 10G \
  --timeout 900 --cloud-init server.filled.yaml
multipass exec shop -- cloud-init status --wait
multipass info shop
```

The third command waits until cloud-init has finished. If it reports an error, read `/var/log/cloud-init-output.log` on the server. The last one shows the address. Put it in place of `ADDRESS`, and log in once by hand, because SSH asks about the server's key:

```bash
export SERVER=ubuntu@ADDRESS
ssh $SERVER sudo ufw status
```

**Compare with Terraform** (lesson [9.11](11-infrastructure-as-code.md)). Commands in `runcmd` run [once per machine](https://docs.cloud-init.io/en/latest/reference/modules.html). If you change `server.yaml` later, nothing happens to a server that exists. If somebody changes the server by hand, cloud-init does not notice. To bring in a change, you build a new machine.

## Part 3: Bring the image and the model

The image is in the registry on your laptop, at `localhost:5001`. For the server, `localhost` is the server itself. A tunnel makes the same name work there. Open a second terminal and leave it running:

```bash
docker start registry
ssh -N -o ExitOnForwardFailure=yes -R 5001:127.0.0.1:5001 ubuntu@ADDRESS
```

In lesson [9.3](03-remote-work.md), `-L` brought a port of the server to you. `-R` is the other direction: the server listens on its own port 5001 and sends everything to `127.0.0.1:5001` **as seen from the laptop**. It listens on the [loopback address only](https://man.openbsd.org/ssh.1), so nobody else can use it.

Building again on the server would give another digest, which nobody has tested. Through the tunnel, the server gets **the digest that passed your tests**.

If the registry is gone, repeat steps 1 to 3 of Project 1. If the tunnel does not work, do step 1 of Project 1 on the server, registry included, and report that this digest was not tested.

> **One warning.** Docker accepts plain HTTP here because the address is in 127.0.0.0/8. Its [documentation](https://docs.docker.com/reference/cli/dockerd/) advises against relying on this, because it may change. A team uses a registry with TLS and a login.

Now the model file:

```bash
MODEL=~/clean-copy/09-cloud-kubernetes/code/project_image/model/model.json
rsync -a $MODEL $SERVER:/srv/model/
ssh $SERVER namei -l /srv/model/model.json
```

Read the last answer as in lesson 9.2, for user 10001, who runs the program in the container. That user is "other" everywhere on this path. So every folder needs `x` for others, and the file needs `r`.

If your model is somewhere else, `export MODEL=...` tells `release.py` where.

## Part 4: Start it, and look into a trap

Take the full name with the digest from your report of Project 1:

```bash
export IMAGE=localhost:5001/model-service@sha256:...
python release.py deploy $IMAGE
curl -i http://ADDRESS/ready
python drill.py check
```

`compose.yaml` is close to the one of Project 1. Three things are new:

- **`restart: unless-stopped`** starts the container again after a crash and after a reboot, but [not if you stopped it yourself](https://docs.docker.com/engine/containers/start-containers-automatically/).
- **A limit for the log.** Without one, the log of a container grows until the disk is full.
- **`"${PUBLISH:-127.0.0.1}:8080:8080"`**: only programs on the server reach port 8080, unless you set `PUBLISH`.

**The trap.** Our firewall allows ports 22 and 80, so 8080 seems closed in any case. Try it. On the server:

```bash
cd /srv/app
sudo PUBLISH=0.0.0.0 docker compose up -d
sudo ufw status
```

Now run `curl --connect-timeout 5 http://ADDRESS:8080/ready` on the laptop. The firewall has no rule for 8080. Still, by the documentation the request should be answered: Docker redirects the traffic [before ufw sees it](https://docs.docker.com/engine/network/packet-filtering-firewalls/). If it is not, find out why.

Go back with `sudo docker compose up -d`, and test again from the laptop. The lesson: **ask from outside**. A list of firewall rules is not a test.

Last, the restart: `ssh $SERVER sudo reboot`, wait a minute, then `python drill.py check`. The reboot also ends the tunnel, so open it again.

## Part 5: Release, and go back

This is the order in `deploy`:

1. Is there enough space on the disk? If not, stop before any change.
2. **Pull** the new image, while the old version still answers.
3. Write the digest into `/srv/app/.env` and start the container.
4. Wait until `/ready` says 200, at most 30 seconds.
5. Send 20 rows, and compare with the laptop.
6. Only now write the digest into `releases.txt`, on the laptop.

If step 3, 4 or 5 fails, it starts the old digest again.

**Predict the gap.** There is only one container, so nobody answers between the stop of the old one and the moment when the new one is ready. Suppose that this takes 6 seconds, at 10 requests a second:

$$
6 \times 10 = 60 \text{ failed requests}
$$

Take the start time from your report of Project 1 as your own prediction. The drain of 3 seconds adds nothing to the gap: in that time the old container still answers.

**A second version.** A label changes the image, and therefore the digest, but not the program:

```bash
docker build --label release=1.1.0 -t localhost:5001/model-service:1.1.0 \
  ~/clean-copy/09-cloud-kubernetes/code/model_service
docker push localhost:5001/model-service:1.1.0
docker image inspect --format '{{index .RepoDigests 0}}' localhost:5001/model-service:1.1.0
```

> Run it yourself: `python watch.py http://ADDRESS --rate 10 --seconds 60`, and in another terminal `python release.py deploy` with the new name

- **One gap, near your prediction:** write it down.
- **Much longer:** the first start after a pull reads everything from disk.
- **No gap at all:** check with `python release.py status` that the digest really changed.

Then watch again, and run `python release.py back`. It needs no tunnel, because the old image is still on the server.

**A broken version.** Make an image that ends at once, push it, and deploy its digest while you watch:

```bash
printf 'FROM localhost:5001/model-service:1.1.0\nCMD ["python", "-c", "raise SystemExit(1)"]\n' \
  | docker build -t localhost:5001/model-service:broken -
docker push localhost:5001/model-service:broken
```

Predict first. The script waits its full 30 seconds, and then the old version needs its own 6. That is about 36 seconds, or 360 failed requests. So the automatic way back is not free: its price is the time that you wait before you give up. A shorter wait would throw away a good but slow start.

**Decide.** Is your measured gap fine for the clinic at 7 in the morning? Write one sentence, with the number.

## Part 6: Write the runbook

Copy `runbook.md` and fill in its four pages, each with the six fields of lesson 9.1:

1. The service does not answer.
2. The disk is full.
3. Go back to the last version.
4. Build the server again.

Write **before** the drill, for somebody who has never seen this server.

- **Page 1** starts with the table of part 1. For each line, name the next command and the repair.
- **Page 2** needs `df -h /` and `sudo du -xh --max-depth=3 / | sort -h | tail`. Say what may be deleted. `docker image prune -a` also removes the image that you need to go back.
- **Page 3** says: run `back` **once**. A second `back` returns to the version that you just left.
- **Page 4** lists every command from an empty laptop folder to a passed check.

Before any restart, save the last messages: `sudo docker compose logs --tail 50 > ~/last-messages.txt` in `/srv/app`.

## Part 7: The drill

`drill.py` knows six faults. Do not read them first. Choose a seed, any number, or let a friend choose:

```bash
python drill.py plant --seed 1
```

It prints what people report, and the clock starts. Now use **only your runbook**. When you think that it works:

```bash
python drill.py check
python drill.py answer
```

`check` names what is still wrong, or the minutes since the fault. It also finds repairs that make new trouble, such as a firewall that is switched off or a model file that everybody may change.

Then improve the page that did not help you, and do it again with another seed. If it is the same fault, take the next number. Better still, let a friend follow your runbook while you stay silent. Each question that they ask is a missing line.

## Part 8: Delete it and build it again

Now test your files:

```bash
multipass delete shop
```

If `multipass list` still shows `shop` as deleted, you have an older version. Then also run `multipass purge`, or the name stays taken.

Start a clock. Follow page 4 and nothing else. The bar is a passing `python drill.py check`, for the digest in the last line of `releases.txt`.

Write down each thing that you had to remember and that was in no file. One candidate: if the new machine gets the old address, SSH warns about a changed key. This time you know why, so remove the old entry with `ssh-keygen -R ADDRESS`.

## The report

| | |
|---|---|
| Digest that runs, and SHA-256 of `model.json` | fill in |
| `drill.py check` after the first build, the reboot and the rebuild | fill in |
| Gap of a release: predicted, measured, failed requests | fill in |
| Gap of the broken release: predicted, measured | fill in |
| First drill: seed, fault, minutes, page that you improved | fill in |
| Second drill: the same | fill in |
| Minutes to build the server again | fill in |
| What was in no file | fill in |

## Optional: the same file on a rented machine

> **What this can cost:** with the machine, address and disks of lesson [9.9](09-renting-machines.md), \$12.53 if you forget it for 30 days (prices of 23 December 2026). Cents for an afternoon. Set the budget of that lesson first.

The three clouds take `server.filled.yaml` as it is, for an Ubuntu 24.04 image:

| Cloud | How to hand it over |
|---|---|
| AWS | [`--user-data file://server.filled.yaml`](https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/user-data.html) |
| Azure | [`--custom-data server.filled.yaml`](https://learn.microsoft.com/en-us/azure/virtual-machines/linux/using-cloud-init), with `--admin-username ubuntu` |
| Google Cloud | the metadata key [`user-data`](https://docs.cloud-init.io/en/latest/reference/datasources/gce.html), only with images that contain cloud-init |

On AWS, use the commands of lesson 9.9 with three changes:

- Leave out the line `--block-device-mappings`. You need no second disk.
- Add the `--user-data` line, and take Canonical's [Ubuntu image](https://ubuntu.com/aws/docs/aws-how-to/instances/find-ubuntu-images): `--image-id resolve:ssm:/aws/service/canonical/ubuntu/server/24.04/stable/current/amd64/hvm/ebs-gp3/ami-id`.
- Open ports 22 and 80, for your own address only. Do it once for each port: `aws ec2 authorize-security-group-ingress --group-id "$SG" --protocol tcp --port 22 --cidr YOUR_ADDRESS/32`.

Two traps. **There are two firewalls now:** the security group of the cloud stands in front of ufw, and a timeout can come from either. **The processor must fit:** an image that was built on an Apple laptop is for Arm, and `t3.micro` is x86. Take an Arm machine with an `arm64` image, or build and test for `linux/amd64`, as Project 1 explains.

At the end, terminate the machine as in step 4 of lesson 9.9, then run its part "Delete everything". All three lists must be empty.

## Where it breaks

- **The tunnel ends when the laptop sleeps.** The running service does not notice, but the next pull fails.
- **A restart policy can bring a crashing container back for ever.** It hides crashes and does not repair them. Read the log.
- **`releases.txt` is only a file on one laptop.** Somebody can edit it by hand. A team keeps such a list in git.
- **`back` changes the digest and nothing else.** Git has the old `compose.yaml`. Who has the old model?
- **The runbook was written after the repair, from memory.** Then it holds what you believe you did.

## Go further

1. **No gap.** Run two containers on ports 8080 and 8082, list both in an `upstream` block of nginx, and replace one after the other. What must nginx do when one of them refuses?
2. **A seventh fault.** Copy another trained model over `model.json` and restart. Which check notices it?

<details>
<summary>Answers</summary>

1. It must try the other one. By default, nginx passes a request on [after an error or a timeout](https://nginx.org/en/docs/http/ngx_http_proxy_module.html). A POST that was already sent is not repeated, unless you allow it with `non_idempotent`. Here that would be safe, because a prediction changes nothing. Wait for `/ready` of the first new container before you touch the second.
2. Only `python release.py same`, which `drill.py check` also uses. `/ready` says 200, and every request gets an answer. This is place 8.
</details>

## Clean up

```bash
multipass delete shop
multipass list
rm server.filled.yaml
```

The list must no longer show `shop` (older versions need `multipass purge`). Stop the tunnel with Ctrl+C. If you go on to Project 3, keep the registry, the image and the model. If not, run the other lines of the clean-up of [Project 1](08-project-model-image.md#clean-up). `docker image ls` shows the images `1.1.0` and `broken`, which you can remove too.

## Check yourself

<details>
<summary>Why do we publish the container on 127.0.0.1, although there is a firewall?</summary>

Docker's published ports go around ufw. On 127.0.0.1 the port does not exist for the outside, whatever the firewall says.
</details>

<details>
<summary>Why does the script pull before it stops the old container?</summary>

A pull can take minutes or fail. While it runs, the old version answers. If it fails, nothing has changed.
</details>

<details>
<summary>You change <code>runcmd</code> in <code>server.yaml</code> and restart the server. What happens?</summary>

Nothing new. cloud-init runs these commands once, at the first start. Build a new machine to test the change.
</details>

<details>
<summary>Which of the eight places does the drill never break?</summary>

Name, route and answer (1, 2 and 8). A wrong answer is the most dangerous of them, because nobody calls.
</details>

## Summary

- Describe the machine in a file. Only a rebuild proves that the file is complete.
- Ship the tested digest, and write down each release that worked.
- Pull first, then change, then test. With one container there is a gap, and you can calculate it.
- Test from outside. A firewall rule and a published port are two different things.
- A runbook is worth something when somebody has followed it.

**Next: [9.13 Private Networks](../intermediate/13-private-networks.md).** You can now put a model on a server, keep it running, find the usual faults and build the machine again from files. You may stop here, or go on to Intermediate, where the server moves into a private network and the disk is no longer enough.

## Further reading

- [cloud-init: examples](https://docs.cloud-init.io/en/latest/reference/examples.html). Users, files, packages and commands, each in a few lines.
- [Multipass: launch](https://canonical.com/multipass/docs/latest/reference/command-line-interface/launch/).

The linked pages were checked on 24 December 2026.
