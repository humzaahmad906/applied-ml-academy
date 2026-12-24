# 9.8 Project 1: Ship One Model as an Image

"It works on my machine" has a modern version: "it works in my container". The image was built on a laptop from a folder with three files that nobody committed. It was tested as `model-service:latest`. Then somebody else built `latest` again, and the server started that one. Now the server runs something that nobody tested.

In this project you ship the service from lesson 9.7 so that this cannot happen. You build it from a clean copy of the code, test the finished image and not the source, and start it by a name that can never point to anything else.

**You need:** lessons 9.5 to 9.7, Docker with Compose, and Python with `numpy` and `pytest` on your own machine (tests: lesson [1.19](../../01-python-software-engineering/beginner/19-tests.md)). **Time:** about half a day. **Cost:** none. Everything runs on your computer, without a cloud account.

The code is in [`code/project_image/`](../code/project_image/). `ship.py` trains and measures, `test_image.py` holds the tests, and `compose.yaml` runs the result. **None of it has been run on a real image yet.** The logic of some tests was checked with a toy process in place of Docker. So the report at the end is a blank form.

## The task

**In:** the folder `code/model_service/`, as it is in git.

**Out:** three things.

1. An image in a registry, known by its **digest**.
2. A model file that this image trained, kept *outside* the image.
3. A one-page report with the tests, the size, the start time and the accuracy.

## The pass mark

Write it down before you build. Every line must hold for the same digest, built from a clean clone:

| Check | Why it is here |
|---|---|
| The name contains a digest | a tag can move |
| It does not run as root | a break-in starts with fewer rights |
| No model inside the image | code and model are changed separately |
| It starts without a network | no hidden download at start |
| `/live` answers before the model is there, `/ready` only after | no traffic for an empty service |
| The same predictions as `model.predict` on your machine | packaging must not change an answer |
| Wrong input gets 422, and the service stays ready | a bad request must not hurt the next one |
| A stop finishes the running request | deploys without lost requests |
| `batch.py` gives the same answers as `/predict` | one image for both jobs |

There is no partial pass. Each line is a promise, and it is either kept or not.

Notice what is missing: a minimum accuracy. Packaging does not make a model good. The report still asks for the accuracy next to the baseline, so that nobody ships a model without looking.

## Step 1: Build from a clean copy

Your working folder contains more than git knows about. A build there can succeed because of a file that nobody else has. So clone your own repository into a new folder and build from that:

```bash
git clone "$(git rev-parse --show-toplevel)" ~/clean-copy
cd ~/clean-copy/09-cloud-kubernetes/code/model_service
```

Start a small registry on your own machine. We use port 5001, because other programs often take 5000. Docker allows [plain HTTP for registries on 127.0.0.0/8](https://docs.docker.com/reference/cli/dockerd/), so no certificate is needed here. Anywhere else you need TLS and a login.

```bash
docker run -d --name registry -p 127.0.0.1:5001:5000 registry:3
docker build --pull --no-cache -t localhost:5001/model-service:1.0.0 .
docker push localhost:5001/model-service:1.0.0
```

`--pull` asks for the current base image, and `--no-cache` runs every step again. For daily work that is wasteful. For a release it shows that the build works without anything left over from last week.

If your server has another processor type than your laptop, for example a Mac with an Arm chip and an x86 server, add `--platform linux/amd64`. Lesson 9.6 explains why. Do it for the image that you test, not in a second build later.

## Step 2: Give it a name that cannot move

A **tag** such as `1.0.0` is a label. Anybody who may push can put it on another image. A **digest** is a SHA-256 hash of the image's manifest, the list that names each layer by its own hash. Change one byte in one layer, and the layer's hash changes, so the manifest changes, so the digest changes.

```bash
export IMAGE=$(docker image inspect --format '{{index .RepoDigests 0}}' localhost:5001/model-service:1.0.0)
echo $IMAGE
```

The name now ends in `@sha256:` and 64 characters. From here on, use only `$IMAGE`. The `compose.yaml` of this project refuses to start without it:

```yaml
image: ${IMAGE:?set IMAGE to the full name with its digest}
```

**Does the same source give the same digest?** Usually not. File times and the build date go into the image. Try it: build twice with `--no-cache` and compare. This has a consequence that many teams miss. "We tested commit abc" does not mean "we tested this image". If the pipeline builds once for the test and once more for the release, the released image was never tested. **Build once, test that digest, ship that digest.**

The digest also freezes the problems. A security fix in the base image does not reach you until you build again. [Docker's own guide](https://docs.docker.com/build/building/best-practices/) names this as the price of pinning. So plan to rebuild on a schedule, and let the tests decide whether the new digest may go out.

The same thinking applies to the line `FROM python:3.13-slim-trixie` in our Dockerfile. It is a tag, so two builds in different weeks can start from different bases. If you want builds that you can repeat, write the digest of the base image there too:

```bash
docker buildx imagetools inspect python:3.13-slim-trixie
```

## Step 3: Train with the image

```bash
cd ../project_image
python ship.py train
```

This starts the same image with another command, `python model.py`. It writes `model/model.json` into the project folder and shows the accuracy, the baseline and the number of epochs.

Three details of that command are worth a look:

- `--network none`: the data comes with scikit-learn, so training needs no network. If it did need one, you would find out here.
- `--user` with your own number: the folder belongs to you, and user 10001 may not write to it on Linux. We change the user for this one job, not the rights of the folder. `chmod 777` would also "work", and would let every program on the machine replace your model.
- We mount the **folder**, not the file. `model.py` writes a temporary file and renames it. A mount of a single file holds on to the old file, so the service would never see the new one.

### Read the accuracy next to its baseline

The data has 569 rows: 357 benign and 212 malignant. Somebody who always says "benign" is right for $357/569 = 62.7\%$ of them, without looking at a single number. That is the floor. On your held-out rows it differs a little, and `train` prints the exact value.

The held-out part has $\lfloor 569/5 \rfloor = 113$ rows. So one row is worth $1/113 = 0.9$ points. As an example, take a model that gets 107 of 113 right. That is 94.7%, and the 95% range (`wilson`, from [lesson 7.5](../../07-llm-applications/beginner/05-build-the-test-first.md)) goes from 88.9% to 97.5%. The range is far above the baseline, so the model learned something. But a second model with 109 right is not proven better. With 113 rows you cannot see such a small difference.

## Step 4: Run the tests

> Run it yourself: `python -m pytest test_image.py -v` (from `code/project_image/`, with `IMAGE` set)

The tests start real containers and speak to them only from outside: HTTP requests, `docker stop`, exit codes. They do not import `app.py`. So they test what you ship, including the Dockerfile, the user, the mounts and the start command.

They do not use your trained model. `write_model` makes one from random numbers with a fixed seed. Then a failure always means "the image is wrong" and never "the training was unlucky".

Four of the tests need a word.

**Without a network.** The container gets `--network none`, so no port can be published. The test asks from inside, with `docker exec`. The classic failure is a program that fetches a model, a tokenizer or a licence at its first start. It works on every test machine and fails in a private network, which is where lesson 9.13 will put it.

**Ready only when loaded.** The test starts the service with an empty folder. `/live` must say 200, `/ready` and `/predict` must say 503. Then the test writes the model, and `/ready` must turn to 200 without a restart. A `/ready` that always says 200 passes every simple test and fails this one.

**The same predictions.** 50 rows go through HTTP and through `predict` on your machine. The numbers travel as JSON text, and the container has its own NumPy. We allow a difference of $10^{-9}$, not zero, because two processors may add the same numbers in another order and round the last digit differently. If the difference is $10^{-3}$, that is no rounding. Look for another column order, a missing scaling step or another model file.

**A stop finishes the request.** The test sets `WAIT_MS=2000`, sends a request, and stops the container half a second later. The remaining 1.5 seconds and the drain of 1 second run at the same time, so the stop should need about 1.5 seconds plus a little overhead. The answer must arrive with 200. The test also demands a stop in under 9 seconds: at 10, Docker would have killed the container. The exit code must be 0 or 143. It is $128 + 15$, where 15 is SIGTERM. A code of 137 is $128 + 9$, which means killed.

### Prove that the tests can fail

A test that has never failed may be testing nothing. Break the image on purpose, one change at a time, in your clean copy. Give each broken image its own tag, so that it does not replace 1.0.0, and set `IMAGE` to its digest.

| Change | The test that should fail |
|---|---|
| delete the `USER` line | user is not root |
| write `CMD python app.py; echo bye` | stop finishes the request |
| make `/ready` always return 200 | ready only when loaded |
| copy a `model.json` into `/model` (allow it in `.dockerignore` too) | no model inside |
| leave out the scaling in `predict`, build, then undo the edit | same predictions, and batch |

The last edit must be undone before the test, because the test compares with the `model.py` on your disk. For each row, write down which tests failed. If the expected one stays green, repair the test before you trust it. If other tests fail as well, ask why. The shell example is a good one: the shell gets the SIGTERM and ignores it, so the stop takes the full 10 seconds and the exit code is 137. But the request may still be answered in time, because the app never heard that it should stop.

## Step 5: Measure

```bash
python ship.py measure
```

This shows the size of the image and five start times.

**Size** comes from `docker image inspect`. Docker can store images in more than one way, and they do not count in the same way. Compare sizes only on one machine with the same settings. To find out where the size comes from, use `docker history $IMAGE`, as in lesson 9.6. Our image holds scikit-learn and SciPy, and only training needs them. A serving image without them would be smaller. The price is a second image, and the risk that training and serving no longer use the same code. Decide, and write one sentence on why.

**Start time** is the time from `docker compose up` until `/ready` says 200. That is what a deploy or an autoscaler has to wait for. The script removes the container before each of the five starts, and it reports the median, the middle value. The image is already on the disk, so this does not include the download. On a new server, add the pull: an image of 400 MB (an example) at 100 Mbit/s needs $400 \times 8 / 100 = 32$ seconds, plus the time to unpack it.

If the first start is much slower than the other four, the disk cache is the likely reason. A new server will feel like the first one, so report that number too.

## Step 6: Start it, and change the model

```bash
docker compose up -d --wait
curl -s http://127.0.0.1:8080/ready
```

Now do the exercise that the mounted model was made for. Train a second version with the same image:

```bash
docker run --rm --network none --user "$(id -u):$(id -g)" -e MODEL_VERSION=v2 \
  -v "$PWD/model:/model" $IMAGE python model.py --epochs 500
```

Send a request to `/predict` and read `version`. It still says `v1`, because the service loads its model once, at the start. Run `docker compose restart` and ask again.

Two versions are now in play, and only one of them is in the digest. The digest names the code. It says nothing about the model. So a complete record of what is running needs both: the image digest **and** the hash of the model file (`shasum -a 256 model/model.json`). A model registry keeps that pair for you, and lesson 10.17 (The registry) builds one.

## Step 7: Write the report

Copy this form and fill it in.

| | |
|---|---|
| Commit that you cloned | fill in |
| Image, with digest | fill in |
| Processor type (`amd64` or `arm64`) | fill in |
| SHA-256 of `model.json` | fill in |
| Tests passed, of how many | fill in |
| Image size | fill in |
| Start time: first, and median of five | fill in |
| Accuracy on the held-out rows | fill in |
| Majority baseline on the same rows | fill in |

**In words**

- Which tests did you see fail when you broke the image? Name any that stayed green.
- The largest layer: what is in it, and do you need it?
- What this report cannot tell you.

For the last point, here are two to start with. The tests ran on one machine, so they say nothing about a server with an older kernel or another processor. And they send one request at a time, so they say nothing about load. Lesson 9.7 had the load test.

## Where it breaks

- **The local digest is gone.** You deleted the image and the registry, and the digest points to nothing. A digest is a name, not a copy. Real registries need a rule that keeps every image that is still in use.
- **Two digests for one image.** An image for two processor types has one digest for the list and one for each type. Use the one that the push showed, and use it everywhere.
- **A test that passes too early.** After `docker compose up`, the port can accept a connection before the app is there. That is why each test waits for a page and never sleeps for a fixed time.
- **Pinned and forgotten.** `requirements.txt` holds exact versions. That makes builds equal, and it makes them old. Rebuild on a schedule, with newer pins, and run the same tests.

## Go further

1. **Two images.** Split `requirements.txt` and build one image for serving and one for training. Which test makes sure that both still give the same predictions?
2. **Run it in CI.** Let your CI system build, push and test on each commit. Where must the digest be written down, so that the deploy step uses exactly that one?
3. **A better failure.** What should the service do if the model file has 29 weights in place of 30? Predict it from `load` and `load_when_possible`, then add a test.

<details>
<summary>Answers</summary>

1. "Same predictions" for the serving image, and the batch test if the training image also scores files. Both compare with `predict` on your machine, so if both pass, they agree with each other.
2. The build step must hand it over as an output, for example in a file that the test and the deploy step read. If the deploy step uses the tag, somebody can move it in between.
3. `load` raises a `ValueError`. The service logs a warning, stays alive and not ready, and tries again each second. A test writes such a file, checks that `/live` is 200 and `/ready` is 503, then writes a good file and waits for 200.
</details>

## Clean up

**Going on to Project 2 or Project 3?** Then run only the first line now. Keep the container `registry`, the image and the folder `~/clean-copy`, which holds `model/model.json`. Run the other lines after the last project that needs them. If your computer was restarted, `docker start registry` brings the registry back.

```bash
docker compose down
docker rm -f -v registry
docker image rm $IMAGE localhost:5001/model-service:1.0.0
rm -rf ~/clean-copy
docker ps -a
```

The last command lists every container that is left. None of them should be from this project. If you built broken images in step 4, `docker image ls` shows them.

## Summary

- Build from a clean clone, so that no private file helps the build.
- A tag can move, a digest cannot. Build once, test that digest, ship that digest.
- Test the image from outside, and break it on purpose to see each test fail.
- Code and model are separate versions. Record both.
- Always write the accuracy next to the baseline.

**Next: [9.9 Renting Machines](09-renting-machines.md).** The image is ready for a machine that is not yours. Before you rent one, you need to know why the cloud may say no.

## Further reading

All pages opened on 2026-12-23.

- [Deploying a registry server](https://distribution.github.io/distribution/about/deploying/), with TLS and logins for a registry that others use.
- [Docker: building best practices](https://docs.docker.com/build/building/best-practices/), the part on pinning base images.
- [`docker buildx imagetools inspect`](https://docs.docker.com/reference/cli/docker/buildx/imagetools/inspect/), for reading digests in a registry.
