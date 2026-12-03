# Homework: Course 26, Docker & Containers for ML

One block per lesson. Read the lesson first, then do the task.

## 01. Why Containers

Lesson: [01-why-containers.md](01-why-containers.md)

You do not need Docker installed to do this reflection, but if you have it, run `docker --version` first.

1. Open a terminal and run `python --version` (or `python3 --version`). Write down the exact version.
2. Ask a friend or colleague to run the same command on their machine, or check a cloud instance you have access to. Compare.
3. Now list three libraries your last project used and note which versions you have installed with `pip list`.
4. Ask yourself: if you copied only your code files to another machine, would it run? Write down every piece of the environment that would need to match. That list is exactly what a container will capture for you in the coming lessons.

## 02. Images vs Containers

Lesson: [02-images-vs-containers.md](02-images-vs-containers.md)

With Docker installed and running:

1. Run `docker run hello-world`. Read the message it prints; it explains what just happened under the hood.
2. Run `docker ps`. Notice the container is not listed, because it already exited.
3. Now run `docker ps -a`. There it is, in a stopped state. Note its container ID and its auto-generated name.
4. Run `docker images` and find the `hello-world` image that was downloaded.
5. Clean up: remove the stopped container with `docker rm <name>`, then remove the image with `docker rmi hello-world`. Run `docker ps -a` and `docker images` again to confirm both are gone.

## 03. Dockerfile Basics

Lesson: [03-dockerfile-basics.md](03-dockerfile-basics.md)

1. Make a new folder. Inside it, create a file `app.py` containing a single line: `print("Hello from inside a container")`.
2. Create an empty `requirements.txt` (your app has no dependencies yet, but the file lets you practice the pattern).
3. Create a `Dockerfile` using the complete example above.
4. Build it: `docker build -t hello-app .`. Watch the layers get created.
5. Run it: `docker run hello-app`. You should see your message printed from inside the container.
6. Now change the message in `app.py` and rebuild. Notice that the dependency-install layer is reused from cache and the build is nearly instant.

## 04. Running: Ports and Volumes

Lesson: [04-running-ports-and-volumes.md](04-running-ports-and-volumes.md)

1. Take the `hello-app` image from the previous lesson, or any image that runs a simple web server on a known port.
2. Run it with a port mapping, `docker run -d --name test -p 8080:8000 <image>`, then open `localhost:8080`. Confirm you can reach it.
3. Stop and remove it, then run it again with a different host port like `-p 9000:8000`. Confirm the app is now reachable at the new port, proving the mapping is what controls access.
4. Create a local `data` folder. Run a container with `-v $(pwd)/data:/app/data`, use `docker exec -it <name> bash` to write a file into `/app/data`, then exit and remove the container. Check your local `data` folder; the file is still there.

## 05. Docker Compose

Lesson: [05-docker-compose.md](05-docker-compose.md)

1. Take an app image you built earlier (or the `build: .` pattern with a `Dockerfile`) and write a `docker-compose.yml` with a single `api` service that maps a port.
2. Run `docker compose up -d`, then `docker compose ps` to confirm it is running. Visit the mapped port to check.
3. Add a second service, a database using `image: postgres:16` with the environment variables shown above and a named volume. Add `depends_on: [db]` to your `api`.
4. Run `docker compose up -d` again and confirm both services start with `docker compose ps`.
5. Tear it down with `docker compose down`. Then bring it back up and confirm, via `docker compose logs db`, that the database data persisted thanks to the named volume.

## 06. Packaging an ML Model

Lesson: [06-packaging-an-ml-model.md](06-packaging-an-ml-model.md)

1. Train or grab any tiny scikit-learn model (an iris classifier is perfect) and save it with `joblib.dump(model, "model.joblib")`.
2. Create the `app.py`, `requirements.txt`, and `Dockerfile` shown above in the same folder as your saved model.
3. Build the image: `docker build -t model-server .`.
4. Run it: `docker run -d --name server -p 8000:8000 model-server`.
5. Hit the health check with `curl localhost:8000/health`, then send a real prediction with the POST request above. Confirm you get a prediction back.
6. Bonus: check your image size with `docker images`. Then add a `.dockerignore` and rebuild, and see whether you can shrink it.

## 06b. GPU Containers and Image Size

Lesson: [06b-gpu-containers-and-image-size.md](06b-gpu-containers-and-image-size.md)

1. On a machine with an NVIDIA GPU, confirm the toolkit works: `docker run --rm --gpus all nvidia/cuda:12.8.0-base-ubuntu22.04 nvidia-smi`. You should see your GPU listed.
2. Write a tiny `app.py` (reuse the FastAPI service from lesson 06) whose `/health` endpoint also returns `torch.cuda.is_available()`.
3. Put PyTorch in `requirements.txt`, then build the naive single-stage way and record the image size with `docker images`.
4. Rewrite it as the multi-stage Dockerfile above, rebuild, and compare sizes. Note how much you saved.
5. Run it with `--gpus all` and a mounted weights directory, then `curl localhost:8000/health` and confirm the service reports the GPU is visible.
6. Bonus: add a `.dockerignore` that excludes `*.pt` and `data/`, rebuild, and confirm your weights never enter the image.

## 07. Registries and Sharing

Lesson: [07-registries-and-sharing.md](07-registries-and-sharing.md)

1. Create a free account on a container registry of your choice and run `docker login` against it.
2. Take your `model-server` image from the previous lesson and tag it with your registry's full reference and a version, for example `docker tag model-server <your-registry>/<you>/model-server:v1.0`.
3. Push it with `docker push`. Watch the layers upload.
4. Remove the local image with `docker rmi` to prove it is really gone from your machine.
5. Pull it back with `docker pull`, then `docker run` it and hit the `/health` endpoint. You just round-tripped your model through a registry, exactly as a deployment would.
