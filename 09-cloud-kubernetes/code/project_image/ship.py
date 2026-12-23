"""Train with the shipped image and measure it. Not run on a real image yet.

    export IMAGE=localhost:5001/model-service@sha256:...
    python ship.py train      write model/model.json and show the accuracy
    python ship.py measure    show the image size and five start times

Standard library only. The tests import the helpers from here.
"""

import json
import os
import statistics
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
PORT = 18080


def docker(*args, **settings):
    """Run a docker command in this folder and return what it printed."""
    result = subprocess.run(
        ["docker", *args], cwd=HERE, env={**os.environ, **settings}, capture_output=True, text=True
    )
    if result.returncode != 0:
        raise RuntimeError(f"docker {' '.join(args)}\n{result.stderr}")
    return result.stdout.strip()


def compose(*args, **settings):
    """Use a project name and a port of our own, so a running service stays untouched."""
    return docker("compose", "-p", "image-test", *args, HOST_PORT=str(PORT), **settings)


def request(path, body=None, timeout=10):
    """Return (status, parsed answer). The status is 0 if nobody answered."""
    data = None if body is None else body.encode()
    call = urllib.request.Request(
        f"http://127.0.0.1:{PORT}{path}", data, {"Content-Type": "application/json"}
    )
    try:
        with urllib.request.urlopen(call, timeout=timeout) as response:
            return response.status, json.load(response)
    except urllib.error.HTTPError as error:
        return error.code, None
    except (OSError, ValueError):
        return 0, None


def wait_for(path, status, seconds=30):
    """Ask until the page answers with this status. Return the seconds that it took."""
    start = time.monotonic()
    while time.monotonic() - start < seconds:
        if request(path, timeout=1)[0] == status:
            return time.monotonic() - start
        time.sleep(0.05)
    raise TimeoutError(f"{path} did not answer {status} within {seconds} s")


def train(image):
    folder = HERE / "model"
    folder.mkdir(exist_ok=True)
    # Run as the user who owns the folder, or the container may not write to it.
    owner = f"{os.getuid()}:{os.getgid()}"
    return docker(
        "run", "--rm", "--network", "none", "--user", owner, "-v", f"{folder}:/model", image, "python", "model.py"
    )


def measure(image, repeats=5):
    size = int(docker("image", "inspect", "--format", "{{.Size}}", image))
    starts = []
    for _ in range(repeats):
        compose("down")
        begin = time.monotonic()
        compose("up", "-d")
        wait_for("/ready", 200)
        starts.append(round(time.monotonic() - begin, 2))
    compose("down")
    return {"image_mb": round(size / 1e6), "starts_s": starts, "median_s": statistics.median(starts)}


if __name__ == "__main__":
    commands = {"train": train, "measure": measure}
    if len(sys.argv) != 2 or sys.argv[1] not in commands or "IMAGE" not in os.environ:
        sys.exit("usage: IMAGE=name@sha256:... python ship.py train|measure")
    sys.stdout.write(f"{commands[sys.argv[1]](os.environ['IMAGE'])}\n")
