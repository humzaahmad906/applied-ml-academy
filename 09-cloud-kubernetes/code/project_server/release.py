"""Release a digest on one server, and go back. Not run against a real server yet: only the pure functions were checked.

    python release.py render ~/.ssh/id_ed25519.pub    write server.filled.yaml
    export SERVER=ubuntu@ADDRESS
    python release.py deploy localhost:5001/model-service@sha256:...
    python release.py back      deploy the release before this one
    python release.py status    what should run, what runs, and the last line of releases.txt
    python release.py same      20 rows: server against laptop (needs numpy)

It runs on the laptop, and uses ssh. MODEL is the path of the model file on
the laptop. Without it, the script takes the one that Project 1 trained.
"""

import json
import os
import re
import shlex
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
RELEASES = HERE / "releases.txt"
MODEL = Path(
    os.environ.get("MODEL", Path.home() / "clean-copy/09-cloud-kubernetes/code/project_image/model/model.json")
)
DIGEST = re.compile(r"[\w.:/-]+@sha256:[0-9a-f]{64}")
READY_SECONDS = 30
FREE_MB = 1000
TOLERANCE = 1e-9
SSH_OPTIONS = ["-o", "BatchMode=yes", "-o", "ConnectTimeout=5"]


# Pure functions


def fill(template, key, proxy):
    """Put the public key and the nginx file into server.yaml. A JSON text is also valid YAML."""
    if "PRIVATE KEY" in key or not key.startswith(("ssh-", "ecdsa-", "sk-")):
        raise ValueError("this is not a public key: take the file that ends in .pub")
    return template.replace("- PUBLIC_KEY", f"- {json.dumps(key.strip())}").replace(
        "content: PROXY_CONF", f"content: {json.dumps(proxy)}"
    )


def before(releases):
    """The newest release that differs from the last one, or None."""
    return next((image for image in reversed(releases) if image != releases[-1]), None)


# The server


def server():
    if "@" not in os.environ.get("SERVER", ""):
        sys.exit("set SERVER first, for example: export SERVER=ubuntu@192.0.2.10")
    return os.environ["SERVER"]


def remote(command, text=""):
    """Run one shell command on the server, with `text` as its input. Return what it printed."""
    result = subprocess.run(["ssh", *SSH_OPTIONS, server(), command], input=text, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"on the server: {command}\n{result.stderr.strip()}")
    return result.stdout.strip()


def request(path, body=None, timeout=5):
    """Ask through port 80. Return (status, answer). Status 0: no HTTP answer at all."""
    data = None if body is None else json.dumps(body).encode()
    url = f"http://{server().split('@')[1]}{path}"
    call = urllib.request.Request(url, data, {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(call, timeout=timeout) as response:
            return response.status, json.load(response)
    except urllib.error.HTTPError as error:
        return error.code, None
    except (OSError, ValueError):
        return 0, None


def free_mb():
    return int(remote("df --output=avail -m / | tail -n 1"))


def read_releases():
    return RELEASES.read_text().split() if RELEASES.exists() else []


def status():
    """Three places that must name the same digest."""
    running = remote("sudo docker ps --filter name=app-model --format '{{.ID}}'")
    return {
        "should run": remote("sed -n 's/^IMAGE=//p' /srv/app/.env"),
        "runs": remote(f"sudo docker inspect --format '{{{{.Config.Image}}}}' {running}") if running else "nothing",
        "last release": (read_releases() or ["none"])[-1],
    }


def largest_difference():
    """Send 20 rows to the server and compute them here too. Return the largest difference."""
    sys.path.insert(0, str(HERE.parent / "model_service"))
    import numpy as np

    from model import FEATURES, load, predict

    model = load(str(MODEL))
    # Rows near the mean of the training data, so that the answers are not all 0 or 1.
    noise = np.random.default_rng(12).normal(size=(20, FEATURES))
    rows = (np.array(model["mean"]) + noise * np.array(model["scale"])).tolist()
    code, answer = request("/predict", {"rows": rows})
    if code != 200:
        raise RuntimeError(f"/predict answered with status {code}")
    return max(abs(a - b) for a, b in zip(answer["predictions"], predict(model, rows), strict=True))


# Release


def start(image):
    """Write the digest, start it, and wait until it is ready and right."""
    remote(f"echo IMAGE={shlex.quote(image)} > /srv/app/.env && cd /srv/app && sudo docker compose up -d")
    end = time.monotonic() + READY_SECONDS
    while request("/ready", timeout=2)[0] != 200:
        if time.monotonic() > end:
            raise RuntimeError(f"not ready after {READY_SECONDS} seconds")
        time.sleep(0.5)
    difference = largest_difference()
    if difference > TOLERANCE:
        raise RuntimeError(f"wrong answers: the largest difference is {difference}")


def deploy(image):
    if not DIGEST.fullmatch(image):
        sys.exit("give the full name with its digest: localhost:5001/model-service@sha256:...")
    if free_mb() < FREE_MB:
        sys.exit(f"stopped before any change: less than {FREE_MB} MB free on the server")
    # Pull first, while the old version still answers. An image that is there needs no tunnel.
    name = shlex.quote(image)
    remote(f"sudo docker image inspect {name} > /dev/null 2>&1 || sudo docker pull --quiet {name}")
    remote("cat > /srv/app/compose.yaml", (HERE / "compose.yaml").read_text())

    old = read_releases()
    try:
        start(image)
    except RuntimeError as error:
        if not old or old[-1] == image:
            sys.exit(f"failed, and there is no other version to go back to.\n{error}")
        start(old[-1])
        sys.exit(f"failed, and went back to {old[-1]}\n{error}")
    if old[-1:] != [image]:
        with RELEASES.open("a") as file:
            file.write(image + "\n")
    return f"runs: {image}"


def back():
    image = before(read_releases())
    if image is None:
        sys.exit("releases.txt has no earlier version")
    return deploy(image)


def main(arguments):
    match arguments:
        case ["render", key_file]:
            text = fill(
                (HERE / "server.yaml").read_text(),
                Path(key_file).expanduser().read_text(),
                (HERE / "proxy.conf").read_text(),
            )
            (HERE / "server.filled.yaml").write_text(text)
            return "wrote server.filled.yaml"
        case ["deploy", image]:
            return deploy(image)
        case ["back"]:
            return back()
        case ["status"]:
            return "\n".join(f"{name:13} {value}" for name, value in status().items())
        case ["same"]:
            return f"largest difference in 20 rows: {largest_difference()}"
        case _:
            sys.exit("usage: python release.py render KEYFILE | deploy IMAGE | back | status | same")


if __name__ == "__main__":
    try:
        sys.stdout.write(main(sys.argv[1:]) + "\n")
    except RuntimeError as problem:
        sys.exit(str(problem))
