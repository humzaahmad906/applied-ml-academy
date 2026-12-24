"""Helpers for project 9.27. The pure parts were checked; no cluster was used yet.

    python code/project_k8s/lab.py up            apply the base, train v1, start both versions and the gateway
    python code/project_k8s/lab.py split 90 10   send 90% to v1 and 10% to v2
    python code/project_k8s/lab.py load 20 60    20 requests per second for 60 seconds, then the summary

Every command goes to the kind cluster "ama", whatever your current context is.
"""

import json
import string
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path

HERE = Path(__file__).resolve().parent
SHARED = HERE / "shared"


def run(*args, text=None):
    result = subprocess.run(args, input=text, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"{' '.join(args)}\n{result.stderr}")
    return result.stdout.strip()


def kubectl(*args, text=None):
    return run("kubectl", "--context", "kind-ama", "-n", "ama", *args, text=text)


def get(*args):
    return json.loads(kubectl("get", *args, "-o", "json"))


def render(file, **values):
    """Fill in a template. A missing value is an error, not an empty string."""
    return string.Template((HERE / file).read_text()).substitute(values)


def wait_until(check, seconds, what):
    """Ask once per second until `check` returns something true, and return that."""
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        answer = check()
        if answer:
            return answer
        time.sleep(1)
    raise TimeoutError(f"{what}: not within {seconds} s")


def train(name, version, epochs, epoch_seconds=0):
    text = render("train.yaml", name=name, version=version, epochs=epochs, epoch_seconds=epoch_seconds)
    kubectl("apply", "-f", "-", text=text)


def job_status(name):
    """"waiting", "running", "complete" or "failed"."""
    job = get("job", f"train-{name}")
    conditions = {c["type"] for c in job["status"].get("conditions", []) if c["status"] == "True"}
    if "Complete" in conditions:
        return "complete"
    if "Failed" in conditions:
        return "failed"
    return "waiting" if job["spec"].get("suspend") else "running"


def finished(name):
    status = job_status(name)
    if status == "failed":
        raise RuntimeError(f"train-{name} failed")
    return status == "complete"


def reset_training():
    """Remove old jobs and files. The node owns the files, so the node deletes them."""
    kubectl("delete", "job", "-l", "kueue.x-k8s.io/queue-name=training", "--wait=true")
    run("docker", "exec", "ama-worker", "sh", "-c", "rm -rf /shared/* && chown 10001:10001 /shared")


def serve(version):
    kubectl("apply", "-f", "-", text=render("serve.yaml", version=version))


def split(first, second):
    """Set the share of traffic for v1 and v2."""
    patch = [
        {"op": "replace", "path": "/spec/rules/0/backendRefs/0/weight", "value": first},
        {"op": "replace", "path": "/spec/rules/0/backendRefs/1/weight", "value": second},
    ]
    kubectl("patch", "httproute", "model", "--type=json", "-p", json.dumps(patch))
    time.sleep(5)  # the proxy learns about it a moment later


def ready_pods(version="v1"):
    """Names of the pods of one version that are ready and not on their way out."""
    names = []
    for pod in get("pods", "-l", f"app=serve,version={version}")["items"]:
        conditions = {c["type"]: c["status"] for c in pod["status"].get("conditions", [])}
        if conditions.get("Ready") == "True" and "deletionTimestamp" not in pod["metadata"]:
            names.append(pod["metadata"]["name"])
    return sorted(names)


def crash(pod):
    """Kill the program in a serving pod without a warning, as the memory killer would."""
    node = get("pod", pod)["spec"]["nodeName"]
    container = run("docker", "exec", node, "crictl", "ps", "-q", "--label", f"io.kubernetes.pod.name={pod}")
    run("docker", "exec", node, "crictl", "stop", "--timeout", "0", container)


@contextmanager
def load(rate, seconds):
    """Send traffic while the body runs. The dict is filled with the summary at the end."""
    kubectl("delete", "job", "load", "--ignore-not-found", "--wait=true")
    config = kubectl("create", "configmap", "load", f"--from-file={HERE / 'load.py'}", "--dry-run=client", "-o", "yaml")
    kubectl("apply", "-f", "-", text=config)
    kubectl("apply", "-f", "-", text=render("load.yaml", rate=rate, seconds=seconds))

    def lines():
        try:
            return kubectl("logs", "job/load").splitlines()
        except RuntimeError:  # no pod yet
            return []

    wait_until(lines, 60, "load generator started")
    result = {}
    yield result
    if len(lines()) > 1:
        raise RuntimeError("the traffic ended before the experiment did: use more seconds")
    wait_until(lambda: len(lines()) > 1, seconds + 60, "load generator finished")
    result.update(json.loads(lines()[-1]))


def up():
    kubectl("apply", "-f", str(HERE / "base.yaml"))
    reset_training()
    for name in ("v1", "v2"):
        train(name, name, epochs=200 if name == "v1" else 300)
    for name in ("v1", "v2"):
        wait_until(lambda name=name: finished(name), 300, f"training of {name}")
        serve(name)
    kubectl("apply", "-f", str(HERE / "gateway.yaml"))
    wait_until(lambda: len(ready_pods("v1")) >= 2 and len(ready_pods("v2")) >= 2, 180, "serving pods")
    kubectl("wait", "gateway/front", "--for=condition=Programmed", "--timeout=180s")


if __name__ == "__main__":
    command, numbers = (sys.argv[1] if len(sys.argv) > 1 else ""), [int(n) for n in sys.argv[2:]]
    if command == "up" and not numbers:
        up()
    elif command == "split" and len(numbers) == 2:
        split(*numbers)
    elif command == "load" and len(numbers) == 2:
        with load(*numbers) as answer:
            pass
        sys.stdout.write(json.dumps(answer, indent=2) + "\n")
    else:
        sys.exit("usage: python lab.py up | split V1 V2 | load RATE SECONDS")
