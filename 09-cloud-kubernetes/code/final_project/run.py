"""Build, test and delete the final project. Its commands have never touched a cloud yet.

    python run.py up        everything, from nothing to two running services
    python run.py same      the same 50 rows to both services and to predict() here
    python run.py access    what can each identity read?
    python run.py load      20 requests per second for 5 minutes, to each service
    python run.py replace   the same load while instances and pods are replaced
    python run.py down      delete everything, then list what is left

This creates things that cost money. Read "What this can cost" in the lesson first.
Needs gcloud, terraform (or TERRAFORM=tofu), docker, kubectl and numpy.
"""

import http.client
import json
import os
import string
import subprocess
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path

HERE = Path(__file__).resolve().parent
CODE = HERE.parent
sys.path[:0] = [str(CODE / "model_service"), str(CODE / "project_k8s")]
from load import BODY, summary  # noqa: E402  the counting from project 9.27

RATE, SECONDS = 20, 300
LOCAL_PORT = 18090


def run(*args, text=None, show=False):
    """Run a command. With show=True it writes to the screen and nothing is returned."""
    result = subprocess.run(args, cwd=HERE, input=text, text=True, check=False, capture_output=not show)
    if result.returncode != 0:
        raise SystemExit(f"failed: {' '.join(args)[:300]}\n{result.stderr or ''}")
    return "" if show else result.stdout.strip()


def terraform(*args, show=True):
    return run(os.environ.get("TERRAFORM", "terraform"), *args, show=show)


def outputs():
    return {name: item["value"] for name, item in json.loads(terraform("output", "-json", show=False)).items()}


def context(out):
    return f"gke_{out['project']}_{out['region']}_ama-final"


def kubectl(out, *args, text=None, show=False):
    """Always name the cluster, so that no command can reach another one."""
    return run("kubectl", "--context", context(out), "-n", "model", *args, text=text, show=show)


def build(repository):
    """Build for x86, push, and return the name with its digest."""
    tag = f"{repository}/model-service:1.0.0"
    run("gcloud", "auth", "configure-docker", repository.split("/")[0], "--quiet")
    run("docker", "buildx", "build", "--platform", "linux/amd64", "--provenance=false", "--push",
        "--metadata-file", "build.json", "-t", tag, str(CODE / "model_service"), show=True)  # fmt: skip
    digest = json.loads((HERE / "build.json").read_text())["containerimage.digest"]
    return f"{repository}/model-service@{digest}"


def train(image, bucket):
    folder = HERE / "model"
    folder.mkdir(exist_ok=True)
    run("docker", "run", "--rm", "--platform", "linux/amd64", "--network", "none", "--user", f"{os.getuid()}:{os.getgid()}",
        "-v", f"{folder}:/model", image, "python", "model.py", show=True)  # fmt: skip
    run("gcloud", "storage", "cp", str(folder / "model.json"), f"gs://{bucket}/v1/model.json")


def up():
    terraform("init", "-input=false")
    terraform("apply")  # asks before it creates anything
    out = outputs()
    image = build(out["repository"])
    train(image, out["models"])
    # Terraform reads this file by itself, so a later apply keeps the same image.
    (HERE / "image.auto.tfvars.json").write_text(json.dumps({"image": image}))
    terraform("apply")
    run("gcloud", "container", "clusters", "get-credentials", "ama-final",
        "--location", out["region"], "--project", out["project"])  # fmt: skip
    manifest = string.Template((HERE / "gke.yaml").read_text()).substitute(image=image, bucket=out["models"])
    kubectl(out, "apply", "-f", "-", text=manifest)
    kubectl(out, "rollout", "status", "deployment/model", "--timeout=15m", show=True)


def headers():
    return {"Content-Type": "application/json", "Authorization": f"Bearer {run('gcloud', 'auth', 'print-identity-token')}"}


def ask(url, body, extra):
    with urllib.request.urlopen(urllib.request.Request(f"{url}/predict", body.encode(), extra), timeout=60) as answer:
        return json.load(answer)["predictions"]


@contextmanager
def tunnel(cluster, namespace, target):
    """A private road from this computer to one pod."""
    process = subprocess.Popen(
        ["kubectl", "--context", cluster, "-n", namespace, "port-forward", target, f"{LOCAL_PORT}:80"],
        stdout=subprocess.PIPE, text=True,
    )  # fmt: skip
    try:
        process.stdout.readline()  # it writes one line when it is ready
        yield f"http://127.0.0.1:{LOCAL_PORT}"
    finally:
        process.terminate()
        process.wait()


def largest_gap(first, second):
    if len(first) != len(second):
        raise SystemExit("the services returned different numbers of rows")
    return max(abs(a - b) for a, b in zip(first, second, strict=True))


def fifty_rows(model):
    """The same 50 rows every time, in realistic sizes."""
    import numpy as np

    noise = np.random.default_rng(11).normal(size=(50, len(model["mean"])))
    return (np.array(model["mean"]) + noise * np.array(model["scale"])).tolist()


def same():
    from model import load, predict

    out = outputs()
    model = load(str(HERE / "model" / "model.json"))
    rows = fifty_rows(model)
    body = json.dumps({"rows": rows})
    here, cloud_run = predict(model, rows), ask(out["url"], body, headers())
    with tunnel(context(out), "model", "service/model") as url:
        gke = ask(url, body, {"Content-Type": "application/json"})
    gaps = {"run and here": largest_gap(cloud_run, here), "gke and here": largest_gap(gke, here)}
    gaps["run and gke"] = largest_gap(cloud_run, gke)
    print(json.dumps(gaps, indent=2))
    if max(gaps.values()) > 1e-9:
        raise SystemExit("the predictions differ")


def access():
    out = outputs()
    run("gcloud", "run", "jobs", "execute", "ama-final-probe", "--wait",
        "--region", out["region"], "--project", out["project"], show=True)  # fmt: skip
    kubectl(out, "exec", "deployment/model", "-c", "model", "--", "python", "-c",
            (HERE / "probe.py").read_text(), f"{out['models']}/v1/model.json", out["other"], show=True)  # fmt: skip


def one_request(host, extra, planned, start):
    reason = "ok"
    connection = http.client.HTTPSConnection(host, timeout=30)
    try:
        connection.request("POST", "/predict", BODY, extra)
        response = connection.getresponse()
        response.read()
        if response.status != 200:
            reason = f"status {response.status}"
    except (OSError, http.client.HTTPException) as error:
        reason = type(error).__name__
    finally:
        connection.close()
    return planned, None, reason, time.monotonic() - start - planned


def load_run(out):
    """From this computer, because the service has a public address behind a login."""
    host, extra, start = out["url"].removeprefix("https://"), headers(), time.monotonic()
    with ThreadPoolExecutor(max_workers=200) as pool:
        jobs = []
        for number in range(RATE * SECONDS):
            planned = number / RATE
            time.sleep(max(0, start + planned - time.monotonic()))
            jobs.append(pool.submit(one_request, host, extra, planned, start))
    return summary([job.result() for job in jobs])


def load_gke(out, during=None):
    """From a pod, because the service has no public address. `during` runs once traffic flows."""
    kubectl(out, "delete", "pod", "load", "--ignore-not-found", "--wait=true")
    image = json.loads((HERE / "image.auto.tfvars.json").read_text())["image"]
    script = (CODE / "project_k8s" / "load.py").read_text()
    kubectl(out, "run", "load", f"--image={image}", "--restart=Never", "--env=HOST=model.model.svc.cluster.local",
            "--command", "--", "python", "-c", script, str(RATE), str(SECONDS))  # fmt: skip
    kubectl(out, "wait", "pod/load", "--for=condition=Ready", "--timeout=10m")
    if during:
        time.sleep(30)
        during()
        if kubectl(out, "get", "pod", "load", "-o", "jsonpath={.status.phase}") != "Running":
            raise SystemExit("the traffic ended before the replacement did: raise SECONDS")
    kubectl(out, "wait", "pod/load", "--for=jsonpath={.status.phase}=Succeeded", f"--timeout={SECONDS + 120}s")
    result = json.loads(kubectl(out, "logs", "load").splitlines()[-1])
    kubectl(out, "delete", "pod", "load")
    return result


def load_both():
    out = outputs()
    print("cloud run", json.dumps(load_run(out), indent=2))
    print("gke", json.dumps(load_gke(out), indent=2))
    kubectl(out, "get", "hpa,pods", show=True)


def replace():
    out = outputs()

    def new_revision():
        time.sleep(30)
        terraform("apply", "-auto-approve", f"-var=restart={int(time.time())}")

    def new_pods():
        kubectl(out, "rollout", "restart", "deployment/model")
        kubectl(out, "rollout", "status", "deployment/model", "--timeout=4m", show=True)

    with ThreadPoolExecutor(max_workers=1) as pool:
        change = pool.submit(new_revision)
        print("cloud run", json.dumps(load_run(out), indent=2))
        in_time = change.done()
    change.result()  # if terraform failed, nothing was replaced and the test must not pass
    if not in_time:
        raise SystemExit("the traffic ended before the new revision was ready: raise SECONDS")
    print("gke", json.dumps(load_gke(out, new_pods), indent=2))


def down():
    out = outputs()
    terraform("destroy")
    (HERE / "image.auto.tfvars.json").unlink(missing_ok=True)
    print("Left in the project. Nothing named ama-final, -models- or -other- may appear:")
    for args in (
        ["run", "services", "list"], ["run", "jobs", "list"], ["container", "clusters", "list"],
        ["compute", "instances", "list"], ["compute", "disks", "list"], ["compute", "networks", "list"],
        ["compute", "forwarding-rules", "list"], ["storage", "buckets", "list", "--format=value(name)"],
        ["artifacts", "repositories", "list"], ["iam", "service-accounts", "list"],
    ):  # fmt: skip
        print("gcloud", *args, flush=True)
        run("gcloud", *args, "--project", out["project"], show=True)


if __name__ == "__main__":
    commands = {"up": up, "same": same, "access": access, "load": load_both, "replace": replace, "down": down}
    if len(sys.argv) != 2 or sys.argv[1] not in commands:
        sys.exit(f"usage: python run.py {' | '.join(commands)}")
    commands[sys.argv[1]]()
