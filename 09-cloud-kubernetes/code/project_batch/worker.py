"""Worker for project 9.16. Checked on toy files on a laptop; it has not been run on AWS yet.

One message names one file. The worker fetches it, scores it with batch.score_file,
writes the result under a name that follows from the input, and deletes the message.

    python worker.py                    work on the cloud queue until SIGTERM
    python worker.py --local folder     the same logic with folders and queue_lab.Queue

Settings from the environment, for the cloud:
    BUCKET         bucket with in/, models/ and out/
    QUEUE_URL      the queue that receives the bucket's events
    MODEL_KEY      default models/model.json
    SLOW_SECONDS   wait this long before each write, only for the kill test (default 0)
"""

import argparse
import json
import logging
import os
import signal
import sys
import tempfile
import time
from pathlib import Path
from urllib.parse import quote_plus, unquote_plus

try:
    from batch import score_file        # in the image, everything lies in one folder
    from model import load
except ModuleNotFoundError:             # in the course folder
    sys.path[:0] = [str(Path(__file__).resolve().parents[1]),
                    str(Path(__file__).resolve().parents[1] / "model_service")]
    from batch import score_file
    from model import load

log = logging.getLogger("worker")


def output_key(key, version):
    """in/2026/a.jsonl with model v1 becomes out/v1/2026/a.jsonl. Always the same name."""
    if not key.startswith("in/"):
        raise ValueError(f"not an input file: {key}")
    return f"out/{version}/{key.removeprefix('in/')}"


def keys_in(body):
    """File names in a bucket event. The test message of S3 has no records."""
    return [unquote_plus(record["s3"]["object"]["key"])
            for record in json.loads(body).get("Records", [])]


class Folder:
    """A local folder that behaves like the bucket."""

    def __init__(self, root):
        self.root = Path(root)

    def fetch(self, key, path):
        Path(path).write_bytes((self.root / key).read_bytes())

    def publish(self, path, key):
        """Create the file, or return False if it exists. Never replace it."""
        target = self.root / key
        target.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=target.parent, prefix=".new-", delete=False) as file:
            file.write(Path(path).read_bytes())
        try:
            os.link(file.name, target)      # fails if the name is taken
            return True
        except FileExistsError:
            return False
        finally:
            os.unlink(file.name)


class Bucket:
    def __init__(self, name):
        import boto3                        # only the cloud version needs it

        self.client, self.name = boto3.client("s3"), name

    def fetch(self, key, path):
        self.client.download_file(self.name, key, str(path))

    def publish(self, path, key):
        from botocore.exceptions import ClientError

        try:
            with open(path, "rb") as body:
                self.client.put_object(Bucket=self.name, Key=key, Body=body, IfNoneMatch="*")
            return True
        except ClientError as error:
            if error.response["Error"]["Code"] == "PreconditionFailed":
                return False
            raise


class CloudQueue:
    def __init__(self, url):
        import boto3

        self.client, self.url = boto3.client("sqs"), url

    def receive(self):
        answer = self.client.receive_message(
            QueueUrl=self.url, MaxNumberOfMessages=1, WaitTimeSeconds=20)
        for message in answer.get("Messages", []):
            return message["ReceiptHandle"], message["Body"]
        return None

    def delete(self, receipt):
        self.client.delete_message(QueueUrl=self.url, ReceiptHandle=receipt)


class LocalQueue:
    """queue_lab.Queue with a clock, so that it has the same methods as CloudQueue."""

    def __init__(self, queue, clock=time.monotonic):
        self.queue, self.clock = queue, clock

    def receive(self):
        return self.queue.receive(self.clock())

    def delete(self, receipt):
        return self.queue.delete(receipt, self.clock())


def score_key(files, key, model_path, version, slow=0.0):
    """Score one file. Safe to repeat: the first result stays, a second one is dropped."""
    started = time.monotonic()
    with tempfile.TemporaryDirectory() as folder:
        source, result = Path(folder) / "in.jsonl", Path(folder) / "out.jsonl"
        files.fetch(key, source)
        rows = score_file(model_path, str(source), str(result))
        time.sleep(slow)
        new = files.publish(result, output_key(key, version))
    seconds = round(time.monotonic() - started, 3)
    log.info(json.dumps({"key": key, "rows": rows, "seconds": seconds, "new": new}))
    return new


def work_once(queue, files, model_path, version, slow=0.0):
    """Handle one message. Returns False if the queue gave none."""
    got = queue.receive()
    if got is None:
        return False
    receipt, body = got
    try:
        for key in keys_in(body):
            score_key(files, key, model_path, version, slow)
    except Exception:       # whatever went wrong: keep the message, the queue counts the attempts
        log.exception("failed: %s", body[:500])
        return True
    queue.delete(receipt)   # only after the result is safely stored
    return True


def run_cloud():
    stop = []
    signal.signal(signal.SIGTERM, lambda signum, frame: stop.append(signum))
    files, queue = Bucket(os.environ["BUCKET"]), CloudQueue(os.environ["QUEUE_URL"])
    model_path = os.path.join(tempfile.mkdtemp(), "model.json")
    files.fetch(os.environ.get("MODEL_KEY", "models/model.json"), model_path)
    version = load(model_path)["version"]
    log.info(json.dumps({"started": True, "model": version}))
    while not stop:         # a SIGTERM lets the current file finish
        work_once(queue, files, model_path, version, float(os.environ.get("SLOW_SECONDS", "0")))
    log.info(json.dumps({"stopped": True}))


def event(key):
    """The part of an S3 event that the worker reads."""
    return json.dumps({"Records": [{"s3": {"object": {"key": quote_plus(key, safe="/")}}}]})


def run_local(root, visibility=1.0, max_receives=3):
    """Put every file of root/in on a local queue and work until the queue is empty."""
    from queue_lab import Queue

    root = Path(root)
    queue = Queue(visibility, max_receives)
    for path in sorted((root / "in").rglob("*.jsonl")):
        queue.send(event(path.relative_to(root).as_posix()), time.monotonic())
    model_path = str(root / "models" / "model.json")
    version, files = load(model_path)["version"], Folder(root)
    while queue.messages:
        if not work_once(LocalQueue(queue), files, model_path, version):
            time.sleep(0.1)     # a failed message is still hidden
    for body in queue.dead:
        log.warning("dead: %s", keys_in(body))
    return queue.dead


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--local", metavar="FOLDER", help="work on a folder, without a cloud")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if args.local:
        run_local(args.local)
    else:
        run_cloud()
