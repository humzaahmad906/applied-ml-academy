"""Can this identity read what it should, and nothing else? Never run in a cloud yet.

    python probe.py BUCKET/ALLOWED BUCKET/FORBIDDEN

Runs inside the cloud, where a metadata server hands out short-lived tokens.
"""

import json
import sys
import urllib.error
import urllib.parse
import urllib.request

TOKEN = "http://metadata.google.internal/computeMetadata/v1/instance/service-accounts/default/token"


def fetch(url, headers):
    """Return (status, body)."""
    try:
        with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=10) as answer:
            return answer.status, answer.read()
    except urllib.error.HTTPError as error:
        return error.code, b""


def object_url(path):
    bucket, name = path.split("/", 1)
    return f"https://storage.googleapis.com/storage/v1/b/{bucket}/o/{urllib.parse.quote(name, safe='')}?alt=media"


if __name__ == "__main__":
    token = json.loads(fetch(TOKEN, {"Metadata-Flavor": "Google"})[1])["access_token"]
    login = {"Authorization": f"Bearer {token}"}
    allowed, forbidden = (fetch(object_url(path), login)[0] for path in sys.argv[1:3])
    sys.stdout.write(json.dumps({"allowed": allowed, "forbidden": forbidden}) + "\n")
    # 404 would not count: it can mean that the file does not exist.
    sys.exit(0 if (allowed, forbidden) == (200, 403) else 1)
