"""Break one thing on the lab server, and check the repair. Never run on a real server: only the choice was checked.

    export SERVER=ubuntu@ADDRESS
    python drill.py check               is everything as it should be?
    python drill.py plant --seed 1      break one thing and start the clock
    python drill.py check               after your repair: the minutes, or what is still wrong
    python drill.py answer              what it was

It refuses a server without the file /etc/course-lab. Do not read FAULTS before your first drill.
"""

import argparse
import random
import socket
import sys
import time

from release import FREE_MB, TOLERANCE, free_mb, largest_difference, remote, request, server, status

MARKER = "/etc/course-lab"
UP = "cd /srv/app && sudo docker compose up -d"
NO_SUCH_IMAGE = "localhost:5001/model-service@sha256:" + "0" * 64
SILENT = 'The clinic: "The service does not work."'

# name: (command that breaks it, what people report, the answer)
FAULTS = {
    "nginx": (
        "sudo systemctl disable --now nginx",
        SILENT,
        "nginx was stopped and disabled. Starting it is half of the repair: without enable it is gone after a reboot.",
    ),
    "firewall": (
        "sudo ufw delete allow 80/tcp && sudo ufw deny 80/tcp",
        SILENT,
        "ufw had a rule against port 80.",
    ),
    "model file": (
        "sudo chown root:root /srv/model/model.json && sudo chmod 600 /srv/model/model.json"
        " && cd /srv/app && sudo docker compose restart",
        SILENT,
        "model.json belonged to root with mode 600, so user 10001 in the container could not read it.",
    ),
    "address": (
        f"echo PUBLISH=127.0.0.2 >> /srv/app/.env && {UP}",
        SILENT,
        "The container was published on 127.0.0.2, by a line in .env. nginx asks 127.0.0.1.",
    ),
    "digest": (
        "cd /srv/app && sudo docker compose down"
        f" && echo IMAGE={NO_SUCH_IMAGE} > .env && (sudo docker compose up -d || true)",
        SILENT,
        "The digest in /srv/app/.env does not exist, so no container could start.",
    ),
    "disk": (
        # Leaves 50 MB, so that you can still log in and work.
        "sudo fallocate -l $(( $(stat -f -c '%f * %S / 1048576' /) - 50 ))M /var/log/old-export.bin",
        'A colleague: "The service answers, but I cannot release the new version."',
        "The file /var/log/old-export.bin filled the disk.",
    ),
}


def pick(seed):
    return random.Random(seed).choice(sorted(FAULTS))


def is_open(port):
    """Can this laptop open a connection to the port?"""
    try:
        with socket.create_connection((server().split("@")[1], port), timeout=2):
            return True
    except OSError:
        return False


def problems():
    """Everything that is not as it should be. An empty list is a pass."""
    found = []
    code = request("/ready")[0]
    if code != 200:
        found.append(f"/ready through port 80 has status {code}, not 200")
    else:
        try:
            if largest_difference() > TOLERANCE:
                found.append("the server gives other answers than the laptop")
        except RuntimeError as error:
            found.append(str(error))
    found += [f"port {port} is open to your laptop" for port in (8080, 5001) if is_open(port)]
    if len(set(status().values())) != 1:
        found.append("the digests differ: see python release.py status")
    if remote("systemctl is-enabled nginx docker || true").split() != ["enabled", "enabled"]:
        found.append("nginx or Docker will not start after a reboot")
    if "Status: active" not in remote("sudo ufw status"):
        found.append("the firewall is off")
    if remote("find /srv/model -perm -o+w"):
        found.append("everybody may write to the model")
    if free_mb() < FREE_MB:
        found.append(f"less than {FREE_MB} MB free on the disk")
    return found


def plant(seed):
    if remote(f"test -f {MARKER} && echo yes || echo no") != "yes":
        sys.exit(f"{server()} has no {MARKER}. This is not a lab server, so nothing was changed.")
    found = problems()
    if found:
        sys.exit("Not planted. First repair what is wrong already:\n" + "\n".join(found))
    command, report, _ = FAULTS[pick(seed)]
    # The seed and the time are noted first, because one fault fills the disk.
    remote(f"echo '{seed} {int(time.time())}' | sudo tee {MARKER} > /dev/null")
    remote(command)
    return f"{report}\nThe clock runs. Open your runbook."


def planted():
    """Return (seed, minutes since then), or None if nothing was planted."""
    words = remote(f"cat {MARKER}").split()
    if len(words) == 2 and all(word.isdigit() for word in words):
        return int(words[0]), (time.time() - int(words[1])) / 60
    return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["plant", "check", "answer"])
    parser.add_argument("--seed", type=int)
    args = parser.parse_args()
    if args.command == "plant":
        if args.seed is None or args.seed < 0:
            parser.error("plant needs --seed with a number from 0 up")
        return plant(args.seed)
    if args.command == "answer":
        drill = planted()
        return FAULTS[pick(drill[0])][2] if drill else "Nothing was planted."
    found = problems()
    if found:
        sys.exit("Not yet:\n" + "\n".join(found))
    drill = planted()
    return "All checks pass." + (f" Minutes since the fault: {drill[1]:.0f}" if drill else "")


if __name__ == "__main__":
    try:
        sys.stdout.write(main() + "\n")
    except RuntimeError as problem:
        sys.exit(str(problem))
