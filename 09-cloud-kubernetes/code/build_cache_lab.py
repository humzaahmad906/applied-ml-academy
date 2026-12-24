"""A build cache in plain Python, for lesson 9.6. This script has not been run yet.

It answers two questions about a Dockerfile: which steps run again after an edit,
and what does the final image weigh? Seconds and MB are the example values from the
lesson. Replace them with your own.

    python code/build_cache_lab.py
"""

import hashlib
from dataclasses import dataclass
from fnmatch import fnmatch


@dataclass(frozen=True)
class Step:
    instruction: str
    seconds: float = 0
    mb: float = 0
    files: tuple = ()           # patterns of the project files that COPY reads
    stage: str = "final"
    copies_from: str = ""       # for COPY --from=<stage>


def sha(*parts):
    digest = hashlib.sha256()
    for part in parts:
        data = part if isinstance(part, bytes) else part.encode()
        digest.update(len(data).to_bytes(8, "big") + data)
    return digest.hexdigest()


def send_context(project, ignore=()):
    """The files that reach the builder: all of them, minus .dockerignore."""
    return {path: data for path, data in project.items()
            if not any(fnmatch(path, pattern) for pattern in ignore)}


def step_key(parent, step, context, stage_keys):
    """Same parent, same instruction, same files: same key. Dates do not count."""
    parts = [parent, step.instruction]
    for path in sorted(context):
        if any(fnmatch(path, pattern) for pattern in step.files):
            parts += [path, context[path]]
    if step.copies_from:
        parts.append(stage_keys[step.copies_from])
    return sha(*parts)


def build(steps, context, cache):
    """Returns (instructions that ran, seconds, MB of the final stage)."""
    ran, seconds, stage_keys = [], 0, {}
    for step in steps:
        key = step_key(stage_keys.get(step.stage, ""), step, context, stage_keys)
        stage_keys[step.stage] = key
        if key not in cache:
            cache.add(key)
            ran.append(step.instruction)
            seconds += step.seconds
    return ran, seconds, sum(step.mb for step in steps if step.stage == "final")


BASE = Step("FROM python:3.13-slim", mb=75)
COMPILERS = Step("RUN apt-get install build-essential", seconds=60, mb=600)
LIST = Step("COPY requirements.txt .", files=("requirements.txt",))
INSTALL = Step("RUN pip install -r requirements.txt", seconds=120, mb=900)
CODE = Step("COPY . .", seconds=2, mb=5, files=("*",))


def in_build_stage(step):
    return Step(step.instruction, step.seconds, step.mb, step.files, stage="build")


RECIPES = {
    "code first": [BASE, CODE, COMPILERS, INSTALL],
    "packages first": [BASE, COMPILERS, LIST, INSTALL, CODE],
    "two stages": [
        *(in_build_stage(step) for step in (BASE, COMPILERS, LIST, INSTALL)),
        BASE,
        Step("COPY --from=build /opt/venv /opt/venv", seconds=10, mb=900, copies_from="build"),
        CODE,
    ],
}

PROJECT = {
    "app.py": b"print('v1')",
    "requirements.txt": b"numpy==2.5.5",
    "notes.txt": b"call the bank",
}


def main():
    edits = {
        "edit app.py": {"app.py": b"print('v2')"},
        "add a package": {"requirements.txt": b"numpy==2.5.5\nscikit-learn==1.10.0"},
        "edit notes.txt": {"notes.txt": b"call the bank again"},
    }
    for name, steps in RECIPES.items():
        cache = set()
        _, seconds, mb = build(steps, PROJECT, cache)
        print(f"\n{name}: cold build {seconds} s, image {mb} MB")
        for edit, change in edits.items():
            ran, seconds, _ = build(steps, PROJECT | change, set(cache))
            print(f"  {edit}: {seconds} s, runs {ran}")

    ignore = ("notes.txt",)
    steps, cache = RECIPES["packages first"], set()
    build(steps, send_context(PROJECT, ignore), cache)
    ran, seconds, _ = build(
        steps, send_context(PROJECT | edits["edit notes.txt"], ignore), cache)
    print(f"\nedit notes.txt with .dockerignore: {seconds} s, runs {ran}")


if __name__ == "__main__":
    main()
