"""Say which Python, which environment and which file an import uses. Run on Python 3.12, on macOS, but not in the lesson's lab project.

    uv run python code/where_is_it.py json rich money_text

Give import names, not install names. Python 3.12 or newer, standard library only.
"""

import argparse
import sys
from importlib.metadata import packages_distributions, version
from importlib.util import find_spec
from pathlib import Path


def find_on_path(name: str, folders: list[str]) -> Path | None:
    """Look for a package or a module called `name`, folder by folder. The first match wins."""
    for folder in folders:
        package = Path(folder) / name / "__init__.py"
        module = Path(folder) / f"{name}.py"
        for candidate in (package, module):
            if candidate.is_file():
                return candidate
    return None


def in_environment() -> bool:
    """True when this Python runs from a virtual environment."""
    return sys.prefix != sys.base_prefix


def describe(name: str) -> list[str]:
    """Return a few lines that say where `import name` would take its code from."""
    spec = find_spec(name)
    if spec is None:
        return [f"{name}: no folder on sys.path has it"]
    lines = [
        f"{name}:",
        f"  Python would use  {spec.origin}",
        f"  our search found  {find_on_path(name, sys.path)}",
    ]
    for distribution in sorted(set(packages_distributions().get(name, []))):
        lines.append(f"  installed by      {distribution} {version(distribution)}")
    return lines


def main() -> None:
    parser = argparse.ArgumentParser(description="Show where imports come from.")
    parser.add_argument("names", nargs="+", help="import names without dots, for example: json rich")
    names = parser.parse_args().names

    print("interpreter:", sys.executable)
    print("version:", sys.version.split()[0])
    print("prefix:", sys.prefix)
    print("base prefix:", sys.base_prefix)
    print("virtual environment:", in_environment())
    print("search path, in order:")
    for folder in sys.path:
        print("  ", folder or "(current folder)")
    for name in names:
        print("\n".join(describe(name)))


if __name__ == "__main__":
    main()
