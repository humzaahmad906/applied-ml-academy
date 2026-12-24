"""Show which files of a folder import which others. For lessons 1.20 and 1.35.

    uv run code/import_map.py code/flatlog/src/flatlog

It reads the files and does not run them. Standard library only. Tried on the folder above and on
small invented folders. It sees only import lines, not imports that a program makes while it runs.
"""

import argparse
import ast
from collections.abc import Collection
from pathlib import Path


def own_modules(folder: Path | str) -> list[str]:
    """Return the names of the .py files in a folder, without __init__."""
    return sorted(path.stem for path in Path(folder).glob("*.py") if path.stem != "__init__")


def imports_of(path: Path | str, names: Collection[str]) -> list[str]:
    """Return which of our own modules, given by name, one file imports."""
    path = Path(path)
    package = path.resolve().parent.name
    in_package = (path.parent / "__init__.py").exists()
    found = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):  # import a.b
            targets = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom):  # from a.b import c, and from a import b
            start = f"{package}." if node.level == 1 else ""  # one dot means "this folder"
            base = start + (node.module or "")
            targets = [base] + [f"{base.rstrip('.')}.{alias.name}" for alias in node.names]
        else:
            continue
        for target in targets:
            first, _, rest = target.partition(".")
            if first == package and rest:
                found.add(rest.split(".")[0])
            elif not in_package:  # loose scripts import each other by the bare name
                found.add(first)
    return sorted(found & set(names))


def import_map(folder: Path | str) -> dict[str, list[str]]:
    """Return module -> the modules of the same folder that it imports."""
    names = own_modules(folder)
    return {name: imports_of(Path(folder) / f"{name}.py", names) for name in names}


def find_circle(arrows: dict[str, list[str]]) -> list[str]:
    """Return one circle as a list that starts and ends with the same module, or []."""

    def walk(name: str, trail: list[str]) -> list[str]:
        if name in trail:
            return [*trail[trail.index(name) :], name]
        if name in finished:
            return []
        for other in arrows[name]:
            circle = walk(other, [*trail, name])
            if circle:
                return circle
        finished.add(name)
        return []

    finished: set[str] = set()
    for name in arrows:
        circle = walk(name, [])
        if circle:
            return circle
    return []


def main() -> None:
    parser = argparse.ArgumentParser(description="Show which files of a folder import which.")
    parser.add_argument("folder", type=Path)
    folder = parser.parse_args().folder
    arrows = import_map(folder)
    if not arrows:
        parser.error(f"no .py files in {folder}")
    for name, others in arrows.items():
        print(f"{name:<12} -> {', '.join(others) or 'nothing of ours'}")
    circle = find_circle(arrows)
    if circle:
        print("circle:", " -> ".join(circle))


if __name__ == "__main__":
    main()
