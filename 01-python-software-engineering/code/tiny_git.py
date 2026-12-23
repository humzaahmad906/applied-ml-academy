"""Lesson 1.14. The main program has not been run yet; the functions were checked on toy input.

A very small model of how git stores a commit: blobs, trees and commits, each
named by the SHA-1 of its content. It writes to a temporary folder in the same
layout as .git/objects. For learning only.
"""

import hashlib
import tempfile
import zlib
from pathlib import Path

FILE_MODE = "100644"
FOLDER_MODE = "40000"


def object_bytes(kind: str, content: bytes) -> bytes:
    """Put the header in front: kind, space, length in bytes, one zero byte."""
    return f"{kind} {len(content)}".encode() + b"\x00" + content


def object_name(kind: str, content: bytes) -> str:
    """The 40-character name git gives to this content."""
    return hashlib.sha1(object_bytes(kind, content)).hexdigest()


def write_object(store: Path, kind: str, content: bytes) -> str:
    """Store the object under its own name. Same content, same file."""
    name = object_name(kind, content)
    path = store / name[:2] / name[2:]
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(zlib.compress(object_bytes(kind, content)))
    return name


def read_object(store: Path, name: str) -> tuple[str, bytes]:
    """Return (kind, content) and check that the content still fits its name."""
    raw = zlib.decompress((store / name[:2] / name[2:]).read_bytes())
    if hashlib.sha1(raw).hexdigest() != name:
        raise ValueError(f"object {name} is damaged")
    header, _, content = raw.partition(b"\x00")
    return header.decode().split(" ")[0], content


def tree_content(entries: list[tuple[str, str, str]]) -> bytes:
    """Turn (mode, file name, object name) rows into the bytes of a tree."""

    def sort_key(entry: tuple[str, str, str]) -> bytes:
        mode, name, _ = entry
        return (name + "/" if mode == FOLDER_MODE else name).encode()

    return b"".join(
        f"{mode} {name}".encode() + b"\x00" + bytes.fromhex(object_id)
        for mode, name, object_id in sorted(entries, key=sort_key)
    )


def commit_content(tree: str, parents: list[str], who: str, when: str, message: str) -> bytes:
    """Build the text of a commit. `when` is seconds since 1970 and a time zone."""
    lines = [f"tree {tree}"]
    lines += [f"parent {parent}" for parent in parents]
    lines += [f"author {who} {when}", f"committer {who} {when}", "", message]
    return ("\n".join(lines) + "\n").encode()


def snapshot(store: Path, files: dict[str, bytes], parents: list[str], when: str, message: str) -> str:
    """Store one commit of a flat folder and return the name of the commit."""
    entries = [
        (FILE_MODE, name, write_object(store, "blob", content))
        for name, content in files.items()
    ]
    tree = write_object(store, "tree", tree_content(entries))
    who = "Sam Example <sam@example.com>"
    return write_object(store, "commit", commit_content(tree, parents, who, when, message))


def count_objects(store: Path) -> int:
    return sum(1 for path in store.rglob("*") if path.is_file())


def main() -> None:
    print("name of the blob for hello:", object_name("blob", b"hello\n"))
    with tempfile.TemporaryDirectory() as folder:
        store = Path(folder)
        files = {
            "README.md": b"# Spendlog\n",
            "spendlog.py": b"print('version one')\n",
            "spending.csv": b"2026-03-01,food,12.50,groceries\n",
        }
        first = snapshot(store, files, [], "1772409600 +0000", "Add Spendlog")
        print("first commit:", first, "objects:", count_objects(store))

        files["spendlog.py"] = b"print('version two')\n"
        second = snapshot(store, files, [first], "1772496000 +0000", "Change the greeting")
        print("second commit:", second, "objects:", count_objects(store))

        for name in (first, second):
            kind, content = read_object(store, name)
            print(f"\n{kind} {name}\n{content.decode()}")


if __name__ == "__main__":
    main()
