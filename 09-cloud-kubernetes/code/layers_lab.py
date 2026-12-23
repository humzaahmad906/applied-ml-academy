"""Image layers in plain Python, for lesson 9.4. This script has not been run yet.

A layer is a dict from path to file content (bytes). A deletion is stored the way
the OCI image format stores it: an empty file called ".wh.<name>" in the same folder.

    python code/layers_lab.py
"""

import posixpath

WHITEOUT = ".wh."


def whiteout_path(path):
    """The marker that hides `path`: etc/app.conf -> etc/.wh.app.conf"""
    folder, name = posixpath.split(path)
    return posixpath.join(folder, WHITEOUT + name)


def hidden_by(path, layer):
    """True if `layer` deletes this path, or any folder above it."""
    while path:
        if whiteout_path(path) in layer:
            return True
        path = posixpath.dirname(path)
    return False


def merge(layers):
    """The files a container sees. Layers are given from bottom to top."""
    view = {}
    for layer in layers:
        # First the deletions, which touch only the layers below...
        view = {p: data for p, data in view.items() if not hidden_by(p, layer)}
        # ...then the files of this layer. The markers themselves stay invisible.
        for path, data in layer.items():
            if not posixpath.basename(path).startswith(WHITEOUT):
                view[path] = data
    return view


def size(files):
    return sum(len(data) for data in files.values())


def image_size(layers):
    """What is stored and sent: every layer in full, hidden files included."""
    return sum(size(layer) for layer in layers)


class Container:
    """Read-only image layers with one private writable layer on top."""

    def __init__(self, image):
        self.image = image          # shared by all containers, never changed
        self.upper = {}             # private to this container
        self.copied_up = 0          # bytes copied only because of a small edit

    def files(self):
        return merge([*self.image, self.upper])

    def read(self, path):
        return self.files()[path]

    def write(self, path, data):
        self.upper.pop(whiteout_path(path), None)
        self.upper[path] = data

    def append(self, path, data):
        """Even one extra byte needs the whole file in the writable layer."""
        old = self.read(path)
        if path not in self.upper:
            self.copied_up += len(old)
        self.write(path, old + data)

    def delete(self, path):
        in_image = path in merge(self.image)
        if path not in self.files():
            raise FileNotFoundError(path)
        self.upper.pop(path, None)
        if in_image:                # cannot erase it below, so hide it
            self.upper[whiteout_path(path)] = b""

    def commit(self):
        """The writable layer becomes one more read-only layer. RUN does this."""
        return [*self.image, dict(self.upper)]


def main():
    kb = 1000                       # 1 KB here stands for 1 MB in the lesson
    base = {"bin/python": b"p" * (75 * kb), "etc/motd": b"hello"}

    # RUN download data    then    RUN rm data
    step = Container([base])
    step.write("data.tar", b"d" * (300 * kb))
    step = Container(step.commit())
    step.delete("data.tar")
    two_steps = step.commit()

    # RUN download data && rm data
    step = Container([base])
    step.write("data.tar", b"d" * (300 * kb))
    step.delete("data.tar")
    one_step = step.commit()

    for name, image in (("two steps", two_steps), ("one step", one_step)):
        print(f"{name}: visible {size(merge(image))} bytes, stored {image_size(image)} bytes")

    # Two containers from one image do not see each other's writes.
    first, second = Container(one_step), Container(one_step)
    first.append("etc/motd", b" from first")
    print("first sees ", first.read("etc/motd"))
    print("second sees", second.read("etc/motd"))

    # A one-byte edit of a big file copies the whole file.
    first.append("bin/python", b"!")
    print("bytes copied up in first:", first.copied_up)


if __name__ == "__main__":
    main()
