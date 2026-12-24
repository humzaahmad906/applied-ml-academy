"""Lab for lesson 9.15. Not run against a real key service; checked on toy data only.

Envelope encryption with AES-GCM from the `cryptography` package.
KeyService is a stand-in for a cloud key service: it keeps the master keys, and
nothing outside it ever sees one. It lives in memory, so it is for learning only.

    uv pip install cryptography
    python code/envelope_lab.py

The script checks each claim of the lesson and stops at the first one that fails.
"""

import os

from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

NONCE_BYTES = 12


def seal(key: bytes, data: bytes, context: str) -> tuple[bytes, bytes]:
    """Encrypt data. context is not secret, but opening needs exactly the same one."""
    nonce = os.urandom(NONCE_BYTES)
    return nonce, AESGCM(key).encrypt(nonce, data, context.encode())


def unseal(key: bytes, nonce: bytes, box: bytes, context: str) -> bytes:
    """Decrypt, or raise InvalidTag if the key, nonce, box or context is wrong."""
    return AESGCM(key).decrypt(nonce, box, context.encode())


class KeyService:
    """Master keys by version. Wraps and unwraps data keys, and writes an audit log."""

    def __init__(self):
        self._masters: dict[int, bytes] = {}
        self._disabled: set[int] = set()
        self.log: list[tuple[str, int, str]] = []
        self.current = 0
        self.rotate()

    def rotate(self) -> int:
        """Add a new master key version. Old versions stay, to open old envelopes."""
        self.current += 1
        self._masters[self.current] = AESGCM.generate_key(bit_length=256)
        return self.current

    def disable(self, version: int) -> None:
        self._disabled.add(version)

    def enable(self, version: int) -> None:
        self._disabled.discard(version)

    def destroy(self, version: int) -> None:
        if version == self.current:
            raise ValueError("rotate before you destroy the current version")
        del self._masters[version]

    def _master(self, version: int) -> bytes:
        if version in self._disabled:
            raise PermissionError(f"master key version {version} is disabled")
        if version not in self._masters:
            raise KeyError(f"master key version {version} is gone for good")
        return self._masters[version]

    def _wrap(self, data_key: bytes, context: str) -> dict:
        nonce, box = seal(self._master(self.current), data_key, context)
        return {"version": self.current, "nonce": nonce, "box": box}

    def new_data_key(self, context: str) -> tuple[bytes, dict]:
        """Return a fresh data key twice: in the clear, and wrapped by the master key."""
        data_key = AESGCM.generate_key(bit_length=256)
        self.log.append(("new_data_key", self.current, context))
        return data_key, self._wrap(data_key, context)

    def unwrap(self, wrapped: dict, context: str) -> bytes:
        self.log.append(("unwrap", wrapped["version"], context))
        return unseal(self._master(wrapped["version"]), wrapped["nonce"], wrapped["box"], context)

    def rewrap(self, wrapped: dict, context: str) -> dict:
        """Move a data key under the current master key. The caller never sees it."""
        self.log.append(("rewrap", wrapped["version"], context))
        data_key = unseal(self._master(wrapped["version"]), wrapped["nonce"],
                          wrapped["box"], context)
        return self._wrap(data_key, context)


def encrypt_object(service: KeyService, name: str, data: bytes) -> dict:
    """One fresh data key per object. The wrapped key is stored next to the data."""
    data_key, wrapped = service.new_data_key(name)
    nonce, box = seal(data_key, data, name)
    return {"wrapped": wrapped, "nonce": nonce, "box": box}


def decrypt_object(service: KeyService, name: str, envelope: dict) -> bytes:
    data_key = service.unwrap(envelope["wrapped"], name)
    return unseal(data_key, envelope["nonce"], envelope["box"], name)


def rewrap_all(service: KeyService, store: dict[str, dict]) -> dict[str, int]:
    """Bring every object under the current master key without touching its data."""
    keys_moved = 0
    for name, envelope in store.items():
        if envelope["wrapped"]["version"] != service.current:
            envelope["wrapped"] = service.rewrap(envelope["wrapped"], name)
            keys_moved += 1
    return {"keys_moved": keys_moved, "key_bytes": 32 * keys_moved,
            "data_bytes_left_alone": sum(len(e["box"]) for e in store.values())}


def fails_with(error, action, *args) -> bool:
    try:
        action(*args)
    except error:
        return True
    return False


def check():
    service = KeyService()
    texts = {f"train/{i}.csv": f"row {i},secret value".encode() for i in range(5)}
    store = {name: encrypt_object(service, name, data) for name, data in texts.items()}
    assert all(decrypt_object(service, n, store[n]) == texts[n] for n in store)

    # The tag adds 16 bytes, so a changed or swapped object is noticed.
    first, second = "train/0.csv", "train/1.csv"
    assert len(store[first]["box"]) == len(texts[first]) + 16
    damaged = dict(store[first], box=bytes([store[first]["box"][0] ^ 1]) + store[first]["box"][1:])
    assert fails_with(InvalidTag, decrypt_object, service, first, damaged)
    assert fails_with(InvalidTag, decrypt_object, service, first, store[second])

    # After a rotation, old envelopes still open and new ones use the new version.
    service.rotate()
    assert decrypt_object(service, first, store[first]) == texts[first]
    late = encrypt_object(service, "late.csv", b"new")
    assert late["wrapped"]["version"] == 2

    # Disabling is a rehearsal: everything still under version 1 stops, and can come back.
    service.disable(1)
    assert fails_with(PermissionError, decrypt_object, service, first, store[first])
    service.enable(1)

    # Rewrap all but one object, then destroy version 1. The forgotten one is lost.
    forgotten = store.pop(second)
    boxes = {name: envelope["box"] for name, envelope in store.items()}
    report = rewrap_all(service, store)
    assert report["keys_moved"] == 4 and report["key_bytes"] == 128
    assert all(store[name]["box"] == boxes[name] for name in store)
    service.destroy(1)
    assert all(decrypt_object(service, n, store[n]) == texts[n] for n in store)
    assert fails_with(KeyError, decrypt_object, service, second, forgotten)
    return report


def main():
    report = check()
    print("all checks passed")
    print(report)


if __name__ == "__main__":
    main()
