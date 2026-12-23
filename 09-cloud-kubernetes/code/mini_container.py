"""A container from Linux parts, for lesson 9.4. This script has not been run yet.

WARNING: for a disposable Linux VM only. It runs as root and it is NOT a safe
sandbox: root inside is root outside, and no capability or system call is blocked.
Needs Linux with cgroup v2, Python 3.12+, and an unpacked root filesystem.

    sudo python3 code/mini_container.py ROOTFS [--cpus 0.5] [--memory-mb 64] -- /bin/sh
"""

import argparse
import ctypes
import os
import signal
import socket
import stat
import subprocess
import sys
import tempfile
from pathlib import Path

CGROUP_ROOT = Path("/sys/fs/cgroup")
PERIOD_US = 100_000

# From <sys/mount.h>
MS_NOSUID, MS_NODEV, MS_NOEXEC = 2, 4, 8
MS_REC, MS_PRIVATE = 16384, 1 << 18
MNT_DETACH = 2


def _check(result):
    if result != 0:
        code = ctypes.get_errno()
        raise OSError(code, os.strerror(code))


def mount(source, target, fstype, flags=0, options=None):
    libc = ctypes.CDLL(None, use_errno=True)
    libc.mount.argtypes = [ctypes.c_char_p] * 3 + [ctypes.c_ulong, ctypes.c_char_p]
    encoded = [None if x is None else os.fsencode(x) for x in (source, target, fstype, options)]
    _check(libc.mount(encoded[0], encoded[1], encoded[2], flags, encoded[3]))


def unmount(target):
    libc = ctypes.CDLL(None, use_errno=True)
    libc.umount2.argtypes = [ctypes.c_char_p, ctypes.c_int]
    _check(libc.umount2(os.fsencode(target), MNT_DETACH))


def cpu_max(cpus):
    """--cpus 0.5 becomes "50000 100000": 50 ms of CPU time in every 100 ms."""
    return f"{int(cpus * PERIOD_US)} {PERIOD_US}"


def make_cgroup(name, cpus, memory_mb, pids):
    (CGROUP_ROOT / "cgroup.subtree_control").write_text("+cpu +memory +pids")
    group = CGROUP_ROOT / name
    group.mkdir()
    (group / "cpu.max").write_text(cpu_max(cpus))
    (group / "memory.max").write_text(str(memory_mb * 1024 * 1024))
    swap = group / "memory.swap.max"
    if swap.exists():                       # absent if the kernel has no swap control
        swap.write_text("0")
    (group / "pids.max").write_text(str(pids))
    return group


def set_up_root(rootfs, work):
    """Give this process its own / : an overlay with the rootfs as read-only layer."""
    # Without this line our mounts would also appear on the host.
    mount(None, "/", None, MS_REC | MS_PRIVATE)

    for name in ("upper", "work", "merged"):
        (work / name).mkdir()
    merged = work / "merged"
    mount("overlay", merged, "overlay",
          options=f"lowerdir={rootfs},upperdir={work / 'upper'},workdir={work / 'work'}")

    # A fresh /proc, so that ps shows this PID namespace and not the host's.
    (merged / "proc").mkdir(exist_ok=True)
    mount("proc", merged / "proc", "proc", MS_NOSUID | MS_NODEV | MS_NOEXEC)

    (merged / "dev").mkdir(exist_ok=True)
    mount("tmpfs", merged / "dev", "tmpfs", MS_NOSUID, "mode=755")
    for name, minor in (("null", 3), ("zero", 5), ("urandom", 9)):
        device = merged / "dev" / name
        os.mknod(device, stat.S_IFCHR | 0o666, os.makedev(1, minor))
        device.chmod(0o666)                 # mknod is subject to the umask

    # Swap the root mount, then detach the old one so nothing can reach it.
    old = merged / ".old_root"
    old.mkdir()
    subprocess.run(["pivot_root", str(merged), str(old)], check=True)
    os.chdir("/")
    unmount("/.old_root")
    os.rmdir("/.old_root")


def container_main(rootfs, work, command):
    """Runs as PID 1 of the new PID namespace, and never returns."""
    try:
        socket.sethostname("mini")
        set_up_root(rootfs, work)
        # Ignored signals stay ignored after exec, so put the defaults back.
        signal.signal(signal.SIGINT, signal.SIG_DFL)
        signal.signal(signal.SIGPIPE, signal.SIG_DFL)
        env = {"PATH": "/usr/sbin:/usr/bin:/sbin:/bin", "HOME": "/root", "TERM": "xterm"}
        os.execvpe(command[0], command, env)
    except (OSError, subprocess.CalledProcessError) as error:
        print(f"container setup failed: {error}", file=sys.stderr, flush=True)
    os._exit(127)


def shell_code(wait_status):
    """Exit code as a shell shows it: 128 + signal number if a signal killed it."""
    code = os.waitstatus_to_exitcode(wait_status)
    return code if code >= 0 else 128 - code


def launcher_main(group, rootfs, work, command):
    """Joins the limits, makes the namespaces, starts PID 1, and never returns."""
    code = 126
    try:
        (group / "cgroup.procs").write_text("0")    # "0" means the writing process
        os.unshare(os.CLONE_NEWPID | os.CLONE_NEWNS | os.CLONE_NEWUTS
                   | os.CLONE_NEWNET | os.CLONE_NEWIPC)
        # unshare(NEWPID) does not move the caller. The next child becomes PID 1.
        child = os.fork()
        if child == 0:
            container_main(rootfs, work, command)
        print(f"PID on the host: {child}", file=sys.stderr, flush=True)
        code = shell_code(os.waitpid(child, 0)[1])
    except OSError as error:
        print(f"launcher failed: {error}", file=sys.stderr, flush=True)
    os._exit(code)


def run(rootfs, command, cpus, memory_mb, pids):
    group = make_cgroup(f"mini-{os.getpid()}", cpus, memory_mb, pids)
    signal.signal(signal.SIGINT, signal.SIG_IGN)    # Ctrl+C is for the container
    try:
        with tempfile.TemporaryDirectory(dir="/var/tmp", prefix="mini-") as work:
            launcher = os.fork()
            if launcher == 0:
                launcher_main(group, rootfs, Path(work), command)
            code = shell_code(os.waitpid(launcher, 0)[1])
        for name in ("memory.events", "cpu.stat"):
            print(f"--- {name}\n{(group / name).read_text()}", file=sys.stderr)
        return code
    finally:
        group.rmdir()


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("rootfs", type=Path)
    parser.add_argument("--cpus", type=float, default=0.5)
    parser.add_argument("--memory-mb", type=int, default=64)
    parser.add_argument("--pids", type=int, default=32)
    parser.add_argument("command", nargs="+")
    args = parser.parse_args()

    if sys.platform != "linux" or sys.version_info < (3, 12):
        sys.exit("This needs Linux and Python 3.12 or newer.")
    if os.geteuid() != 0:
        sys.exit("This needs root. Use a VM that you can throw away.")
    if not (CGROUP_ROOT / "cgroup.controllers").exists():
        sys.exit("This needs cgroup v2 mounted at /sys/fs/cgroup.")
    rootfs = args.rootfs.resolve()
    if not (rootfs / "bin").is_dir():
        sys.exit(f"{rootfs} does not look like a root filesystem.")
    sys.exit(run(rootfs, args.command, args.cpus, args.memory_mb, args.pids))


if __name__ == "__main__":
    main()
