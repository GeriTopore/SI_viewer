"""What this computer can give the app: processors, memory, disk, graphics card.

On a cluster, what the job was given rather than the whole node."""

from __future__ import annotations

import functools
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path

import psutil

# The processors a batch job was given (PBS, Slurm).
JOB_CPUS = ("NCPUS", "SLURM_CPUS_PER_TASK")
CGROUP = Path("/sys/fs/cgroup")
# What a report of a problem needs the versions of.
PACKAGES = ("si-viewer", "hyperspy", "exspy", "rosettasciio", "pyxem", "kemstem", "rigidregistration", "numpy", "dask")


def cpus() -> int:
    """The processor threads the app may use."""
    n = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 1
    given = [int(v) for v in map(os.environ.get, JOB_CPUS) if v and v.isdigit() and int(v) > 0]
    return min([n, *given])


def _cgroup_memory(groups: str, root: Path = CGROUP) -> tuple[int, int] | None:
    """The smallest memory limit on this process and what is used of it
    (bytes), from ``/proc/self/cgroup``'s text; None without a limit."""
    found = []
    for line in groups.splitlines():
        number, controllers, path = line.split(":", 2)
        if number == "0" and not controllers:  # version 2
            base, limit, used = root, "memory.max", "memory.current"
        elif "memory" in controllers.split(","):
            base, limit, used = root / "memory", "memory.limit_in_bytes", "memory.usage_in_bytes"
        else:
            continue
        folder = base / path.strip("/")
        for group in (folder, *folder.parents):  # a limit on a parent holds too
            if not group.is_relative_to(base):
                break
            try:
                found.append((int((group / limit).read_text()), int((group / used).read_text())))
            except (OSError, ValueError):  # none here ("max")
                continue
    return min(found, default=None)


def memory() -> dict:
    """``total`` and ``free`` memory, and what the ``app`` uses (bytes)."""
    m = psutil.virtual_memory()
    total, free = m.total, m.available
    try:
        job = _cgroup_memory(Path("/proc/self/cgroup").read_text())
    except OSError:
        job = None
    if job and job[0] < total:
        total, free = job[0], min(free, max(0, job[0] - job[1]))
    return {"total": total, "free": free, "app": psutil.Process().memory_info().rss}


@functools.cache
def graphics() -> dict | None:
    """The first NVIDIA card's ``name`` and ``memory`` (bytes), if there is one."""
    flags = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
    try:
        done = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=5, creationflags=flags,
        )
        name, mib = done.stdout.splitlines()[0].rsplit(",", 1)
        return {"name": name.strip(), "memory": int(mib) << 20}
    except (OSError, subprocess.TimeoutExpired, IndexError, ValueError):
        return None


@functools.cache
def software() -> dict:
    """``os``, ``python`` and the ``versions`` of the packages installed."""
    from importlib.metadata import PackageNotFoundError, version

    versions = {}
    for name in PACKAGES:
        try:
            versions[name] = version(name)
        except PackageNotFoundError:
            pass
    mac = platform.mac_ver()[0]
    return {
        "os": f"macOS {mac}" if mac else f"{platform.system()} {platform.release()}",
        "python": platform.python_version(),
        "versions": versions,
    }


def info() -> dict:
    home = Path.home()
    disk = shutil.disk_usage(home)
    return {
        "cpus": cpus(),
        "cores": psutil.cpu_count(logical=False),
        "memory": memory(),
        "disk": {"name": home.drive or "/", "total": disk.total, "free": disk.free},
        "graphics": graphics(),
        **software(),
    }
