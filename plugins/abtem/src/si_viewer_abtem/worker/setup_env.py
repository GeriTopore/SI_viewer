"""Create abTEM's environment: ``python -I setup_env.py <folder> <spec> <worker>``,
or add what it needs to compute on the GPU: ``python -I setup_env.py gpu
<folder> <worker> <spec> …``.

Standard library only. Writes progress as JSON lines. The folder is marked as
ours when made, so a folder that isn't is never replaced, and ``.ready`` is
written last, so an interrupted install doesn't count as installed.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import venv
from pathlib import Path

MARKER = ".si-viewer-abtem-env"
READY = ".ready"
# The GPU part: its mark, and NVIDIA's compiler laid out as numba looks for it.
GPU_READY = ".gpu-ready"
GPU_MEGABYTES = 1220  # downloaded, roughly
CUDA = "cuda"
# Share of the bar reached when pip starts installing what it downloaded.
DOWNLOADED = 0.75
INSTALLED = 0.92
# Packages abTEM brings in, roughly, for the bar while they are collected.
EXPECTED_PACKAGES = 60


def emit(**message) -> None:
    print(json.dumps(message), flush=True)


def python_in(folder: Path) -> Path:
    return folder / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def prepare(folder: Path) -> None:
    """An empty folder of ours at ``folder``."""
    if folder.exists() and any(folder.iterdir()):
        if not (folder / MARKER).is_file():
            raise SystemExit(f"{folder} is in use: not replacing it")
        shutil.rmtree(folder)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / MARKER).write_text("abTEM environment made by SI Viewer\n")


def install(python: Path, *specs: str, megabytes: float | None = None) -> None:
    """pip install ``specs``. Its progress is by packages, or by the size of
    the files when ``megabytes`` (their total) is given."""
    process = subprocess.Popen(
        [str(python), "-m", "pip", "install", "--no-input", "--disable-pip-version-check", *specs],
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace",
    )
    collected = 0
    fetched = 0.0
    problem = None
    for line in process.stdout:
        text = line.strip()
        file = re.match(r"(?:Downloading|Using cached) (?:\S*/)?([^\s/-]+)-\S+\.whl \(([\d.]+) MB\)", text)
        if megabytes and file:
            # Said when a file starts: the bar is at those before it.
            emit(progress=0.1 + (DOWNLOADED - 0.1) * min(1.0, fetched / megabytes), message=f"Downloading {file[1]} ({file[2]} MB)")
            fetched += float(file[2])
        elif text.startswith("Collecting ") and not megabytes:
            collected += 1
            fraction = 0.1 + (DOWNLOADED - 0.1) * min(1.0, collected / EXPECTED_PACKAGES)
            emit(progress=fraction, message=f"Downloading {re.split(r'[<>=!~;\[ ]', text.split()[1])[0]}")
        elif text.startswith("Installing collected packages"):
            emit(progress=DOWNLOADED, message="Installing packages")
        elif text.startswith("ERROR"):
            problem = problem or text
    if process.wait() != 0:
        raise SystemExit(problem or f"pip exited with code {process.returncode}")


def verify(python: Path, worker: str, command: str = "ping", problem: str = "abTEM doesn't start") -> dict:
    done = subprocess.run([str(python), "-I", worker, command], capture_output=True, text=True)
    if done.returncode != 0:
        lines = [x for x in done.stderr.splitlines() if x.strip()]
        raise SystemExit(f"{problem}: {lines[-1] if lines else done.returncode}")
    for line in reversed(done.stdout.splitlines()):
        try:
            return json.loads(line)["result"]
        except (ValueError, KeyError, TypeError):
            continue
    raise SystemExit(f"{problem}: no reply")


def lay_out_cuda(folder: Path) -> None:
    """NVIDIA's compiler, from the packages it was installed as, in ``cuda``
    of the environment, as numba looks for it there (``CUDA_HOME``)."""
    cuda = folder / CUDA
    shutil.rmtree(cuda, ignore_errors=True)
    source = next(iter(sorted(folder.glob("[Ll]ib*/**/site-packages/nvidia/cu13"))), None)
    if source is None:
        raise SystemExit("NVIDIA's libraries are missing after the install")
    if os.name != "nt":
        cuda.mkdir()
        (cuda / "nvvm").symlink_to(source / "nvvm")
        (cuda / "lib64").symlink_to(source / "lib")
        return
    for pattern, to in (
        ("bin/x86_64/nvrtc*.dll", "bin"), ("bin/x86_64/nvJitLink*.dll", "bin"), ("bin/x86_64/cudart*.dll", "bin"),
        ("bin/x86_64/nvvm*.dll", "nvvm/bin"), ("nvvm/libdevice/*.bc", "nvvm/libdevice"),
    ):
        (cuda / to).mkdir(parents=True, exist_ok=True)
        files = list(source.glob(pattern))
        if not files:
            raise SystemExit(f"NVIDIA's {pattern.rsplit('/', 1)[1]} is missing after the install")
        for file in files:
            shutil.copy2(file, cuda / to)


def add_gpu(folder: Path, worker: str, specs: list[str]) -> int:
    """Add the GPU libraries to abTEM's environment. If it fails, abTEM goes
    on computing on the processor as before."""
    if not (folder / READY).is_file():
        raise SystemExit("Install abTEM first")
    (folder / GPU_READY).unlink(missing_ok=True)
    python = python_in(folder)
    emit(progress=0.02, message="Looking up the GPU libraries")
    install(python, *specs, megabytes=GPU_MEGABYTES)
    emit(progress=INSTALLED, message="Trying the GPU")
    lay_out_cuda(folder)
    found = verify(python, worker, "gpu-ping", "The GPU doesn't work")
    (folder / GPU_READY).write_text(json.dumps(found))
    emit(progress=1.0, message="Ready", result=found)
    return 0


def main(argv: list[str]) -> int:
    if argv[0] == "gpu":
        return add_gpu(Path(argv[1]), argv[2], argv[3:])
    folder, spec, worker = Path(argv[0]), argv[1], argv[2]
    emit(progress=0.01, message="Creating the environment")
    prepare(folder)
    try:
        venv.create(folder, with_pip=True, symlinks=os.name != "nt")
        python = python_in(folder)
        emit(progress=0.1, message="Downloading abTEM")
        install(python, spec)
        emit(progress=INSTALLED, message="Starting abTEM")
        versions = verify(python, worker)
        (folder / READY).write_text(json.dumps(versions))
    except BaseException:
        shutil.rmtree(folder, ignore_errors=True)
        raise
    emit(progress=1.0, message="Ready", result=versions)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
