# Copyright 2026 @beau-warren
# SPDX-License-Identifier: Apache-2.0

"""Start a persistent, network-isolated CPU notebook or fall back to the numerical interpreter."""

import json
import os
import select
import shutil
import subprocess
import sys
import time
from pathlib import Path

import ml_dtypes
import numpy
import safetensors

from . import weights

MAX_MESSAGE = 2 << 20
MAX_READS = 128


def command(catalog, files, results):
    binary = shutil.which("bwrap")
    python = Path(sys.executable).resolve()
    if (
        not binary
        or not python.is_relative_to("/usr/bin")
        or not sys.platform.startswith("linux")
    ):
        raise OSError(
            "Bubblewrap and a system Python are required for the persistent notebook"
        )
    # No host root, home, credentials, model code, procfs or Python site directories.
    args = [
        binary,
        "--unshare-all",
        "--unshare-user",
        "--disable-userns",
        "--new-session",
        "--die-with-parent",
        "--cap-drop",
        "ALL",
        "--clearenv",
        "--ro-bind",
        "/usr/lib",
        "/usr/lib",
        "--symlink",
        "usr/lib",
        "/lib",
        "--ro-bind",
        str(python),
        str(python),
        "--dev",
        "/dev",
        "--size",
        str(16 << 20),
        "--tmpfs",
        "/tmp",
        "--setenv",
        "OPENBLAS_NUM_THREADS",
        "1",
        "--setenv",
        "OMP_NUM_THREADS",
        "1",
        "--setenv",
        "LANG",
        "C.UTF-8",
        "--chdir",
        "/tmp",
    ]
    if Path("/usr/lib64").is_dir():
        args.extend(
            [
                "--ro-bind",
                "/usr/lib64",
                "/usr/lib64",
                "--symlink",
                "usr/lib64",
                "/lib64",
            ]
        )
    # Debian's BLAS symlinks point into /etc/alternatives outside the sandbox.
    for library in ("libblas.so.3", "liblapack.so.3"):
        for link in Path("/etc/alternatives").glob(library + "-*"):
            target = link.resolve()
            if target.is_file() and target.is_relative_to("/usr/lib"):
                args.extend(["--ro-bind", str(target), "/math/" + library])
                break
    args.extend(["--setenv", "LD_LIBRARY_PATH", "/math"])
    for package in (numpy, ml_dtypes, safetensors):
        base = Path(package.__file__).resolve().parent
        for folder in (base, base.with_suffix(".libs")):
            if folder.is_dir():
                args.extend(["--ro-bind", str(folder), "/packages/" + folder.name])
    for file in ("kernel.py", "weights.py", "traces.py"):
        args.extend(
            [
                "--ro-bind",
                str(Path(__file__).resolve().with_name(file)),
                "/tools/" + file,
            ]
        )
    args.extend(["--ro-bind", str(results.resolve()), "/results"])
    shards = {}
    for entry in catalog.values():
        file = entry.get("file")
        if file not in files or not file.endswith(".safetensors"):
            continue
        if file not in shards:
            shards[file] = f"/model/{len(shards)}.safetensors"
            args.extend(
                ["--ro-bind", str(Path(files[file]).resolve(strict=True)), shards[file]]
            )
    args.extend(
        ["--remount-ro", "/", "--", str(python), "-I", "-B", "-S", "/tools/kernel.py"]
    )
    return args, weights.notebook_inventory(catalog, files, shards)


class Notebook:
    def __init__(self, catalog, files, results, practice):
        args, inventory = command(catalog, files, results)
        self.names = sorted(inventory)
        self.proc = subprocess.Popen(
            args,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            env={},
            cwd="/",
            bufsize=0,
        )
        try:
            if self.exchange(dict(inventory=inventory, practice=practice), 10) != {
                "ready": True
            }:
                raise ValueError("Unexpected notebook handshake")
        except BaseException:
            self.close()
            raise

    def close(self):
        self.proc.stdin.close()
        if self.proc.poll() is None:
            self.proc.kill()
        self.proc.wait(timeout=5)
        self.proc.stdout.close()

    def exchange(self, request, timeout=30, *, on_read=None):
        if on_read:
            request = dict(request, report_reads=MAX_READS)
        seen = set()
        data = memoryview(json.dumps(request, allow_nan=False).encode() + b"\n")
        if len(data) > MAX_MESSAGE:
            raise ValueError("Reduce notebook input size")
        reply = bytearray()
        received = 0
        end = time.monotonic() + timeout
        while True:
            left = end - time.monotonic()
            if left <= 0:
                raise TimeoutError("Notebook time limit")
            ready, write, _ = select.select(
                [self.proc.stdout], [self.proc.stdin] if data else [], [], left
            )
            if write:
                n = os.write(self.proc.stdin.fileno(), data[:4096])
                data = data[n:]
            if ready:
                part = os.read(self.proc.stdout.fileno(), 65536)
                received += len(part)
                if not part or received > MAX_MESSAGE:
                    raise ValueError("Notebook stopped or exceeded its output limit")
                reply.extend(part)
                while b"\n" in reply:
                    line, _, reply = reply.partition(b"\n")
                    if data:
                        raise ValueError("Malformed notebook result")
                    frame = json.loads(line)
                    if isinstance(frame, dict) and set(frame) == {"reading"}:
                        index = frame["reading"]
                        if (not on_read or len(line) > 64 or len(seen) >= MAX_READS
                                or type(index) is not int or not 0 <= index < len(self.names)
                                or index in seen):
                            raise ValueError("Invalid notebook read index")
                        seen.add(index)
                        on_read(self.names[index])
                        continue
                    if reply:
                        raise ValueError("Malformed notebook result")
                    return frame
