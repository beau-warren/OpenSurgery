# Copyright 2026 @beau-warren
# SPDX-License-Identifier: Apache-2.0

"""Install the official digest-verified release archive into the workspace."""

import hashlib
import json
import os
import platform
import shutil
import tarfile
import tempfile
import urllib.request
from pathlib import Path

RELEASE = "https://api.github.com/repos/OpenInterpreter/open-interpreter/releases/latest"


def latest():
    with urllib.request.urlopen(RELEASE, timeout=15) as response:
        return json.load(response)


def install(home):
    arch = {"aarch64": "aarch64", "x86_64": "x86_64"}[platform.machine()]
    release = latest()
    name = f"open-interpreter-package-{arch}-unknown-linux-musl.tar.gz"
    asset = next(a for a in release["assets"] if a["name"] == name)
    dest = home / "engine"
    dest.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest) as tmp:
        archive = Path(tmp) / "release.tgz"
        with (
            urllib.request.urlopen(asset["browser_download_url"], timeout=120) as src,
            archive.open("wb") as out,
        ):
            shutil.copyfileobj(src, out)
        with archive.open("rb") as src:
            digest = hashlib.file_digest(src, "sha256").hexdigest()
        if asset.get("digest") != "sha256:" + digest:
            raise ValueError("Open Interpreter release digest mismatch")
        unpack = Path(tmp) / "package"
        with tarfile.open(archive) as tar:
            tar.extractall(unpack, filter="data")
        matches = [p for p in unpack.rglob("interpreter") if p.is_file() and os.access(p, os.X_OK)]
        if len(matches) != 1:
            raise ValueError(f"Unexpected release layout ({len(matches)} interpreter executables)")
        folder = dest / digest
        relative = matches[0].relative_to(unpack)
        if not folder.exists():
            unpack.rename(folder)
        link = Path(tmp) / "interpreter"
        link.symlink_to((folder / relative).resolve())
        link.replace(dest / "interpreter")
        (dest / "version").write_text(release["tag_name"] + "\n")
    return dest / "interpreter"


if __name__ == "__main__":
    print(install(Path(".opensurgery")))
