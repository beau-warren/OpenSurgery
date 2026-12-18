# Copyright 2026 @beau-warren
# SPDX-License-Identifier: Apache-2.0

"""Local session removal. Only workbench-owned directories can be deletion targets."""

import re
import shutil
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

from . import hub, storage


def disk_size(folder):
    # Snapshot files are symlinks to the cache's blobs. Count each blob just once.
    return sum(p.stat().st_size for p in folder.rglob("*") if not p.is_symlink() and p.is_file())


def size_label(size):
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if size < 1024 or unit == "TiB":
            return f"{size:.1f} {unit}"
        size /= 1024


def check_session(session):
    if (
        session.parent != storage.HOME / "sessions"
        or not re.fullmatch("[0-9a-f]{32}", session.name)
        or session.resolve() != session
        or (session / "session.json").is_symlink()
        or (session / ".lock").is_symlink()
    ):
        raise ValueError("Select a local OpenSurgery session directory.")
    state = storage.read(session / "session.json")
    if not state:
        raise ValueError("This session is no longer available.")
    if state.get("lease") is not None or state.get("gpu", "Off") != "Off":
        raise ValueError("Finish the rental or use /recover GPU before deleting this session.")
    return state


@contextmanager
def locked_session(session):
    check_session(session)
    with storage.lock(session):
        yield check_session(session)


@dataclass(frozen=True)
class ModelCache:
    repo: str
    folder: Path
    size: int


def uses_model(state, repo, folder):
    if repo in (state.get("patient"), state.get("output")):
        return True
    paths = list(state.get("files", {}).values())
    paths.extend(step["local"] for step in state.get("steps", []) if step.get("local"))
    return any(Path(path).is_relative_to(folder) for path in paths)


def model_caches(session, state):
    """Return removable caches and reasons for retaining any shared models."""
    cache = storage.HOME / "cache"
    removable, kept = [], []
    if cache.resolve() != cache:
        return (), ["Keeping the model cache because it is a linked directory."]
    others = [
        storage.read(path)
        for path in session.parent.glob("*/session.json")
        if path.parent != session
    ]
    if validation := storage.read(storage.HOME / "validation" / "patient.json"):
        others.append(validation)
    repos = [state["patient"]]
    # A restored edited shard can also come from a downloaded private checkpoint.
    if state.get("published_revision") and state.get("output") != state["patient"]:
        repos.append(state["output"])
    for repo in repos:
        if hub.repo_id(repo) != repo:
            raise ValueError("Cannot identify the local model cache.")
        folder = cache / ("models--" + repo.replace("/", "--"))
        if folder.is_symlink() or not folder.is_dir():
            continue
        if repo != state["patient"] and not any(
            Path(step["local"]).is_relative_to(folder)
            for step in state.get("steps", [])
            if step.get("local")
        ):
            continue
        if any(uses_model(other, repo, folder) for other in others):
            kept.append(f"Keeping {repo} because another session uses it.")
        else:
            removable.append(ModelCache(repo, folder, disk_size(folder)))
    return tuple(removable), kept


def remove(session, selected):
    """Called under the session lock after explicit confirmation."""
    with storage.session_registry():
        state = check_session(session)
        if selected:
            available, _ = model_caches(session, state)
            if selected != available:
                raise ValueError("Model usage changed. Nothing deleted. Review the choices again.")
        shutil.rmtree(session)
        for model in selected:
            try:
                shutil.rmtree(model.folder)
            except OSError as error:
                raise ValueError(
                    f"Session deleted. Could not finish removing the local cache for {model.repo}."
                ) from error
