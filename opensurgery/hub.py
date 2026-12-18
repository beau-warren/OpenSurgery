# Copyright 2026 @beau-warren
# SPDX-License-Identifier: Apache-2.0

import json
import os
import shutil
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path

from .storage import HOME, safe_name

os.environ.setdefault("HF_HOME", str(HOME / "hub"))
# The full-screen terminal owns progress rendering, including Xet transfers.
os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"

from huggingface_hub import CommitOperationAdd, HfApi, hf_hub_download, try_to_load_from_cache
from huggingface_hub.errors import RepositoryNotFoundError
from huggingface_hub.utils import validate_repo_id

ASSETS = {
    "config.json",
    "generation_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "added_tokens.json",
    "vocab.json",
    "vocab.txt",
    "merges.txt",
    "tokenizer.model",
    "spiece.model",
    "sentencepiece.bpe.model",
    "chat_template.jinja",
    "LICENSE",
    "LICENSE.md",
    "README.md",
    "model.safetensors.index.json",
}


def repo_id(value, kind="model"):
    prefix = "https://huggingface.co/" + ("datasets/" if kind == "dataset" else "")
    name = value.strip().removeprefix(prefix).strip("/")
    validate_repo_id(name)
    return name


@dataclass(frozen=True)
class Download:
    """The UI samples only the current file on each repaint, without a second transfer."""

    completed: int
    total: int
    size: int
    partial: Path | None

    def percent(self):
        if not self.total:
            return None
        received = 0
        if self.partial is not None:
            try:
                stat = self.partial.stat()
                received = min(self.size, stat.st_size, stat.st_blocks * 512)
            except OSError:
                # Cache hits and a completed file's atomic rename leave no partial file.
                pass
        return min(99, (self.completed + received) * 100 // self.total)


def snapshot(repo, token, revision=None, *, on_download=None):
    api = HfApi(token=token or False)
    info = api.model_info(repo, revision=revision, files_metadata=True)
    listed = {f.rfilename: f for f in info.siblings}

    def download(name):
        return Path(
            hf_hub_download(
                repo, name, revision=info.sha, token=token or False, cache_dir=HOME / "cache"
            )
        )

    names = ASSETS.intersection(listed)
    files = {}
    if "model.safetensors.index.json" in names:
        index_path = download("model.safetensors.index.json")
        files["model.safetensors.index.json"] = str(index_path)
        names.remove("model.safetensors.index.json")
        index = json.loads(index_path.read_text())
        shards = set(index["weight_map"].values())
    else:
        shards = {"model.safetensors"}
    if not shards or not all(
        safe_name(n) and n.endswith(".safetensors") and n in listed for n in shards
    ):
        raise ValueError("Expected a root-level safetensors causal language model")
    if "config.json" not in names:
        raise ValueError("Patient is missing config.json")
    names |= shards
    home_cache = HOME / "cache"
    home_cache.mkdir(parents=True, exist_ok=True)
    missing = {
        n
        for n in names
        if not isinstance(try_to_load_from_cache(repo, n, revision=info.sha, cache_dir=home_cache), str)
    }
    needed = sum(listed[n].size or 0 for n in missing)
    if needed > shutil.disk_usage(HOME).free:
        raise ValueError("Insufficient disk space for the pinned patient snapshot")
    completed = 0
    total = needed if all(listed[n].size is not None for n in missing) else 0
    # A Hub cache blob is named by its LFS digest or Git object ID. If no partial
    # file is available, progress still advances when each file finishes.
    blobs = home_cache / ("models--" + repo.replace("/", "--")) / "blobs"
    try:
        for name in sorted(names):
            item = listed[name]
            if on_download and name in missing:
                oid = getattr(getattr(item, "lfs", None), "sha256", None) or getattr(item, "blob_id", None)
                partial = blobs / (oid + ".incomplete") if safe_name(oid) else None
                on_download(Download(completed, total, item.size or 0, partial))
            files[name] = str(download(name))
            if name in missing:
                completed += item.size or 0
    finally:
        if on_download and missing:
            on_download(None)
    return info.sha, files


def dataset_view(endpoint, params, token):
    url = "https://datasets-server.huggingface.co/" + endpoint + "?" + urllib.parse.urlencode(params)
    headers = {"Authorization": "Bearer " + token} if token else {}
    with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=35) as res:
        return json.load(res)


def dataset_source(repo, token, choose_split=None):
    splits = dataset_view("splits", {"dataset": repo}, token)["splits"]
    for split in splits:
        if split["split"].lower() in ("train", "training"):
            return split
    if not splits:
        raise ValueError(f"The Hugging Face dataset viewer lists no readable splits for {repo}.")
    if choose_split:
        return choose_split(repo, splits, token)
    available = ", ".join(f"{s['config']}/{s['split']}" for s in splits)
    raise ValueError(f"{repo} has no training split. Available splits: {available}.")


def training_sample(repo, token, choose_split=None):
    source = dataset_source(repo, token, choose_split)
    params = {k: source[k] for k in ("dataset", "config", "split")}
    data = dataset_view("rows", {**params, "offset": 0, "length": 12}, token)
    return dict(**params, rows=[json.dumps(r["row"], ensure_ascii=False)[:2000] for r in data["rows"]])


def current_files(state):
    files = {k: Path(v) for k, v in state["files"].items()}
    for step in state["steps"]:
        files[step["shard"]] = Path(step["local"])
    return files


def publish(state, token, session_id):
    if not token:
        raise ValueError("Configure a write-capable Hugging Face token")
    api = HfApi(token=token)
    dest = state["output"]
    if dest.lower() == state["patient"].lower() or "/" not in dest:
        raise ValueError("Choose a new owner/model destination")
    marker_name = "opensurgery-checkpoint.json"
    marker = dict(
        session=session_id,
        base=state["patient"],
        base_revision=state["revision"],
        edits=[dict(edit=x["edit"], audit=x["audit"]) for x in state["steps"]],
    )
    try:
        info = api.model_info(dest)
    except RepositoryNotFoundError:
        api.create_repo(dest, private=True, exist_ok=False)
        info = api.model_info(dest)
    if not info.private:
        raise ValueError("The destination must be a private model repository")
    remote_names = {f.rfilename for f in info.siblings}
    if marker_name in remote_names:
        path = hf_hub_download(
            dest, marker_name, revision=info.sha, token=token, cache_dir=HOME / "cache"
        )
        previous = json.loads(Path(path).read_text())
        if previous == marker:
            if info.sha != state.get("published_revision"):
                (entry,) = api.get_paths_info(dest, [marker_name], revision=info.sha, expand=True)
                if not entry.last_commit or entry.last_commit.oid != info.sha:
                    raise ValueError("The remote model changed after this checkpoint was written")
            return info.sha
        if previous["session"] != session_id or info.sha != state.get("published_revision"):
            raise ValueError("The remote checkpoint belongs to another session or changed remotely")
    elif remote_names - {".gitattributes"}:
        raise ValueError("The destination already contains unrelated files")
    files = current_files(state)
    ops = [CommitOperationAdd(path_in_repo=n, path_or_fileobj=p) for n, p in files.items()]
    ops.append(CommitOperationAdd(path_in_repo=marker_name, path_or_fileobj=json.dumps(marker).encode()))
    return api.create_commit(
        repo_id=dest,
        operations=ops,
        parent_commit=info.sha,
        commit_message=f"OpenSurgery checkpoint after {len(marker['edits'])} edits",
    ).oid


def restore(state, token, *, on_download=None):
    needed = list(current_files(state).values()) + [Path(p) for p in state["files"].values()]
    missing = [p for p in needed if not p.is_file()]
    if not missing:
        return
    _, originals = snapshot(state["patient"], token, state["revision"], on_download=on_download)
    state["files"] = originals
    if all(p.is_file() for p in current_files(state).values()):
        return
    if not state.get("published_revision"):
        raise ValueError("A local edited shard is missing and no published checkpoint is recorded")
    _, checkpoint = snapshot(state["output"], token, state["published_revision"], on_download=on_download)
    from .weights import file_hash

    latest = {step["shard"]: step for step in state["steps"]}
    for shard, step in latest.items():
        if not Path(step["local"]).is_file():
            file = Path(checkpoint[shard])
            if file_hash(file) != step["audit"]["file_sha256"]:
                raise ValueError("Published checkpoint does not match the required edit")
            step["local"] = str(file)
