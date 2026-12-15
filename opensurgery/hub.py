import json
import os
import shutil
import urllib.parse
import urllib.request
from pathlib import Path

from .storage import HOME, safe_name

os.environ.setdefault("HF_HOME", str(HOME / "hub"))

from huggingface_hub import CommitOperationAdd, HfApi, hf_hub_download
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


def snapshot(repo, token, revision=None):
    api = HfApi(token=token or False)
    info = api.model_info(repo, revision=revision, files_metadata=True)
    listed = {f.rfilename: f.size for f in info.siblings}

    def download(name):
        return Path(
            hf_hub_download(
                repo, name, revision=info.sha, token=token or False, cache_dir=HOME / "cache"
            )
        )

    names = ASSETS.intersection(listed)
    if "model.safetensors.index.json" in names:
        index = json.loads(download("model.safetensors.index.json").read_text())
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
    from huggingface_hub import try_to_load_from_cache

    needed = sum(
        listed[n] or 0
        for n in names
        if not isinstance(try_to_load_from_cache(repo, n, revision=info.sha, cache_dir=home_cache), str)
    )
    if needed > shutil.disk_usage(HOME).free:
        raise ValueError("Insufficient disk space for the pinned patient snapshot")
    files = {name: str(download(name)) for name in sorted(names)}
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


def restore(state, token):
    needed = list(current_files(state).values()) + [Path(p) for p in state["files"].values()]
    missing = [p for p in needed if not p.is_file()]
    if not missing:
        return
    _, originals = snapshot(state["patient"], token, state["revision"])
    state["files"] = originals
    if all(p.is_file() for p in current_files(state).values()):
        return
    if not state.get("published_revision"):
        raise ValueError("A local edited shard is missing and no published checkpoint is recorded")
    _, checkpoint = snapshot(state["output"], token, state["published_revision"])
    from .weights import file_hash

    latest = {step["shard"]: step for step in state["steps"]}
    for shard, step in latest.items():
        if not Path(step["local"]).is_file():
            file = Path(checkpoint[shard])
            if file_hash(file) != step["audit"]["file_sha256"]:
                raise ValueError("Published checkpoint does not match the required edit")
            step["local"] = str(file)
