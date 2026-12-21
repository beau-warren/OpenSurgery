import contextlib
import fcntl
import json
import os
import re
import tempfile
import threading
import time
import uuid
from pathlib import Path

ROOT = Path.cwd()
HOME = ROOT / ".opensurgery"
SAVE_LOCK = threading.RLock()
KEYS = {
    "GITHUB_TOKEN": ("GitHub", "GITHUB_KEY"),
    "WANDB_API_KEY": ("Weights & Biases",),
    "HF_TOKEN": ("Hugging Face", "HUGGINGFACE_KEY"),
    "LAMBDA_API_KEY": ("Lambda", "LAMBDA_KEY"),
    "OPENAI_API_KEY": ("OpenAI",),
    "GEMINI_API_KEY": ("Gemini",),
}


def write_file(path, data):
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as out:
        temp = Path(out.name)
        try:
            out.write(data)
            out.flush()
            os.fsync(out.fileno())
        except BaseException:
            temp.unlink(missing_ok=True)
            raise
    temp.replace(path)
    directory = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(directory)
    finally:
        os.close(directory)


def save(path, data):
    # The UI may update the rental cap while the worker saves a checkpoint.
    with SAVE_LOCK:
        write_file(path, (json.dumps(data, indent=2, allow_nan=False) + "\n").encode())


def read(path, default=None):
    try:
        return json.loads(path.read_text())
    except FileNotFoundError:
        return default


ERROR_METRICS = ("bytes_sent", "file_bytes", "elapsed_seconds", "exit_code", "timeout_seconds",
                 "errno", "status_code", "file_number", "file_count")


def recent_errors(session):
    path = (session or HOME) / "errors.json"
    try:
        if path.is_symlink() or path.stat().st_size > 256 * 1024:
            return []
        rows = read(path)
        if isinstance(rows, list):
            return [
                row for row in rows[-100:]
                if isinstance(row, dict)
                and all(isinstance(row.get(k), str) for k in ("utc", "stage", "error"))
                and all(type(row[k]) in (int, float) for k in ERROR_METRICS if k in row)
            ]
    except (OSError, ValueError):
        pass
    return []


def record_error(session, stage, error, **metrics):
    """Store only diagnostic fields. Exception text, arguments and locals can contain secrets."""
    try:
        if getattr(error, "_opensurgery_logged", False) or getattr(error.__cause__, "_opensurgery_logged", False):
            return
        row = dict(utc=time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime()),
                   stage=stage, error=type(error).__name__)
        trace = error.__traceback__
        while trace:
            code = trace.tb_frame.f_code
            if Path(code.co_filename).parent == Path(__file__).parent:
                row["location"] = f"{Path(code.co_filename).name}:{trace.tb_lineno} {code.co_name}"
            trace = trace.tb_next
        metrics.setdefault("exit_code", getattr(error, "returncode", None))
        metrics.setdefault("timeout_seconds", getattr(error, "timeout", None))
        metrics.setdefault("errno", getattr(error, "errno", None))
        metrics.setdefault("status_code", getattr(error, "code", None))
        for key in ERROR_METRICS:
            value = metrics.get(key)
            if type(value) in (int, float) and -10**18 < value < 10**18:
                row[key] = value
        with SAVE_LOCK:
            if session is not None and not session.is_dir():
                return
            path = (session or HOME) / "errors.json"
            save(path, [*recent_errors(session)[-99:], row])
            error._opensurgery_logged = True
    except Exception:
        # A full disk or a damaged log must never hide the original failure or block shutdown.
        pass


def credentials():
    path = ROOT / ".env"
    values = {}
    if path.exists():
        for line in path.read_text().splitlines():
            k, sep, v = line.partition("=")
            if sep and k.strip().isidentifier():
                values[k.strip()] = v.strip().strip("\"'")
    values.update(os.environ)
    for key, (_, *aliases) in KEYS.items():
        values[key] = next((values.get(k) for k in [key, *aliases] if values.get(k)), "")
    return values


def set_key(key, value):
    if key not in KEYS or any(c in value for c in "\r\n\0"):
        raise ValueError("Invalid credential")
    path = ROOT / ".env"
    HOME.mkdir(mode=0o700, parents=True, exist_ok=True)
    with (HOME / "credentials.lock").open("a") as guard:
        fcntl.flock(guard, fcntl.LOCK_EX)
        lines = path.read_text().splitlines() if path.exists() else []
        names = {key, *KEYS[key][1:]}
        existing = {line.partition("=")[0].strip() for line in lines}
        lines = [line for line in lines if line.partition("=")[0].strip() not in names]
        if value:
            # Also rotate aliases already in use by older Pi installations.
            lines.extend(f"{name}={value}" for name in sorted(names & (existing | {key})))
        write_file(path, ("\n".join(lines) + "\n").encode())


@contextlib.contextmanager
def session_registry():
    """Keep session creation out of the final shared-cache check and removal."""
    HOME.mkdir(mode=0o700, parents=True, exist_ok=True)
    with (HOME / "sessions.lock").open("a") as guard:
        fcntl.flock(guard, fcntl.LOCK_EX)
        yield


@session_registry()
def new_session(name, patient, output, surgeon, dataset, goal, *, gpu_budget_usd=None, reviewer_limit=None,
                research_passes=50):
    if not name.strip() or not goal.strip():
        raise ValueError("A session name and surgery goal are required")
    session = HOME / "sessions" / uuid.uuid4().hex
    session.mkdir(parents=True, mode=0o700)
    save(
        session / "session.json",
        dict(
            name=name,
            patient=patient,
            output=output,
            surgeon=surgeon,
            dataset=dataset,
            goal=goal,
            gpu_budget_usd=gpu_budget_usd,
            research_passes=research_passes,
            **({"reviewer_limit": reviewer_limit} if reviewer_limit is not None else {}),
            status="New",
            mode="Surgery",
            gpu="Off",
            steps=[],
            lease=None,
        ),
    )
    return session


@contextlib.contextmanager
def lock(session):
    with (session / ".lock").open("a") as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ValueError("Another operation is using this session") from None
        yield


def safe_name(name):
    return isinstance(name, str) and bool(re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9._-]{0,190}", name))
