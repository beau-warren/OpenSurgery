"""Rental quotes, durable lease identity and the SSH transport on dedicated instances."""

import contextlib
import hashlib
import http.client
import ipaddress
import json
import math
import os
import re
import select
import shlex
import subprocess
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from concurrent.futures import ThreadPoolExecutor, wait
from pathlib import Path

from . import standby
from ._version import __version__
from .storage import SAVE_LOCK, record_error, safe_name, save

PACKAGE = Path(__file__).parent.resolve()
BASE = "https://cloud.lambda.com/api/v1/"
GIB = 1024**3
UPLOAD_INTERVAL = 30
UPLOAD_IDLE_SECONDS = 5 * 60
RECONNECT_DELAYS = (2, 5, 10, 20, 30)
DEFAULT_GPU_BUDGET = 5.00


def budget_usd(value):
    try:
        amount = float(value)
    except (ValueError, TypeError):
        amount = 0
    if (
        isinstance(value, bool)
        or not math.isfinite(amount)
        or amount <= 0
        or round(amount, 2) != amount
    ):
        raise ValueError("Enter a positive GPU budget in USD with at most two decimal places.")
    return amount


def rental_cost(lease):
    elapsed = max(0, time.time() - lease["started_at"])
    return elapsed, elapsed * lease["hourly_usd"] / 3600


def remaining_minutes(lease):
    remaining = lease["budget_usd"] - rental_cost(lease)[1]
    return max(0.0, remaining / lease["hourly_usd"] * 60)


def meter(lease):
    elapsed, cost = rental_cost(lease)
    hours, remainder = divmod(int(elapsed), 3600)
    minutes, seconds = divmod(remainder, 60)
    return (
        f"${lease['hourly_usd']:.2f}/h · {hours:02d}:{minutes:02d}:{seconds:02d} · "
        f"est. ${cost:.3f} / ${lease['budget_usd']:.2f} · ~{remaining_minutes(lease):.0f} min left"
    )


class Lambda:
    def __init__(self, key):
        if not key:
            raise ValueError("Configure a Lambda API key")
        self.key = key

    def request(self, route, payload=None):
        req = urllib.request.Request(
            BASE + route,
            headers={
                "Authorization": "Bearer " + self.key,
                "Content-Type": "application/json",
                "Accept": "application/json",
                "User-Agent": f"OpenSurgery/{__version__}",
            },
            data=json.dumps(payload).encode() if payload is not None else None,
        )
        with urllib.request.urlopen(req, timeout=35) as res:
            return json.load(res)

    def api(self, route, payload=None):
        return self.request(route, payload)["data"]

    def offers(self):
        return self.api("instance-types")

    def launch(self, quote, name, key):
        result = self.api(
            "instance-operations/launch",
            {
                "instance_type_name": quote["instance"],
                "region_name": quote["region"],
                "ssh_key_names": [key],
                "name": name,
                "quantity": 1,
            },
        )
        return result["instance_ids"][0]

    def terminate(self, ident):
        self.api("instance-operations/terminate", {"instance_ids": [ident]})

    def lookup(self, ident):
        try:
            return self.api("instances/" + ident)
        except urllib.error.HTTPError as error:
            if error.code != 404:
                raise
            return {"status": "terminated"}

    def named(self, name):
        route = "instances"
        matches = []
        seen = set()
        while True:
            page = self.request(route)
            matches.extend(
                i for i in page["data"] if i.get("name") == name and i["status"] != "terminated"
            )
            token = page.get("page_token")
            if not token:
                return matches
            if token in seen:
                raise ValueError("Lambda returned an inconsistent instance listing. Retry recovery.")
            seen.add(token)
            route = "instances?" + urllib.parse.urlencode({"page_token": token})


def comparison_requirements(size):
    """Reserve room for two resident models, two generation caches and the CUDA runtime."""
    return max(4, math.ceil(2 * size / GIB * 1.35 + 2)), math.ceil(35 + 2 * size / GIB)


def quotes(offers, files, mode, *, edits=(), minutes=15, transfer_mib_s=15):
    if not (0 < minutes <= 1440 and 0 < transfer_mib_s <= 10000):
        raise ValueError("Runtime and transfer speed must be positive and finite")
    size = sum(p.stat().st_size for p in files.values())
    # Inference holds the model plus caches on one GPU. Edits stream bounded blocks.
    inference = mode in ("evaluation", "baseline", "investigation", "surgery with replay")
    required = max(4, math.ceil(size / GIB * 1.35 + 2)) if inference else 4
    changed = sum(files[shard].stat().st_size for shard in edits)
    staged_bytes = size if mode in ("baseline", "investigation", "surgery with replay") else 2 * size
    storage = 35 + staged_bytes / GIB
    if mode == "comparison":
        required, storage = comparison_requirements(size)
    transferred = staged_bytes + (changed if mode in ("surgery", "surgery with replay") else 0)
    total_minutes = 8 + minutes + transferred / (transfer_mib_s * 1024**2 * 60)
    rows = []
    known = {"a10": 24, "a100": 40, "a6000": 48, "h100": 80, "gh200": 96, "h200": 141, "b200": 180}
    for name, offer in offers.items():
        t = offer["instance_type"]
        if t["specs"]["gpus"] != 1 or t.get("architecture", "x86_64") != "x86_64":
            continue
        desc = t.get("gpu_description", "") + " " + t["description"] + " " + name
        match = re.search(r"(\d+)\s*Gi?B", desc, re.I)
        gpu = (
            int(match[1])
            if match
            else next((known[k] for k in name.lower().split("_") if k in known), 0)
        )
        if gpu < required or t["specs"]["storage_gib"] < storage:
            continue
        rate = t["price_cents_per_hour"] / 100
        if not math.isfinite(rate) or rate <= 0:
            continue
        for region in offer["regions_with_capacity_available"]:
            rows.append(
                dict(
                    instance=name,
                    region=region["name"],
                    gpu_gb=gpu,
                    storage_gib=t["specs"]["storage_gib"],
                    hourly_usd=rate,
                    minutes=round(total_minutes, 2),
                    total_usd=round(rate * total_minutes / 60, 4),
                    transfer_mib_s=transfer_mib_s,
                    workload_minutes=minutes,
                    startup_minutes=8,
                    mode=mode,
                    timestamp=time.time(),
                )
            )
    return sorted(rows, key=lambda row: (row["total_usd"], -row["gpu_gb"], row["region"]))


STATUS_ERRORS = (OSError, http.client.HTTPException, json.JSONDecodeError)


def retryable_status_error(error):
    if isinstance(error, urllib.error.HTTPError):
        return error.code in (408, 429, 500, 502, 503, 504)
    return isinstance(error, STATUS_ERRORS)


def read_instance(client, ident, *, delays=(1, 2)):
    """Retry only provider status reads. A lost response to a launch is ambiguous."""
    for attempt in range(len(delays) + 1):
        try:
            return client.lookup(ident)
        except STATUS_ERRORS as error:
            if attempt == len(delays) or not retryable_status_error(error):
                raise
            time.sleep(delays[attempt])


def close_lease(session, state, cloud, timeout=180):
    lease = state.get("lease")
    if not lease:
        return
    ident = lease.get("id")
    if not ident:
        found = cloud.named(lease["name"])
        if len(found) != 1:
            raise ValueError(
                f"Launch outcome uncertain. Check Lambda for {lease['name']} and reconcile the rental."
            )
        ident = lease["id"] = found[0]["id"]

    def shutdown_status():
        record = read_instance(cloud, ident, delays=RECONNECT_DELAYS)
        if record.get("id", ident) != ident or (
            lease.get("name") and record.get("name", lease["name"]) != lease["name"]
        ):
            raise ValueError("Unexpected GPU identity during shutdown. Check Lambda.")
        return record["status"]

    try:
        status = shutdown_status()
        if status not in ("terminated", "terminating"):
            try:
                cloud.terminate(ident)
            except STATUS_ERRORS as error:
                # A lost acknowledgement may mean the request already succeeded.
                if not retryable_status_error(error):
                    raise
                status = shutdown_status()
                if status not in ("terminating", "terminated"):
                    raise
        if status != "terminated":
            state["gpu"] = "Terminating"
            save(session / "session.json", state)
            deadline = time.monotonic() + timeout
            while shutdown_status() != "terminated":
                if time.monotonic() >= deadline:
                    raise TimeoutError("Termination unconfirmed. Check Lambda or use /recover GPU.")
                time.sleep(3)
    except (OSError, http.client.HTTPException, ValueError, KeyError, RuntimeError) as error:
        record_error(session, "GPU shutdown", error)
        state["gpu"] = "Shutdown unconfirmed"
        save(session / "session.json", state)
        raise
    record_termination(session, state)


def record_termination(session, state):
    """Archive a confirmed shutdown while holding the session lock."""
    lease = state["lease"]
    if "started_at" in lease:
        elapsed, cost = rental_cost(lease)
        state.setdefault("rental_history", []).append(
            {**lease, "seconds": round(elapsed, 2), "estimated_usd": round(cost, 4)}
        )
    state["lease"], state["gpu"] = None, "Off"
    if standby.marker(lease):
        state["mode"] = "Surgery"
    save(session / "session.json", state)


class RentalBudget:
    """A single launch clock, even when the operator changes the spending limit."""

    def __init__(self, session, state, expire):
        self.path = session / "session.json"
        self.state = state
        self.lease = state["lease"]
        self.start = time.monotonic()
        self.expire = expire
        self.lock = threading.Lock()
        self.timer = None
        self.expired = False
        self.detached = False

    def deadline(self, amount):
        return self.start + 3600 * amount / self.lease["hourly_usd"]

    def arm(self, amount):
        def fire():
            with self.lock:
                if self.timer is not timer or self.expired or self.detached:
                    return
                self.expired = True
            self.expire()

        delay = min(threading.TIMEOUT_MAX, max(0, self.deadline(amount) - time.monotonic()))
        timer = threading.Timer(delay, fire)
        timer.daemon = True
        timer.start()
        return timer

    def start_watchdog(self):
        with self.lock:
            self.timer = self.arm(self.lease["budget_usd"])

    def change(self, value):
        amount = budget_usd(value)
        with SAVE_LOCK, self.lock:
            old = self.lease["budget_usd"]
            now = time.monotonic()
            if (
                not self.timer
                or self.expired
                or self.detached
                or now >= self.deadline(old)
                or self.state.get("lease") is not self.lease
                or self.state["gpu"] != "Running"
            ):
                raise ValueError("This rental is no longer available for budget changes.")
            if now >= self.deadline(amount) or amount <= rental_cost(self.lease)[1]:
                raise ValueError("Choose a total above current spend or pause to shut down.")
            if old == amount:
                return
            changes = [
                *self.lease.get("budget_changes", []),
                {"at": time.time(), "from_usd": old, "to_usd": amount},
            ]
            updated = dict(self.lease, budget_usd=amount, budget_changes=changes)
            replacement = self.arm(amount)
            try:
                save(self.path, dict(self.state, gpu_budget_usd=amount, lease=updated))
            except BaseException:
                replacement.cancel()
                raise
            self.state["gpu_budget_usd"] = amount
            self.lease.update(updated)
            self.timer.cancel()
            self.timer = replacement

    def detach(self, until, staged):
        with SAVE_LOCK, self.lock:
            remaining = self.deadline(self.lease["budget_usd"]) - time.monotonic()
            until = min(until, time.time() + remaining)
            if (
                not self.timer or self.expired or self.detached or until <= time.time()
                or self.state.get("lease") is not self.lease or self.state["gpu"] != "Running"
            ):
                raise ValueError("This GPU is no longer available to keep running.")
            standby.handoff(self.path.parent, self.state, until, staged)
            self.detached = True

    def close(self):
        with self.lock:
            timer, self.timer = self.timer, None
        if timer:
            timer.cancel()
            timer.join()


@contextlib.contextmanager
def monitored(session, state, cloud, on_limit, *, reconnect=False):
    """Transfer responsibility for shutdown only after the new timer is armed."""
    lease = state["lease"]

    def expire():
        try:
            if on_limit:
                on_limit()
        finally:
            try:
                cloud.terminate(lease["id"])
            except (OSError, RuntimeError, ValueError):
                # close_lease confirms termination or leaves recovery information.
                pass

    control = RentalBudget(session, state, expire)
    owned = not reconnect
    try:
        if reconnect:
            hold = standby.marker(lease)
            if not hold or hold["until"] <= time.time() or remaining_minutes(lease) <= 0:
                raise ValueError("The paused GPU deadline has passed. Check /recover GPU.")
            control.start -= rental_cost(lease)[0]
            control.start_watchdog()
            active = dict(lease)
            del active["standby"]
            save(session / "session.json", dict(state, lease=active, mode="GPU decision"))
            del lease["standby"]
            state["mode"] = "GPU decision"
            owned = True
        yield control
    except Exception as error:
        if state.get("gpu") == "Booting":
            record_error(session, "GPU startup", error)
        raise
    finally:
        control.close()
        if owned and not control.detached:
            close_lease(session, state, cloud)


@contextlib.contextmanager
def rental(session, state, cloud, quote, ssh_name, *, on_limit=None, on_budget=None,
           on_boot_retry=None):
    if state.get("lease"):
        raise ValueError("Recover the prior rental before launching")
    if time.time() - quote["timestamp"] > 300:
        raise ValueError("Refresh the expired quote before approval")
    name = "opensurgery-" + uuid.uuid4().hex[:20]
    budget = budget_usd(quote.get("budget_usd"))
    rate, estimate = quote.get("hourly_usd"), quote.get("total_usd")
    if (
        type(rate) not in (float, int)
        or not math.isfinite(rate)
        or rate <= 0
        or type(estimate) not in (float, int)
        or not 0 < estimate <= budget
    ):
        raise ValueError("The rental estimate exceeds the approved GPU budget or has an invalid rate.")
    lease = dict(name=name, started_at=time.time(), hourly_usd=rate, budget_usd=budget,
                 transfer_mib_s=quote.get("transfer_mib_s", 15))
    state.update(lease=lease, gpu="Booting")
    save(session / "session.json", state)
    with monitored(session, state, cloud, on_limit) as budget_control:
        try:
            ident = cloud.launch(quote, name, ssh_name)
        except urllib.error.HTTPError as error:
            if error.code in (400, 401, 403, 404, 422, 429):
                state.update(lease=None, gpu="Off")
                save(session / "session.json", state)
            raise
        state["lease"]["id"] = ident
        save(session / "session.json", state)
        budget_control.start_watchdog()
        deadline = time.monotonic() + 600
        failures = 0
        while time.monotonic() < deadline:
            if budget_control.expired:
                raise TimeoutError("GPU budget reached during startup")
            try:
                record = cloud.lookup(ident)
            except STATUS_ERRORS as error:
                if not retryable_status_error(error):
                    raise
                # Continue polling the original launch within its existing deadline.
                if failures == 0 and on_boot_retry:
                    on_boot_retry(error)
                failures += 1
                time.sleep(min(4 * failures, 16, max(0, deadline - time.monotonic())))
                continue
            failures = 0
            if record["status"] == "active" and record.get("ip"):
                break
            if record["status"] in ("unhealthy", "terminated", "terminating"):
                raise ValueError(f"Lambda reported {record['status']} during GPU startup.")
            time.sleep(4)
        else:
            raise TimeoutError("Lambda boot timed out")
        if budget_control.expired:
            raise TimeoutError("GPU budget reached during startup")
        state["gpu"] = "Running"
        save(session / "session.json", state)
        if on_budget:
            on_budget(budget_control)
        yield record


def final_answer(text):
    """Extract the final response from a patient reply, including older Qwen runs."""
    if not isinstance(text, str):
        return ""
    text = text.strip()
    if text.startswith("<think>"):
        text = text.partition("</think>")[2].strip()
    return text


def checked_answer(result):
    if not isinstance(result, dict):
        raise ValueError("Patient returned an invalid response")
    if result.get("finish_reason") == "length":
        count = result.get("generated_tokens")
        limit = f"{count}-token limit" if count else "output limit"
        raise ValueError(f"Patient reached the {limit} before finishing. Try a more focused question.")
    answer = final_answer(result.get("answer"))
    if result.get("finish_reason") != "stop" or not answer:
        raise ValueError("Patient stopped without a complete final answer.")
    return answer


def checked_comparison(result, experiment):
    """Only complete, replayable comparison records can be saved for resume."""
    from . import weights

    if not isinstance(result, dict):
        raise ValueError("Patient returned an invalid comparison")
    if result.get("error"):
        raise ValueError(f"Patient experiment failed · {result['error']}")
    region = (experiment or {}).get("region")
    if region is None:
        replies = result.get("answers")
        if not isinstance(replies, list) or len(replies) != 2:
            raise ValueError("Patient returned an incomplete comparison")
        answers = [checked_answer(reply) for reply in replies]
    elif not region or not experiment.get("screen"):
        raise ValueError("A regional scan requires an explicit screening scope")

    def magnitude(value):
        return type(value) in (int, float) and math.isfinite(value) and value >= 0

    screening = bool(experiment and experiment.get("screen"))
    if experiment and not screening:
        delta = result.get("max_abs_logit_delta")
        if not isinstance(delta, list) or len(delta) != 2 or not all(map(magnitude, delta)):
            raise ValueError("Missing or invalid next-token measurements")
        row = {"answers": answers, "max_abs_logit_delta": delta}
        edits = [part["edit"] for part in weights.parts(experiment) if "edit" in part]
        if edits:
            changed = result.get("changed_weights")
            if type(changed) is not int or not 0 <= changed <= sum(e["count"] for e in edits):
                raise ValueError("Invalid temporary weight change count")
            row["changed_weights"] = changed
            projected = {e["tensor"] for e in edits if e["op"] == "project_out"}
            if projected:
                hashes = result.get("projection_hashes")
                if (not isinstance(hashes, dict) or set(hashes) != projected
                        or not all(isinstance(h, str) and re.fullmatch("[0-9a-f]{64}", h)
                                   for h in hashes.values())):
                    raise ValueError("Missing projection checksums")
                row["projection_hashes"] = hashes
        return row

    traces = result.get("layer_rms")
    if (
        not isinstance(traces, list)
        or len(traces) != 2
        or not all(isinstance(t, list) and t and all(map(magnitude, t)) for t in traces)
        or len(traces[0]) != len(traces[1])
    ):
        raise ValueError("Missing or invalid paired activation traces")
    candidates = result.get("shortlist", result.get("candidates"))
    if not isinstance(candidates, list):
        raise ValueError("Missing activation candidates")
    kinds = ["head", "neuron"] * (4 if "shortlist" in result else 1)
    seen = set()
    best = {}
    for c in candidates:
        if (
            not isinstance(c, dict)
            or c.get("kind") not in kinds
            or not isinstance(c.get("projection"), str)
            or not c["projection"]
            or c["projection"] in seen
            or type(c.get("index")) is not int
            or c["index"] < 0
            or type(c.get("width")) is not int
            or c["width"] < 1
            or not magnitude(c.get("rms_difference"))
        ):
            raise ValueError("Invalid activation candidate")
        if screening:
            if region is not None and (
                c["projection"] not in region or c["index"] in region[c["projection"]]
            ):
                raise ValueError("Screen returned an unassigned or previously tested component")
            delta = c.get("screen_delta")
            if not isinstance(delta, list) or len(delta) != 2 or not all(map(magnitude, delta)):
                raise ValueError("Missing or invalid screening measurements")
        elif "screen_delta" in c:
            raise ValueError("Unexpected screening measurements")
        seen.add(c["projection"])
        kinds.remove(c["kind"])
        best.setdefault(c["kind"], c)
    if region is not None:
        return {"shortlist": candidates}
    row = {"answers": answers, "layer_rms": traces, "candidates": list(best.values())}
    if "shortlist" in result:
        row["shortlist"] = candidates
    return row


def fingerprints(raw, row):
    hashes = [r.get("token_sha256") for r in raw["answers"]]
    if not all(isinstance(h, str) and re.fullmatch("[0-9a-f]{64}", h) for h in hashes):
        raise ValueError("Missing generated-token fingerprints. Rebuild the research worker.")
    return dict(row, token_sha256=hashes, runtime=raw.get("runtime", {}))


def matches(original, other):
    return bool(original.get("token_sha256")) and all(
        original.get(k) == other.get(k) for k in ("token_sha256", "answers", "runtime")
    )


class Measurements:
    """One loaded patient. Only immutable experiments share a generation batch."""

    def __init__(self, request, *, protocol=1):
        self.request = request
        self.protocol = protocol

    def __call__(self, prompts, experiment, *, serial=False):
        payload = {"prompts": prompts, "experiment": experiment}
        if serial:
            payload["serial"] = True
        return checked_comparison(self.request(payload), experiment)

    def serial(self, prompts, experiment):
        raw = self.request({"prompts": prompts, "experiment": experiment, "serial": True})
        row = checked_comparison(raw, experiment)
        return dict(fingerprints(raw, row), decoding="greedy, batch 1")

    def forward(self, spec):
        from . import traces

        result = self.request({"forward": spec})
        if not isinstance(result, dict) or result.get("error"):
            raise RuntimeError("Research worker failed. Check the GPU and resume from the last saved pass.")
        if "unavailable" in result:
            raise ValueError(str(result["unavailable"])[:300])
        sides = ("original", "edited") if spec["model"] == "both" else (spec["model"],)
        for side in sides:
            rows = result.get(side)
            if not isinstance(rows, list) or len(rows) != len(spec["inputs"]):
                raise ValueError("Incomplete forward measurement")
            for row in rows:
                if not isinstance(row, dict):
                    raise ValueError("Invalid forward measurement")
                if spec["type"] == "generate":
                    if (row.get("finish_reason") not in ("stop", "length")
                            or not isinstance(row.get("answer"), str)
                            or type(row.get("generated_tokens")) is not int
                            or not re.fullmatch("[a-f0-9]{64}", str(row.get("token_sha256")))):
                        raise ValueError("Incomplete generation data")
                elif (not row.get("token_logprobs") or len(row["token_logprobs"]) + 1 != len(row.get("token_ids", []))
                      or not isinstance(row.get("mean_logprob"), (int, float))):
                    raise ValueError("Incomplete token scores")
                if "activations" in spec:
                    traces.vectors(row, spec["activations"], spec["type"] == "generate")
        if "edited" in sides and type(result.get("changed_weights")) is not int:
            raise ValueError("Missing draft change count")
        json.dumps(result, allow_nan=False)
        return result

    def patch(self, prompts, spec):
        result = self.request({"prompts": prompts, "patch": spec})
        if isinstance(result, dict) and isinstance(result.get("unavailable"), str):
            return {"unavailable": result["unavailable"][:300]}
        if (not isinstance(result, dict) or result.get("restored") is not True
                or result.get("projection") != spec["projection"] or result.get("index") != spec["index"]
                or result.get("kind") not in ("head", "neuron")
                or not isinstance(result.get("labels"), list) or len(result["labels"]) != 2
                or not isinstance(result.get("directions"), list) or len(result["directions"]) != 2):
            raise ValueError("Incomplete activation patch or failed restoration")
        for row in result["directions"]:
            if (not isinstance(row, dict)
                    or not all(type(row.get(k)) in (int, float) and math.isfinite(row[k])
                               for k in ("before", "after", "delta"))
                    or not math.isclose(row["after"] - row["before"], row["delta"])
                    or not isinstance(row.get("attention"), list) or len(row["attention"]) > 8
                    or any(not isinstance(a, dict) or type(a.get("position")) is not int
                           or not isinstance(a.get("token"), str) or type(a.get("mass")) not in (int,float)
                           or not 0 <= a["mass"] <= 1 for a in row["attention"])):
                raise ValueError("Invalid activation patch measurements")
        return result

    def parallel(self, tasks, *, verify=False):
        from . import weights

        if any(
            t and not t.get("screen") and any("edit" in p for p in weights.parts(t)) for _, t in tasks
        ):
            raise ValueError("Weight changes must run in isolation")
        result = self.request(
            {"parallel_masks": [{"prompts": prompts, "experiment": test} for prompts, test in tasks]}
        )
        if not isinstance(result, dict) or result.get("error"):
            detail = result.get("error") if isinstance(result, dict) else "invalid response"
            raise ValueError(f"Patient batch failed · {detail}")
        rows, sizes = result.get("results"), result.get("sizes")
        if (
            not isinstance(rows, list)
            or not 1 <= len(rows) <= len(tasks)
            or not isinstance(sizes, list)
            or any(type(n) is not int or n < 1 for n in sizes)
            or sum(sizes) != 2 * len(rows)
        ):
            raise ValueError("Invalid patient batch size")
        checked = [checked_comparison(row, tasks[i][1]) for i, row in enumerate(rows)]
        if verify:
            checked = [fingerprints(raw, row) for raw, row in zip(rows, checked, strict=True)]
        return checked, sizes

    def matched_masks(self, tasks, baselines):
        """Accept parallel masks only if unmasked decoding replicates the serial baselines."""
        clean, sizes = self.parallel([(p, None) for p, _ in tasks], verify=True)
        if all(matches(baselines[i], row) for i, row in enumerate(clean)):
            masked, actual = self.parallel(tasks, verify=True)
            if sizes == actual:
                return [dict(r, decoding="batch control matched", sizes=sizes) for r in masked], sizes
        return [self.serial(*t) for t in tasks[:len(clean)]], [1] * (2 * len(clean))


def comparison_events(pipe):
    """Stream newline-delimited messages, including several arriving in one SSH read."""
    pending = bytearray()
    while True:
        if not select.select([pipe], [], [], 600)[0]:
            raise TimeoutError("Comparison worker timed out")
        chunk = os.read(pipe.fileno(), 65536)
        if not chunk:
            raise RuntimeError("Comparison worker stopped before completing both answers")
        pending.extend(chunk)
        if len(pending) > 4 * 1024**2:
            raise ValueError("Comparison response exceeded the message limit")
        while (end := pending.find(b"\n")) >= 0:
            event = json.loads(pending[:end])
            del pending[:end+1]
            if not isinstance(event, dict):
                raise ValueError("Invalid comparison worker message")
            if event.get("error") == "out_of_memory":
                raise ValueError("Both patients could not fit in GPU memory. Choose a larger GPU.")
            if event.get("error"):
                raise ValueError("GPU comparison failed. Check both checkpoints and GPU capacity.")
            yield event


class ComparisonChat:
    """One shared user prompt and two independent, in-memory conversation histories."""
    def __init__(self, send, events):
        self.send = send
        self.events = events
        self.reset()

    def reset(self):
        self.histories = {"original": [], "edited": []}

    def ask(self, prompt, update):
        self.send({"prompt": prompt, "histories": self.histories})
        partial = {"original": "", "edited": ""}
        last = 0
        for event in self.events:
            if "results" in event:
                results = event["results"]
                break
            side = event.get("side")
            if not isinstance(side, str) or side not in partial or not isinstance(event.get("delta"), str):
                raise ValueError("Unexpected comparison response")
            partial[side] += event["delta"]
            now = time.monotonic()
            if now - last >= 0.10:
                update(*(final_answer(text) for text in partial.values()))
                last = now
        else:
            raise RuntimeError("Comparison worker disconnected")
        if not isinstance(results, dict) or results.keys() != self.histories.keys():
            raise ValueError("Missing one side of the comparison")
        answers = {}
        complete = True
        for side in self.histories:
            result = results[side]
            if not isinstance(result, dict) or result.get("finish_reason") not in ("stop", "length"):
                raise ValueError("Incomplete comparison response")
            answer = final_answer(result.get("answer"))
            if result["finish_reason"] == "length":
                complete = False
                answer = (answer + "\n[Output limit reached]").strip()
            elif not answer:
                complete = False
                answer = "[No final answer]"
            answers[side] = answer
        if complete:
            for side, history in self.histories.items():
                history.extend([{"role": "user", "content": prompt},
                                {"role": "assistant", "content": answers[side]}])
                del history[:-12]
        return answers["original"], answers["edited"], complete


class UploadStalled(TimeoutError):
    """No movement on the SSH stream, including the final write acknowledgement."""


class PatientConnectionLost(RuntimeError):
    """The read-only patient stream ended without returning a complete response."""


class SSHDisconnected(RuntimeError):
    """OpenSSH could not maintain the connection to the worker."""


class Remote:
    def __init__(self, record, session, identity, *, on_upload=None):
        self.session = session
        self.instance_id = record["id"]
        self.on_reconnect = None
        ip = ipaddress.ip_address(record["ip"])
        if ip.version != 4:
            raise ValueError("This worker transport requires an IPv4 instance")
        self.host = f"ubuntu@{ip}"
        self.opts = [
            "-o",
            "BatchMode=yes",
            "-o",
            "IdentitiesOnly=yes",
            "-o",
            "ForwardAgent=no",
            "-o",
            "ConnectTimeout=12",
            "-o",
            "ServerAliveInterval=15",
            "-o",
            "ServerAliveCountMax=3",
            "-o",
            "StrictHostKeyChecking=accept-new",
            "-o",
            "UserKnownHostsFile=" + str(session / ("known_hosts-" + record["id"])),
            "-i",
            str(identity),
        ]
        self.root = "/home/ubuntu/opensurgery"
        self.timeout = 1800
        self.docker = ["docker"]
        self.on_upload = on_upload
        self.file_number = self.file_count = None

    def run(self, args, data=None, timeout=None):
        result = subprocess.run(
            ["ssh", *self.opts, self.host, shlex.join([str(a) for a in args])],
            input=data,
            text=True,
            capture_output=True,
            timeout=timeout or self.timeout,
        )
        if result.returncode:
            command = args[2:] if args[:2] == ["sudo", "-n"] else args
            label = " ".join(command[:2]) if command[0] == "docker" else command[0]
            if result.returncode == 255:
                raise SSHDisconnected(f"Remote {label} lost its SSH connection.")
            raise RuntimeError(f"Remote {label} failed ({result.returncode}): " + result.stderr[-600:])
        return result.stdout

    def copy(self, path, name, *, receive=False):
        if not all(safe_name(part) for part in name.split("/")):
            raise ValueError("Invalid transfer name")
        if not receive and not name.startswith("build/"):
            self._send_model_file(path, self.root + "/" + name)
            return
        remote = self.host + ":" + self.root + "/" + name
        pair = [remote, str(path)] if receive else [str(path), remote]
        subprocess.run(["scp", "-q", *self.opts, *pair], check=True, timeout=self.timeout)

    def _send_model_file(self, path, target):
        # The SSH pipe applies backpressure when the link stalls. This clock is
        # independent of both total file duration and the UI's remote stat calls.
        size = path.stat().st_size
        dest = shlex.quote(target)
        command = f'cat > {dest} && test "$(stat -c %s -- {dest})" = {size}'
        sent = 0
        started = time.monotonic()
        deadline = started + UPLOAD_IDLE_SECONDS
        with path.open("rb") as source, subprocess.Popen(
            ["ssh", *self.opts, "-T", self.host, command],
            stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, bufsize=0,
        ) as proc:
            try:
                fd = proc.stdin.fileno()
                os.set_blocking(fd, False)
                while chunk := source.read(1024 * 1024):
                    data = memoryview(chunk)
                    while data:
                        remaining = deadline - time.monotonic()
                        if remaining <= 0 or not select.select([], [fd], [], remaining)[1]:
                            raise UploadStalled("Model upload stalled. No data moved for five minutes.")
                        try:
                            written = os.write(fd, data)
                        except BlockingIOError:
                            continue
                        if written:
                            sent += written
                            deadline = time.monotonic() + UPLOAD_IDLE_SECONDS
                            data = data[written:]
                proc.stdin.close()
                try:
                    status = proc.wait(timeout=max(0, deadline - time.monotonic()))
                except subprocess.TimeoutExpired:
                    raise UploadStalled("The GPU did not confirm the file within five minutes.") from None
                if status or sent != size:
                    raise RuntimeError(f"Model upload failed (SSH exit {status}). Check the GPU connection.")
            except BaseException as error:
                if proc.poll() is None:
                    proc.kill()
                if isinstance(error, Exception):
                    record_error(
                        self.session, "upload confirmation" if sent == size else "model upload", error,
                        file_number=self.file_number, file_count=self.file_count,
                        bytes_sent=sent, file_bytes=size, elapsed_seconds=int(time.monotonic() - started),
                        timeout_seconds=UPLOAD_IDLE_SECONDS if isinstance(error, UploadStalled) else None,
                        exit_code=proc.returncode,
                    )
                raise

    def prepare(self):
        try:
            self._prepare()
        except Exception as error:
            record_error(self.session, "GPU worker setup", error)
            raise

    def _prepare(self):
        deadline = time.monotonic() + 120
        while True:
            try:
                self.run(
                    [
                        "mkdir",
                        "-p",
                        self.root + "/build",
                        self.root + "/current",
                        self.root + "/original",
                    ]
                )
                break
            except RuntimeError:
                if time.monotonic() >= deadline:
                    raise
                time.sleep(3)
        self.docker = self.docker_command()
        for file in ("Dockerfile.patient", "patient.py", "weights.py", "probes.py", "traces.py"):
            self.copy(PACKAGE / file, "build/" + file)
        self.run(
            [
                *self.docker,
                "build",
                "-t",
                "opensurgery-worker",
                "-f",
                self.root + "/build/Dockerfile.patient",
                self.root + "/build",
            ]
        )

    def docker_command(self):
        probe = ["info", "--format", "{{.ServerVersion}}"]
        try:
            self.run(["docker", *probe], timeout=30)
            return ["docker"]
        except RuntimeError as error:
            message = str(error).casefold()
            socket_error = "docker.sock" in message or "docker daemon socket" in message
            if "permission denied" not in message or not socket_error:
                raise
        # Some Lambda images restrict the daemon socket to the docker group.
        docker = ["sudo", "-n", "docker"]
        self.run([*docker, *probe], timeout=30)
        return docker

    def verify_checkpoint(self, files):
        """Check the retained worker against the exact local checkpoint before reuse."""
        if not files or not all(safe_name(name) for name in files):
            raise ValueError("Invalid checkpoint file list")
        paths = [self.root + "/current/" + name for name in files]
        lines = self.run(["sha256sum", "--", *paths]).splitlines()
        for path, local, line in zip(paths, files.values(), lines, strict=True):
            blob = local.resolve()
            if blob.parent.name == "blobs" and re.fullmatch("[a-f0-9]{64}", blob.name):
                digest = blob.name
            else:
                with local.open("rb") as source:
                    digest = hashlib.file_digest(source, "sha256").hexdigest()
            if line.split() != [digest, path]:
                raise ValueError("GPU checkpoint differs from the saved files. Use /recover GPU.")

    def _upload_files(self, files, folder):
        sizes = {name: path.stat().st_size for name, path in files.items()}
        total = sum(sizes.values())
        completed = 0
        next_update = time.monotonic() + UPLOAD_INTERVAL
        with ThreadPoolExecutor(max_workers=1) as pool:
            for self.file_number, (name, path) in enumerate(files.items(), 1):
                target = folder + "/" + name
                transfer = pool.submit(self.copy, path, target)
                while not wait([transfer], timeout=max(0, next_update - time.monotonic())).done:
                    next_update += UPLOAD_INTERVAL
                    # Count bytes that have reached the GPU, including the in-flight shard.
                    try:
                        size = self.run(
                            ["stat", "-c", "%s", self.root + "/" + target], data="", timeout=8
                        )
                        partial = min(sizes[name], max(0, int(size)))
                    except (OSError, RuntimeError, ValueError, subprocess.TimeoutExpired):
                        # A missed progress sample must not interrupt the transfer.
                        continue
                    percent = (completed + partial) * 100 // max(1, total)
                    self.on_upload(min(99, percent))
                transfer.result()
                completed += sizes[name]

    def stage(self, files, folder="current"):
        self.file_count = len(files)
        try:
            if self.on_upload:
                self.on_upload(0)
                self._upload_files(files, folder)
                self.on_upload(100)
            else:
                for self.file_number, (name, path) in enumerate(files.items(), 1):
                    self.copy(path, folder + "/" + name)
            self.run(["chmod", "-R", "u+rwX,go+rX", self.root + "/" + folder])
        except Exception as error:
            record_error(self.session, "model upload", error)
            raise
        finally:
            self.file_number = self.file_count = None
            if self.on_upload:
                self.on_upload(None)

    def container(self, folder, script, write=False, *, comparison=False, name=None):
        mount = self.root + "/" + folder + ":/patient:" + ("rw" if write else "ro")
        args = [
            *self.docker,
            "run",
            "--rm",
            "-i",
            "--network=none",
            "--read-only",
            "--cap-drop=ALL",
            "--security-opt=no-new-privileges",
            "--pids-limit=128",
            "--tmpfs=/tmp:rw,noexec,nosuid,size=256m",
            "--gpus=all",
            "--mount",
            "type=tmpfs,destination=/run",
            "-v",
            mount,
        ]
        if name:
            args.extend(["--name", name])
        if comparison:
            if write or script != "patient.py" or folder != "current":
                raise ValueError("Comparison requires read-only original and edited checkpoints")
            args.extend(["-v", self.root + "/original:/original:ro"])
        if write:
            args += ["--user", self.run(["id", "-u"]).strip() + ":" + self.run(["id", "-g"]).strip()]
        else:
            args += ["--user", "65534:65534"]
        return args + ["--entrypoint", "python", "opensurgery-worker", "/opt/opensurgery/" + script]

    def edit(self, shard, edit, destination):
        result = self.run(
            self.container("current", "weights.py", write=True),
            json.dumps({"file": "/patient/" + shard, "edit": edit}),
        )
        self.copy(destination, "current/" + shard, receive=True)
        return json.loads(result)

    @contextlib.contextmanager
    def _patient_process(self, args):
        with subprocess.Popen(
            ["ssh", *self.opts, self.host, shlex.join(args)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
        ) as proc:
            try:
                yield proc
            finally:
                with contextlib.suppress(BrokenPipeError, ConnectionResetError):
                    proc.stdin.close()
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    proc.kill()

    @contextlib.contextmanager
    def comparison(self):
        args = self.container("current", "patient.py", comparison=True) + ["--compare"]
        with self._patient_process(args) as proc:
            events = comparison_events(proc.stdout)
            if next(events).get("ready") is not True:
                raise ValueError("Both patients must be ready before comparison")

            def send(payload):
                proc.stdin.write(json.dumps(payload, allow_nan=False) + "\n")
                proc.stdin.flush()

            yield ComparisonChat(send, events)

    def recover_patient(self, client, lease, files, name):
        """Verify the original rental before replacing this read-only patient worker."""
        if lease["id"] != self.instance_id:
            raise RuntimeError("The GPU rental changed. Patient retry cancelled.")
        try:
            record = client.lookup(self.instance_id)
        except STATUS_ERRORS as error:
            if not retryable_status_error(error):
                raise
            raise PatientConnectionLost("Lambda status unavailable.") from error
        if (
            record.get("id") != self.instance_id or record.get("name") != lease["name"]
            or record.get("status") != "active" or f"ubuntu@{record.get('ip')}" != self.host
        ):
            raise RuntimeError("Lambda could not confirm the same active GPU. Patient retry cancelled.")
        # A retry requires the host key pinned during setup, even if the file vanished.
        self.opts = ["StrictHostKeyChecking=yes" if opt == "StrictHostKeyChecking=accept-new"
                     else opt for opt in self.opts]
        try:
            self.verify_checkpoint(files)
            # SSH can die minutes before Docker notices. Release only this stream's
            # disposable container so a second copy cannot consume the same VRAM.
            lookup = [*self.docker, "ps", "-aq", "--filter", f"name=^/{name}$"]
            if self.run(lookup, timeout=25).strip():
                try:
                    self.run([*self.docker, "stop", "--time", "5", name], timeout=25)
                except RuntimeError:
                    # The old worker can exit on its own between ps and stop.
                    if self.run(lookup, timeout=25).strip():
                        raise
        except (SSHDisconnected, subprocess.TimeoutExpired) as error:
            raise PatientConnectionLost("GPU unavailable during patient recovery.") from error
        except ValueError as error:
            # The notebook treats ValueError as a correctable input. A failed
            # integrity check must stop the stream before it can take more work.
            raise RuntimeError("The patient checkpoint could not be verified. Retry cancelled.") from error

    @contextlib.contextmanager
    def _patient_stream(self, script, timeout):
        name = "opensurgery-patient-" + uuid.uuid4().hex
        args = self.container("current", script, name=name)
        with contextlib.ExitStack() as stack:
            proc = stack.enter_context(self._patient_process(args))

            def request(payload):
                nonlocal proc
                message = json.dumps(payload, allow_nan=False) + "\n"
                wait = timeout
                spec = payload.get("forward")
                if spec and spec.get("type") == "generate":
                    rows = len(spec["inputs"]) * (2 if spec["model"] == "both" else 1)
                    wait = max(wait, 60 + rows * spec["max_tokens"] // 10)
                for attempt, delay in enumerate((0, *RECONNECT_DELAYS)):
                    if attempt:
                        try:
                            self.on_reconnect(name, attempt, delay)
                        except PatientConnectionLost:
                            continue
                        proc = stack.enter_context(self._patient_process(args))
                    try:
                        proc.stdin.write(message)
                        proc.stdin.flush()
                        if not select.select([proc.stdout], [], [], wait)[0]:
                            raise TimeoutError("Patient inference timed out")
                        line = proc.stdout.readline()
                        if line.endswith("\n"):
                            return json.loads(line)
                    except (BrokenPipeError, ConnectionResetError):
                        pass
                    stack.close()
                    if proc.returncode not in (0, 255, None):
                        error = RuntimeError(f"Patient worker exited with code {proc.returncode}.")
                        record_error(self.session, "patient worker", error, exit_code=proc.returncode)
                        raise error
                    error = PatientConnectionLost("Patient connection interrupted.")
                    record_error(self.session, "patient connection", error, exit_code=proc.returncode)
                    if not self.on_reconnect:
                        raise error
                raise PatientConnectionLost(
                    "Could not reconnect to the patient. Completed work is saved. Check Lambda and "
                    "your connection before continuing."
                )

            yield request

    @contextlib.contextmanager
    def interviews(self):
        """One request per completed batch, without any shared chat history."""
        with self._patient_stream("patient.py", 360) as request:
            def ask(prompts):
                replies = request({"prompts": prompts})
                if not isinstance(replies, list) or not 1 <= len(replies) <= len(prompts):
                    raise ValueError("Patient returned an invalid interview batch")
                return replies

            yield ask

    @contextlib.contextmanager
    def conversation(self, *, remember_history=True):
        history = []
        with self._patient_stream("patient.py", 180) as request:
            def ask(prompt):
                reply = checked_answer(request({"prompt": prompt, "history": history}))
                if remember_history:
                    history.extend(
                        [{"role": "user", "content": prompt}, {"role": "assistant", "content": reply}]
                    )
                    del history[:-12]
                return reply

            yield ask

    @contextlib.contextmanager
    def investigation(self):
        with self._patient_stream("probes.py", 360) as request:
            yield Measurements(request, protocol=2)

    def answers(self, folder, prompts, trace=False):
        result = self.run(
            self.container(folder, "patient.py"),
            "".join(
                json.dumps({"prompt": p, "trace": trace and i == 0}) + "\n"
                for i, p in enumerate(prompts)
            ),
        )
        answers = [json.loads(line) for line in result.splitlines()]
        if len(answers) != len(prompts):
            raise ValueError("Patient returned an incomplete batch")
        for result in answers:
            result["answer"] = checked_answer(result)
        return answers


def ssh_identity(cloud, home):
    folder = home / "ssh"
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    key = folder / "worker"
    if not key.exists():
        subprocess.run(["ssh-keygen", "-q", "-t", "ed25519", "-N", "", "-f", str(key)], check=True)
    public = key.with_suffix(".pub").read_text().split()
    name = "opensurgery-" + hashlib.sha256(public[1].encode()).hexdigest()[:16]
    registered = cloud.api("ssh-keys")
    existing = next((k for k in registered if k["name"] == name), None)
    if not existing:
        cloud.api("ssh-keys", {"name": name, "public_key": " ".join(public[:2])})
    elif existing.get("public_key", "").split()[:2] != public[:2]:
        raise ValueError("The registered Lambda SSH key differs from the local key")
    return name, key
