# Copyright 2026 @beau-warren
# SPDX-License-Identifier: Apache-2.0

"""Gemini text requests and one level of workbench-managed delegation."""

import json
import re
import subprocess
import tempfile
import urllib.error
import urllib.parse
import urllib.request

from . import regions, team
from .investigation import text_field
from .terminal import InputCancelled

API = "https://generativelanguage.googleapis.com/v1beta"


def text_model(name):
    return bool(re.fullmatch(r"gemini-[a-z0-9._-]+", name)) and not any(
        tag in name
        for tag in ("image", "audio", "embedding", "robotics", "tts", "live", "video", "computer-use")
    )


def api(key, resource, payload=None):
    if not key:
        raise team.ReviewError("Add a Gemini API key in /subscriptions or use a signed-in subscription.")
    request = urllib.request.Request(
        API + resource,
        data=json.dumps(payload).encode() if payload is not None else None,
        headers={"Content-Type": "application/json"},
    )
    request.add_unredirected_header("x-goog-api-key", key)
    try:
        with urllib.request.urlopen(request, timeout=360 if payload else 12) as response:
            return json.load(response)
    except urllib.error.HTTPError as error:
        with error:
            detail = error.read(8192).decode(errors="replace")
        raise team.review_error(
            [error.code, detail], team.ReviewError(f"Gemini request failed (HTTP {error.code}).")
        ) from None
    except OSError:
        raise team.ReviewError("Gemini connection failed or timed out.", retry=True) from None


def models(key):
    names = []
    token = ""
    seen = set()
    while True:
        query = {"pageSize": 1000}
        if token:
            query["pageToken"] = token
        page = api(key, "/models?" + urllib.parse.urlencode(query))
        for model in page["models"]:
            name = model["name"].removeprefix("models/")
            if "generateContent" in model.get("supportedGenerationMethods", []) and text_model(name):
                names.append(name)
        token = page.get("nextPageToken")
        if not token or token in seen:
            return names
        seen.add(token)


def generate(key, model, prompt):
    if not text_model(model):
        raise team.ReviewError("Choose a Gemini text model in /surgeon model.")
    response = api(
        key,
        f"/models/{model}:generateContent",
        {
            "contents": [{"role": "user", "parts": [{"text": prompt}]}],
            "generationConfig": {"responseMimeType": "application/json"},
        },
    )
    candidates = response.get("candidates") or []
    if not candidates:
        raise team.ReviewError("Gemini returned no candidate. Check the request and model.")
    answer = candidates[0]
    if answer.get("finishReason") != "STOP":
        if answer.get("finishReason") == "MAX_TOKENS":
            raise regions.InvalidReply(
                "Gemini hit the output limit. Return a shorter complete JSON object."
            )
        raise team.ReviewError("Gemini stopped before completing its reply.")
    return "".join(
        part.get("text", "")
        for part in answer.get("content", {}).get("parts", [])
        if not part.get("thought")
    )


def native(env, work, model, prompt):
    # Stream one request on stdin. Long evidence packets exceed the OS argument limit.
    if not text_model(model):
        raise team.ReviewError("Select a Gemini text model from the Antigravity catalog.")
    settings = {
        "permissions": {
            "deny": [
                "command(*)",
                "unsandboxed(*)",
                "read_file(*)",
                "write_file(*)",
                "read_url(*)",
                "execute_url(*)",
                "mcp(*)",
            ]
        }
    }
    message = {"event": "user", "message": {"content": prompt}}
    with tempfile.TemporaryDirectory(dir=work) as folder:
        try:
            result = subprocess.run(
                [
                    "agy",
                    "--mode",
                    "plan",
                    "--sandbox",
                    "--disable-slash-commands",
                    "--settings",
                    json.dumps(settings),
                    "--model",
                    model,
                    "--input-format",
                    "stream-json",
                    "--output-format",
                    "stream-json",
                ],
                cwd=folder,
                env=env,
                input=json.dumps(message) + "\n",
                text=True,
                capture_output=True,
                timeout=360,
            )
        except FileNotFoundError:
            raise team.ReviewError(
                "Install Antigravity CLI (agy) or select a Gemini API model."
            ) from None
        except subprocess.TimeoutExpired:
            raise team.ReviewError("Gemini timed out after six minutes.", retry=True) from None
    if result.returncode:
        raise team.review_error(
            result.stderr, team.ReviewError("Check Antigravity CLI, Gemini sign-in and model access.")
        )
    for line in reversed(result.stdout.splitlines()):
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(event, dict) and event.get("event") == "result":
            info = event.get("result") or {}
            if info.get("error") or info.get("status") in ("ERROR", "CANCELLED", "FAILED"):
                raise team.review_error(info, team.ReviewError("Gemini failed to complete the request."))
            if isinstance(info.get("response"), str):
                return info["response"]
    raise team.ReviewError("Gemini ended without a final response.", retry=True)


def consult(engine, tasks, limit):
    """Run only the lead's bounded assignments. No tool access or recursive delegation."""
    if (
        not isinstance(tasks, list)
        or not 1 <= len(tasks) <= limit
        or any(not isinstance(t, str) or not t.strip() or len(t) > 4000 for t in tasks)
        or len(set(tasks)) != len(tasks)
    ):
        raise team.ReviewError("Gemini returned invalid or duplicate specialist assignments.")
    jobs = [dict(id=i, task=t) for i, t in enumerate(tasks, 1)]
    queue = jobs.copy()

    def request(job):
        return regions.ask_specialist(
            engine,
            job,
            "Analyze only the assigned question and evidence. Never authorize changes. "
            'Return {"report":"findings, uncertainty and supporting evidence in at most 2000 characters"}.',
            {"assignment": job["task"]},
            lambda reply: {"report": text_field(reply, "report")},
        )

    def notify(active, queued):
        if engine.on_agents:
            started = len(jobs) - sum("failures" not in j for j in queue)
            engine.on_agents((active, started))

    regions.dispatch(engine, queue, request, engine.ui, notify, lambda: None, engine.adaptive)
    if engine.ui.paused.is_set():
        raise InputCancelled("Research paused")
    return [dict(task=j["task"], report=j.get("report"), skipped=j.get("skipped")) for j in jobs]
