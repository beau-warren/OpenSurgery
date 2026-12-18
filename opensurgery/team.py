# Copyright 2026 @beau-warren
# SPDX-License-Identifier: Apache-2.0

"""One private Open Interpreter stdio server per Ultra request.

The exec JSON stream omits subAgentActivity on some models. The server emits
both the lead's activity items and individual subagent turn notifications.
"""

import asyncio
import json
import re

from ._version import __version__

DEFAULT_REVIEWERS = 4
MAX_REVIEWERS = 50


class ReviewError(ValueError):
    """A local diagnostic safe to display and save, never a raw provider response."""

    def __init__(self, message, *, retry=False, busy=False):
        super().__init__(message)
        self.retry = retry
        self.busy = busy


def review_error(error, fallback):
    # RPC errors and failed turns can contain nested HTTP / engine errors, including
    # request text. Only return known categories, even for unrecognized payloads.
    detail = json.dumps(error).lower()
    if re.search(
        r"\b40[13]\b|unauthorized|forbidden|authentication|not signed in|invalid_api_key", detail
    ):
        return ReviewError("Access denied. Check /surgeon subscriptions and model access.")
    if re.search(r"usage.?limit|insufficient_quota|quota exceeded", detail):
        return ReviewError("Subscription usage limit reached. Check the account allowance.")
    if re.search(r"\b413\b|context.?window|context.?length|input too long", detail):
        return ReviewError("Request exceeds the model context limit.")
    if re.search(r"\b429\b|rate.?limit|too many requests", detail):
        return ReviewError("Provider rate limit reached.", retry=True, busy=True)
    if re.search(r"\b(500|502|503|504|32001)\b|overload|serverbusy|server busy|capacity", detail):
        return ReviewError("Provider or engine temporarily unavailable.", retry=True, busy=True)
    if re.search(r"\b(400|404)\b|badrequest|invalid_request|model_not_found", detail):
        return ReviewError("Invalid request. Check the surgeon model and request settings.")
    if re.search(r"\b408\b|timeout|timed out|disconnect|connection|responsestream", detail):
        return ReviewError("Provider connection interrupted or timed out.", retry=True)
    return fallback


def reviewer_limit(value):
    text = str(value).strip()
    if text.isascii() and text.isdecimal() and len(text) <= 3 and int(text) <= MAX_REVIEWERS:
        return int(text)
    raise ValueError(f"Enter a whole number of subagents from 0 to {MAX_REVIEWERS}.")


class Subagents:
    def __init__(self, lead, notify):
        self.lead = lead
        self.notify = notify
        self.active = set()
        self.seen = set()
        self.last = None

    def observe(self, method, params):
        thread = params.get("threadId")
        item = params.get("item", {})
        if thread == self.lead:
            if method == "item/completed" and item.get("type") == "subAgentActivity":
                subagent = item["agentThreadId"]
                if item["kind"] == "started":
                    self.active.add(subagent)
                elif item["kind"] in ("interrupted", "completed"):
                    self.active.discard(subagent)
            elif method != "turn/started":
                return
        elif thread:
            # This process serves just one lead and its children. A follow-up
            # can start another turn on the same subagent without a new spawn.
            if method == "turn/started":
                self.active.add(thread)
            elif method in ("turn/completed", "thread/closed") or (
                method == "thread/status/changed" and params["status"]["type"] in ("idle", "systemError")
            ):
                self.active.discard(thread)
            else:
                return
        else:
            return
        self.seen.update(self.active)
        counts = len(self.active), len(self.seen)
        if self.last != counts and (self.seen or thread == self.lead):
            self.last = counts
            if self.notify:
                self.notify(counts)


async def exchange(process, cwd, model, prompt, notify):
    async def send(**message):
        process.stdin.write((json.dumps(message) + "\n").encode())
        await process.stdin.drain()

    await send(
        id=1,
        method="initialize",
        params={
            "clientInfo": {"name": "opensurgery", "version": __version__},
            "capabilities": {"experimentalApi": True},
        },
    )
    subagents = None
    answer = None
    failure = None
    async for line in process.stdout:
        event = json.loads(line)
        method = event.get("method")
        params = event.get("params", {})
        if "error" in event:
            raise review_error(
                event["error"],
                ReviewError(
                    "Open Interpreter rejected the Ultra request. Check the engine and surgeon model."
                ),
            )
        if method and "id" in event:
            # Never grant a tool, approval or interactive request from a subagent.
            await send(id=event["id"], error={"code": -32601, "message": "Unsupported request"})
        elif event.get("id") == 1:
            await send(method="initialized", params={})
            await send(
                id=2,
                method="thread/start",
                params={
                    "model": model,
                    "cwd": str(cwd),
                    "approvalPolicy": "never",
                    "sandbox": "read-only",
                    "ephemeral": True,
                },
            )
        elif event.get("id") == 2:
            result = event["result"]
            if (
                result["model"] != model
                or not result["thread"]["ephemeral"]
                or result["approvalPolicy"] != "never"
                or result["sandbox"]["type"] != "readOnly"
                or result["sandbox"].get("networkAccess")
            ):
                raise ReviewError("Open Interpreter could not start a private, read-only Ultra review.")
            thread = result["thread"]["id"]
            if not thread or subagents is not None:
                raise ReviewError("Open Interpreter returned an invalid or duplicate lead thread.")
            subagents = Subagents(thread, notify)
            await send(
                id=3,
                method="turn/start",
                params={
                    "threadId": subagents.lead,
                    "effort": "ultra",
                    "input": [{"type": "text", "text": prompt}],
                },
            )
        elif method and subagents:
            subagents.observe(method, params)
            if params.get("threadId") != subagents.lead:
                continue
            if method == "error" and not params.get("willRetry"):
                failure = params.get("error")
            elif method == "item/completed":
                item = params["item"]
                if item["type"] == "agentMessage" and item.get("phase") != "commentary":
                    answer = item["text"]
            elif method == "turn/completed":
                turn = params["turn"]
                if turn["status"] == "completed" and answer and answer.strip():
                    return answer
                if turn["status"] == "interrupted":
                    raise ReviewError("Ultra request interrupted.")
                failure = turn.get("error") or failure
                break
    raise review_error(
        failure,
        ReviewError(
            "Ultra review ended without a final answer. Check the surgeon sign-in and model.", retry=True
        ),
    )


async def review(args, cwd, env, model, prompt, notify, timeout):
    process = await asyncio.create_subprocess_exec(
        *args,
        cwd=cwd,
        env=env,
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.DEVNULL,
        limit=16 * 1024 * 1024,
    )
    try:
        async with asyncio.timeout(timeout):
            return await exchange(process, cwd, model, prompt, notify)
    except (
        KeyError,
        TypeError,
        AttributeError,
        json.JSONDecodeError,
        BrokenPipeError,
        ConnectionResetError,
    ):
        raise ReviewError(
            "Ultra event stream interrupted. Check the Open Interpreter version and sign-in.", retry=True
        ) from None
    finally:
        if notify:
            notify(None)
        process.stdin.close()
        try:
            await asyncio.wait_for(process.wait(), timeout=2)
        except TimeoutError:
            if process.returncode is None:
                process.kill()
            await process.communicate()
