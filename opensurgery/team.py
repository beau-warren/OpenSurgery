"""One private Open Interpreter stdio server per Ultra request or specialist batch.

The exec JSON stream omits subAgentActivity on some models. The server emits
both the lead's activity items and individual reviewer turn notifications.
"""

import asyncio
import json

SPECIALISTS = {
    "Behavioral analyst": (
        "Score the actual baseline and intervention answers against each rubric, including "
        "the controls. Identify changes in verdict versus wording and sensitivity to framing."
    ),
    "Mechanistic researcher": (
        "Compare traces, masked heads, neurons and temporary weight trials across pairs. "
        "Separate causal effects from correlations. Consider interactions across layers. "
        "Identify supported candidates and failed mechanisms without inventing coordinates."
    ),
    "Experimental designer": (
        "Propose the smallest new experiment distinguishing the strongest competing explanations. "
        "Check previous tests, specify a matched control, falsifier and any reversible trial. "
        "Avoid proposing a measurement already performed."
    ),
    "Independent reviewer": (
        "Challenge the interpretation. Check for regressions, confounds, reused evidence, "
        "missing controls and unsupported claims. Explain what would disprove the leading idea."
    ),
}

# The first four assignments cover every batch. Larger teams add focused checks.
EXTRA_REVIEWS = {
    "Control analyst": "Audit whether the controls isolate one factor. Flag mismatched prompts.",
    "Replication planner": "Identify the smallest independent replication on unseen prompts.",
    "Regression analyst": "Find capabilities improved or harmed outside the target behavior.",
    "Evidence auditor": "Check each causal claim against the measurements that could support it.",
    "Scoring reviewer": "Check rubric ambiguity and suggest a reproducible scoring rule.",
    "Language analyst": "Check for effects of wording, language, response length and formatting.",
    "Attribution reviewer": "Distinguish individual effects from plausible distributed effects.",
    "Trial reviewer": "Check proposed weight trials for reversibility, direction and specificity.",
    "Robustness analyst": "Look for fragile results that depend on a single example or order.",
    "Alternative hypothesis reviewer": "Develop a competing explanation and its decisive test.",
    "Measurement reviewer": "Identify missing measurements and misleading score changes.",
    "Research prioritizer": "Rank next tests by expected information gained per comparison.",
}
DEFAULT_REVIEWERS = len(SPECIALISTS)
MAX_REVIEWERS = DEFAULT_REVIEWERS + len(EXTRA_REVIEWS)


def reviewer_limit(value):
    text = str(value).strip()
    if text.isascii() and text.isdecimal() and len(text) <= 3 and int(text) <= MAX_REVIEWERS:
        return int(text)
    raise ValueError(f"Enter a whole number of reviewers from 0 to {MAX_REVIEWERS}.")


def assignments(count):
    """Share the core work on small teams. Keep the four original role names stable."""
    count = reviewer_limit(count)
    if not count:
        return {}
    if count >= DEFAULT_REVIEWERS:
        return dict(list((SPECIALISTS | EXTRA_REVIEWS).items())[:count])
    tasks = list(SPECIALISTS.values())
    names = {
        1: ("General reviewer",),
        2: ("Behavior and design reviewer", "Mechanisms and controls reviewer"),
        3: ("Behavior and controls reviewer", "Mechanistic researcher", "Experimental designer"),
    }
    return {role: " ".join(tasks[i::count]) for i, role in enumerate(names[count])}


class Reviewers:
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
                reviewer = item["agentThreadId"]
                if item["kind"] == "started":
                    self.active.add(reviewer)
                elif item["kind"] in ("interrupted", "completed"):
                    self.active.discard(reviewer)
            elif method != "turn/started":
                return
        elif thread:
            # This process serves just one lead and its children. A follow-up
            # can start another turn on the same reviewer without a new spawn.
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


async def exchange(process, cwd, model, prompt, notify, *, specialists=False):
    async def send(**message):
        process.stdin.write((json.dumps(message) + "\n").encode())
        await process.stdin.drain()

    await send(
        id=1,
        method="initialize",
        params={
            "clientInfo": {"name": "opensurgery", "version": "0.1.0"},
            "capabilities": {"experimentalApi": True},
        },
    )
    # One isolated thread per role. Only a lead can delegate further work.
    work = prompt.items() if specialists else [("lead", prompt)]
    requests = {2 + index * 2: entry for index, entry in enumerate(work)}
    threads = {}
    answers = {}
    completed = {}
    reviewers = None
    async for line in process.stdout:
        event = json.loads(line)
        method = event.get("method")
        params = event.get("params", {})
        if "error" in event:
            raise ValueError(
                "Open Interpreter rejected the Ultra request. Check the engine and surgeon model."
            )
        if method and "id" in event:
            # Never grant a tool, approval or interactive request from a reviewer.
            await send(id=event["id"], error={"code": -32601, "message": "Unsupported request"})
        elif event.get("id") == 1:
            await send(method="initialized", params={})
            for request_id in requests:
                await send(
                    id=request_id,
                    method="thread/start",
                    params={
                        "model": model,
                        "cwd": str(cwd),
                        "approvalPolicy": "never",
                        "sandbox": "read-only",
                        "ephemeral": True,
                    },
                )
        elif event.get("id") in requests:
            role, instructions = requests[event["id"]]
            result = event["result"]
            if (
                result["model"] != model
                or not result["thread"]["ephemeral"]
                or result["approvalPolicy"] != "never"
                or result["sandbox"]["type"] != "readOnly"
                or result["sandbox"].get("networkAccess")
            ):
                raise ValueError("Open Interpreter could not start a private, read-only Ultra review.")
            thread = result["thread"]["id"]
            if not thread or thread in threads or role in threads.values():
                raise ValueError("Open Interpreter returned an invalid or duplicate reviewer thread.")
            threads[thread] = role
            if not specialists:
                reviewers = Reviewers(thread, notify)
            await send(
                id=event["id"] + 1,
                method="turn/start",
                params={
                    "threadId": thread,
                    **({} if specialists else {"effort": "ultra"}),
                    "input": [{"type": "text", "text": instructions}],
                },
            )
        elif method and threads:
            if reviewers:
                reviewers.observe(method, params)
            role = threads.get(params.get("threadId"))
            if not role or role in completed:
                continue
            if method == "turn/started" and specialists:
                notify((role, None))
            elif method == "item/completed":
                item = params["item"]
                if item["type"] == "agentMessage" and item.get("phase") != "commentary":
                    answers[role] = item["text"]
            elif method == "turn/completed":
                if params["turn"]["status"] != "completed" or not answers.get(role, "").strip():
                    if specialists:
                        raise ValueError(f"{role} did not finish. Resume to complete the outstanding reviews.")
                    break
                if not specialists:
                    return answers[role]
                completed[role] = answers[role]
                notify((role, answers[role]))
                if len(completed) == len(requests):
                    return completed
    raise ValueError("Ultra review ended without a final answer. Check the surgeon sign-in and model.")


async def review(args, cwd, env, model, prompt, notify, timeout, *, specialists=False):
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
            return await exchange(process, cwd, model, prompt, notify, specialists=specialists)
    except (
        KeyError,
        TypeError,
        AttributeError,
        json.JSONDecodeError,
        BrokenPipeError,
        ConnectionResetError,
    ):
        raise ValueError(
            "Ultra event stream interrupted. Check the Open Interpreter version and sign-in."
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
