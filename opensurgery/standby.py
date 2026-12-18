# Copyright 2026 @beau-warren
# SPDX-License-Identifier: Apache-2.0

"""Keep the shutdown deadline on the Pi when the operator exits a paused session."""

import os
import select
import subprocess
import sys
import threading
import time
import uuid

from . import storage


def deadline(lease, idle_seconds):
    budget_end = lease["started_at"] + 3600 * lease["budget_usd"] / lease["hourly_usd"]
    return min(time.time() + idle_seconds, budget_end)


def local_time(timestamp):
    return time.strftime("%H:%M:%S %Z", time.localtime(timestamp))


def marker(lease):
    return (lease or {}).get("standby")


def matches(state, token):
    hold = marker((state or {}).get("lease"))
    return bool(hold and hold["token"] == token)


def start(session, token):
    """Return only once the independent process has loaded the lease and its key."""
    child = subprocess.Popen(
        [sys.executable, "-m", "opensurgery.standby", session.name, token],
        cwd=storage.ROOT, start_new_session=True, stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
    )
    with child.stdout as ready:
        if not select.select([ready], [], [], 8)[0] or ready.read(1) != b"1" or child.poll() is not None:
            if child.poll() is None:
                child.kill()
            child.wait()
            raise ValueError("Could not start the Pi shutdown timer. Stay connected or terminate the GPU.")
    threading.Thread(target=child.wait, daemon=True).start()


def handoff(session, state, until, staged):
    """The caller holds the session, budget and save locks throughout the handoff."""
    token = uuid.uuid4().hex
    hold = dict(token=token, until=until, staged=staged, since=time.time())
    lease = dict(state["lease"], standby=hold)
    path = session / "session.json"
    paused = dict(state, lease=lease, mode="Paused · GPU running")
    try:
        storage.save(path, paused)
        start(session, token)
    except (ValueError, OSError, RuntimeError):
        storage.save(path, state)
        raise
    state["lease"]["standby"] = hold
    state["mode"] = paused["mode"]


def watch(session, token, client, ready):
    """Only the current handoff may end a rental. A reconnect retires this timer."""
    from .cloud import close_lease

    path = session / "session.json"
    state = storage.read(path)
    if not matches(state, token):
        return
    lease = state["lease"]
    ident = lease["id"]
    until = lease["standby"]["until"]
    end = time.monotonic() + until - time.time()
    ready()
    while True:
        try:
            state = storage.read(path)
            if not matches(state, token) or state["lease"].get("id") != ident:
                return
            remaining = min(until - time.time(), end - time.monotonic())
            if remaining > 0:
                time.sleep(min(5, remaining))
                continue
            with storage.lock(session):
                state = storage.read(path)
                if matches(state, token) and state["lease"].get("id") == ident:
                    close_lease(session, state, client)
                return
        except (OSError, ValueError, KeyError, RuntimeError):
            # A busy session, lost connection or unconfirmed shutdown must be retried.
            time.sleep(3)


if __name__ == "__main__":
    from .cloud import Lambda

    os.umask(0o077)
    name, token = sys.argv[1:]
    if uuid.UUID(name).hex != name or uuid.UUID(token).hex != token:
        raise SystemExit(2)
    watch(storage.HOME / "sessions" / name, token, Lambda(storage.credentials()["LAMBDA_API_KEY"]),
          lambda: os.write(1, b"1"))
