# Copyright 2026 @beau-warren
# SPDX-License-Identifier: Apache-2.0

import os
import subprocess
from pathlib import Path

from .engine_install import latest
from .storage import HOME, ROOT, credentials

ORIGIN = "https://github.com/beau-warren/OpenSurgery.git"
# Git invokes the helper using its credential protocol. The token travels through
# the child environment and the private credential pipe, never an argument or URL.
HELPER = """!f() { if test "$1" = get; then printf 'username=x-access-token\\npassword=%s\\n' "$OPENSURGERY_GIT_TOKEN"; fi; }; f"""


def git(*args, auth=False):
    env = dict(os.environ, GIT_TERMINAL_PROMPT="0")
    options = []
    if auth:
        if git("remote", "get-url", "origin").removesuffix(".git") != ORIGIN.removesuffix(".git"):
            raise ValueError("Unexpected OpenSurgery origin URL")
        env["OPENSURGERY_GIT_TOKEN"] = credentials().get("GITHUB_TOKEN", "")
        options = ["-c", "http.followRedirects=false"]
        if env["OPENSURGERY_GIT_TOKEN"]:
            options.extend(["-c", "credential.helper=", "-c", "credential.helper=" + HELPER])
    result = subprocess.run(
        ["git", *options, *args], cwd=ROOT, env=env, capture_output=True, text=True, timeout=35
    )
    if result.returncode:
        raise ValueError(
            "Git " + args[0] + " failed. Check repository state, credentials and connectivity."
        )
    return result.stdout.strip()


def harness_update(apply=True, *, startup=False):
    if Path(git("rev-parse", "--show-toplevel")) != ROOT:
        raise ValueError("Run from the OpenSurgery repository root")
    if git("branch", "--show-current") != "main":
        return "Harness update skipped on a development branch."
    local = git("rev-parse", "HEAD")
    tracking = "refs/remotes/origin/main"
    offline = False
    try:
        git("fetch", "--quiet", "--no-tags", "origin", "refs/heads/main:" + tracking, auth=True)
    except (ValueError, subprocess.TimeoutExpired):
        if not startup:
            raise
        offline = True
    upstream = git("rev-parse", tracking)
    dirty = git("status", "--porcelain")
    if dirty:
        if startup:
            raise ValueError("Local changes on main. Preserve them in a development checkout before starting.")
        if local == upstream:
            return "Local changes detected. The installed files differ from GitHub."
        return f"Harness update available at {upstream[:12]}. Local changes preserved."
    if local != upstream and git("merge-base", local, upstream) != local:
        if startup:
            raise ValueError("Local main has independent commits. Reconcile with GitHub before starting.")
        return "Local history contains independent commits. Review before updating."
    if offline:
        return f"GitHub unavailable. Using the previously installed release {local[:12]}."
    if local == upstream:
        return f"Harness is current · {local[:12]}."
    if not apply:
        return f"Harness update available at {upstream[:12]}. Restart the workbench to install it."
    git("merge", "--ff-only", upstream)
    if git("rev-parse", "HEAD") != upstream or git("status", "--porcelain"):
        raise ValueError("The installed files could not be verified against GitHub.")
    return f"Updated harness to {upstream[:12]}."


def engine_status():
    tag = latest()["tag_name"]
    path = HOME / "engine" / "version"
    installed = path.read_text().strip() if path.exists() else "external or missing"
    return f"Open Interpreter installed {installed} · latest {tag}" + (
        " · /update engine" if tag != installed else ""
    )


if __name__ == "__main__":
    try:
        print(harness_update(startup=True))
    except (ValueError, OSError, subprocess.TimeoutExpired) as error:
        raise SystemExit(f"OpenSurgery update check failed · {error}") from None
