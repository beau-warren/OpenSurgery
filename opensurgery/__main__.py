# Copyright 2026 @beau-warren
# SPDX-License-Identifier: Apache-2.0

"""Check the installed release before importing any workbench modules."""

import subprocess
import sys


def main():
    message = None
    if sys.argv[1:] in ([], ["workbench"]) and sys.stdin.isatty() and sys.stdout.isatty():
        # The updater runs in its own process so all imports below use the new revision.
        result = subprocess.run(
            [sys.executable, "-m", "opensurgery.updates"], stdout=subprocess.PIPE, text=True, check=False
        )
        if result.returncode:
            raise SystemExit(result.returncode)
        message = result.stdout.strip()
    from .cli import main as workbench

    workbench(message)


if __name__ == "__main__":
    main()
