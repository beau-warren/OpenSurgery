#!/bin/sh
# Copyright 2026 @beau-warren
# SPDX-License-Identifier: Apache-2.0

set -eu

launcher=$(readlink -f -- "$0")
cd -- "$(dirname -- "$launcher")"

if [ ! -x .venv/bin/python ]; then
    printf 'Set up the project virtual environment first. See %s/README.md under "Install".\n' "$PWD" >&2
    exit 1
fi

exec .venv/bin/python -m opensurgery "$@"
