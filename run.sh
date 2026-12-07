#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"

if ! command -v uv >/dev/null 2>&1; then
    echo "uv is required: https://docs.astral.sh/uv/" >&2
    exit 1
fi

uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python -r requirements.txt
touch .venv/.installed

make all
