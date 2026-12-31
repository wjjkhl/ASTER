#!/usr/bin/env bash
set -eo pipefail
project="$(cd -- "$(dirname -- "$0")" && pwd)"
exec python3 -B "$project/prepare.py" "$@"
