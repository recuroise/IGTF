#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
export TF_USE_LEGACY_KERAS=1
export PYTHONUNBUFFERED=1
exec "${PYTHON:-python}" run.py "$@"
