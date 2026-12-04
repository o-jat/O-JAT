#!/usr/bin/env bash
set -euo pipefail
task_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
if [[ -f "$task_root/.env" ]]; then
  set -a
  source "$task_root/.env"
  set +a
fi
exec "${SAM3_PYTHON:-$task_root/.workers/sam3/bin/python}" "$task_root/distill_handyvqa.py" "$@"
