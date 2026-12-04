#!/bin/bash
set -euo pipefail
ROUTE=/work/nvme/bgiv/ziyir2/handy-run/partition-single-a100-20261113
export PYTHONPATH="$ROUTE/extensions${PYTHONPATH:+:$PYTHONPATH}"
exec /work/nvme/bgiv/ziyir2/handy-run/ovad-evaluation/.venv-tools/bin/python "$@"
