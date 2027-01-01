#!/bin/sh
set -eu
export HF_HUB_OFFLINE=1 PYTHONPATH=src
mkdir -p .cache/study
.venv/bin/python -u -m benchmarks.mac_kernels
exec /usr/bin/caffeinate -s .venv/bin/python -u -m benchmarks.mac_queue
