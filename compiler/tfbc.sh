#!/usr/bin/env bash
# Wrapper: run the tfbc compiler with the TensorFlow environment. Usage: compiler/tfbc.sh MODEL --out DIR [...]
HERE=$(cd "$(dirname "$0")" && pwd)
PY=${TFBC_PYTHON:-python3}
cd "$HERE" && TF_CPP_MIN_LOG_LEVEL=2 exec "$PY" -m tfbc "$@"
