#!/usr/bin/env bash
# Build the pure-C CMSIS-NN reference library used by scripts/xcheck_cmsis.py (testing only, not redistributed).
# Output: build/cmsisnn/libcmsisnn.so (override with CMSISNN_LIB when running xcheck_cmsis.py).
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
COMMIT=${CMSISNN_COMMIT:-74c14658621b1e935eed204fdfab197b251a378d}
SRC=${CMSISNN_SRC:-$ROOT/third_party/CMSIS-NN}
OUT=$ROOT/build/cmsisnn
if [ ! -d "$SRC/.git" ]; then
  git clone --quiet https://github.com/ARM-software/CMSIS-NN.git "$SRC"
fi
git -C "$SRC" fetch --quiet origin "$COMMIT" 2>/dev/null || true
git -C "$SRC" checkout --quiet "$COMMIT"
mkdir -p "$OUT"
${CC:-gcc} -O1 -fPIC -shared -std=c11 -I"$SRC/Include" "$SRC"/Source/*/*.c -o "$OUT/libcmsisnn.so"
echo "built $OUT/libcmsisnn.so (CMSIS-NN $COMMIT)"
