#!/usr/bin/env bash
# Compile the MLPerf Tiny reference models (models/mlperf_tiny/fetch.sh), simulate them against TFLM with and without
# stalls, measure latency/throughput, and simulate the DE0-Nano UART harness of the line-buffer designs.
# Usage: bash scripts/mlperf_all.sh [name ...]     (default: all; TFBC_PYTHON, GHDL from the environment)
#   then: bash scripts/mlperf_latency.sh <names>, which mlperf_all.sh runs for the names it built
set -uo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd); M=$ROOT/models/mlperf_tiny; B=$ROOT/build/mlperf; mkdir -p "$B"
DESIGNS="ad01:ad01_int8: str:str_ww_ref_model: kws:kws_ref_model: vww:vww_96_int8: pretrainedresnet:pretrainedResnet_quant: kws_lb:kws_ref_model:--linebuf str_lb:str_ww_ref_model:--linebuf"
WANT=" $* "; NAMES=""
for e in $DESIGNS; do
  IFS=: read -r n f opt <<< "$e"
  [ $# -gt 0 ] && [[ "$WANT" != *" $n "* ]] && continue
  NAMES="$NAMES $n"
  rm -rf "$B/$n"
  if bash "$ROOT/compiler/tfbc.sh" "$M/$f.tflite" --out "$B/$n" --name "$n" $opt > "$B/$n.log" 2>&1; then
    a=$(cd "$B/$n" && bash run_sim.sh | head -1); b=$(cd "$B/$n" && STALL=0 bash run_sim.sh | head -1)
    echo "$a | no stalls: $b"
  else echo "COMPILE FAIL $n ($B/$n.log)"; fi
done
bash "$ROOT/scripts/mlperf_latency.sh" $NAMES | tee "$B/latency_$(echo $NAMES | tr ' ' '_').txt"
for n in $NAMES; do
  case $n in *_lb) python3 "$ROOT/board/make_board.py" "$B/$n" > /dev/null && bash "$ROOT/board/sim_board.sh" "$B/$n";; esac
done
