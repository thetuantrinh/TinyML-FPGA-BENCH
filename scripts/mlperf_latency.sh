#!/usr/bin/env bash
# Single-inference latency (one input, no stalls) and pipelined throughput (back-to-back inputs) of compiled designs.
cd "$(dirname "$0")/../build/mlperf"
GHDL=${GHDL:-$(command -v ghdl || echo ghdl)}
printf "%-18s %6s %12s %14s %14s\n" model ok MACs latency_cyc throughput_cyc
for n in "$@"; do
  d=$n; [ -d $d ] || continue
  nin=$(python3 -c "import numpy as np,re;import sys" ; grep -o "Input: ([0-9, ]*)" $d/report.md | grep -o "[0-9]*" | awk 'BEGIN{p=1}{p*=$1}END{print p}')
  nout=$(grep -o "Output: ([0-9, ]*)" $d/report.md | grep -o "[0-9]*" | awk 'BEGIN{p=1}{p*=$1}END{print p}')
  nt=$(( $(wc -l < $d/vectors/in.txt) / nin ))
  mkdir -p $d/vectors1; head -n $nin $d/vectors/in.txt > $d/vectors1/in.txt; head -n $nout $d/vectors/expected.txt > $d/vectors1/expected.txt
  (cd $d && "$GHDL" -r --std=08 --workdir=build tb_$n -gVEC=$PWD/vectors1 -gNEXP=$nout -gSTALL=0 > build/lat.log 2>&1)
  ok=$(cmp -s $d/vectors1/out_vhdl.txt $d/vectors1/expected.txt && echo PASS || echo FAIL)
  lat=$(( $(grep -o "@[0-9]*ns" $d/build/lat.log | tail -1 | tr -d '@ns') / 10 ))
  (cd $d && "$GHDL" -r --std=08 --workdir=build tb_$n -gVEC=$PWD/vectors -gNEXP=$((nout*nt)) -gSTALL=0 > build/thr.log 2>&1)
  tot=$(( $(grep -o "@[0-9]*ns" $d/build/thr.log | tail -1 | tr -d '@ns') / 10 ))
  macs=$(python3 - $d <<'PY'
import re, sys
m = 0
for line in open(sys.argv[1] + "/report.md"):
    if "tfb_conv2d" in line or "tfb_tconv2d" in line:
        g = {k: int(v) for k, v in re.findall(r"(\w+)=(-?\d+)", line)}
        m += g["OH"] * g["OW"] * g["CO"] * g["KH"] * g["KW"] * g["CI"] // g.get("GROUPS", 1)
print(m)
PY
)
  printf "%-18s %6s %12d %14d %14d\n" $n $ok $macs $lat $(( (tot - lat) / (nt - 1) ))
done
