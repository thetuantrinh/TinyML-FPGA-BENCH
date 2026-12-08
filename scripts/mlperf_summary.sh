#!/usr/bin/env bash
# Re-simulate the compiled MLPerf Tiny designs without stalls and report cycles/inference.
cd "$(dirname "$0")/../build/mlperf"
printf "%-18s %8s %12s %14s %12s\n" model result rom_KiB cycles/inf ms@100MHz
for n in "$@"; do
  [ -d "$n" ] || continue
  r=$(cd $n && STALL=0 bash run_sim.sh | head -1 | awk '{print $1}')
  ns=$(grep -o "@[0-9]*ns" $n/build/sim_vhdl.log | tail -1 | tr -d '@ns')
  k=$(grep -c . $n/vectors/in.txt); nin=$(python3 -c "import numpy as np;print(1)")
  tests=$(grep -o "on [0-9]* inputs" $n/report.md | awk '{print $2}')
  rom=$(grep -o "Total ROM: [0-9]*" $n/report.md | awk '{print $3}')
  cyc=$(( ns / 10 / tests ))
  printf "%-18s %8s %12.1f %14d %12.2f\n" $n $r $(echo "$rom/8192" | bc -l) $cyc $(echo "$cyc/100000" | bc -l)
done
