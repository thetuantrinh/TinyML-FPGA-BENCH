#!/usr/bin/env bash
# Re-simulate the compiled MLPerf Tiny designs without stalls and report cycles/inference.
cd "$(dirname "$0")/../build/mlperf"
printf "%-18s %8s %12s %14s %12s\n" model result rom_KiB cycles/inf ms@100MHz
for n in "$@"; do
  [ -d "$n" ] || continue
  r=$(cd "$n" && STALL=0 bash run_sim.sh | head -1 | awk '{print $1}')
  ns=$(grep -o "@[0-9]*ns" "$n/build/sim_vhdl.log" | tail -1 | tr -d '@ns')
  tests=$(grep -o "on [0-9]* inputs" "$n/report.md" | awk '{print $2}')
  rom=$(grep -o "Total ROM: [0-9]*" "$n/report.md" | awk '{print $3}')
  cyc=$(( ns / 10 / tests ))
  rom_kib=$(awk -v r="$rom" 'BEGIN{printf "%.1f", r/8192}')
  ms100=$(awk -v c="$cyc" 'BEGIN{printf "%.2f", c/100000}')
  printf "%-18s %8s %12s %14d %12s\n" "$n" "$r" "$rom_kib" "$cyc" "$ms100"
done
