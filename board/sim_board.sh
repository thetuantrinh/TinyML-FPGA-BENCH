#!/usr/bin/env bash
# Simulate the whole board harness (UART model, fast baud) of a design: bash board/sim_board.sh <design dir>
set -uo pipefail
D=$(cd "${1:?design dir}" && pwd); B=$D/board; W=$B/simwork
GHDL=${GHDL:-$(command -v ghdl || echo ghdl)}
mkdir -p "$W" && rm -f "$W/work-obj08.cf" && cd "$W"
ln -sfn "$D/mem" mem
"$GHDL" -a --std=08 $(cat "$B/files.txt") "$B/tb_board.vhd" > sim.log 2>&1 &&
  "$GHDL" -r --std=08 tb_board -gVEC="$D/vectors" -gCLKS=8 >> sim.log 2>&1
grep -h "BOARD-TB" sim.log || { tail -5 sim.log; exit 1; }
grep -q "MATCH" sim.log
