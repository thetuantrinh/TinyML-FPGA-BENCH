#!/usr/bin/env bash
# Run every vector set through the VHDL (GHDL) and, if a simulator is available, Verilog (Icarus) testbenches,
# and compare with the golden outputs. Usage: bash scripts/run_tests.sh [filter]
# Environment: GHDL=<ghdl binary>  IVERILOG=<iverilog binary> (optional)  STALL=0|1 (default 1)
set -uo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
GHDL=${GHDL:-$(command -v ghdl || echo ghdl)}
IVERILOG=${IVERILOG:-$(command -v iverilog || true)}
VVP=${VVP:-$(dirname "${IVERILOG:-/x}")/vvp}
STALL=${STALL:-1}
FILTER=${1:-}
WORK=$ROOT/build; mkdir -p "$WORK"
pass=0; fail=0; skipped=0

# Each kernel is analysed in its own work directory (build/<kernel>/), so kernels are independent and
# several runs (different filters) can proceed in parallel.
declare -A compiled
compile_vhdl() {   # $1 = kernel
  local kd="$WORK/$1"; mkdir -p "$kd"; rm -f "$kd/work-obj08.cf"
  (cd "$kd" && "$GHDL" -a --std=08 "$ROOT/rtl/vhdl/tfb_pkg.vhd" "$ROOT/rtl/vhdl/tfb_$1.vhd" "$ROOT/tb/vhdl/tb_$1.vhd") \
    > "$kd/compile.log" 2>&1
}
if [ -n "$IVERILOG" ]; then echo "Verilog simulator: $IVERILOG"; else echo "Verilog simulator: none (Verilog tests skipped)"; fi

for d in "$ROOT"/vectors/*/; do
  t=$(basename "$d")
  [ -n "$FILTER" ] && [[ "$t" != *$FILTER* ]] && continue
  k=${t%_*}                                         # kernel name: requant_0 -> requant
  nexp=$(wc -l < "$d/expected.txt")
  gens=(); vparams=()
  while IFS='=' read -r key val; do
    [ -z "$key" ] && continue
    gens+=("-g$key=$val"); vparams+=("-Ptb_$k.$key=$val")
  done < "$d/params.txt"

  # ---- VHDL
  if [ -z "${compiled[$k]:-}" ]; then
    if compile_vhdl "$k"; then compiled[$k]=ok; else compiled[$k]=fail; fi
  fi
  rm -f "$d/out_vhdl.txt"
  if [ "${compiled[$k]}" = fail ]; then echo "FAIL vhdl    $t (compile error, see build/$k/compile.log)"; fail=$((fail+1))
  elif (cd "$WORK/$k" && "$GHDL" -r --std=08 "tb_$k" "-gVEC=$d" "-gNEXP=$nexp" "-gSTALL=$STALL" "${gens[@]}" > "$WORK/$t.vhdl.log" 2>&1) && cmp -s "$d/out_vhdl.txt" "$d/expected.txt"; then
    echo "PASS vhdl    $t ($nexp beats)"; pass=$((pass+1))
  else echo "FAIL vhdl    $t (see build/$t.vhdl.log, vectors/$t/out_vhdl.txt)"; fail=$((fail+1)); fi

  # ---- Verilog
  if [ -n "$IVERILOG" ]; then
    rm -f "$d/out_verilog.txt"
    "$IVERILOG" -g2005 -I "$ROOT/rtl/verilog" -o "$WORK/$t.vvp" -s "tb_$k" "-Ptb_$k.VEC=\"$d\"" "-Ptb_$k.NEXP=$nexp" "-Ptb_$k.STALL=$STALL" \
      "${vparams[@]}" "$ROOT"/rtl/verilog/tfb_$k.v "$ROOT"/tb/verilog/tb_$k.v > "$WORK/$t.v.log" 2>&1 &&
    "$VVP" -n "$WORK/$t.vvp" >> "$WORK/$t.v.log" 2>&1
    if cmp -s "$d/out_verilog.txt" "$d/expected.txt"; then echo "PASS verilog $t"; pass=$((pass+1))
    else echo "FAIL verilog $t (see build/$t.v.log)"; fail=$((fail+1)); fi
  else
    skipped=$((skipped+1))
  fi
done
echo "summary: $pass passed, $fail failed, $skipped Verilog runs skipped"
[ $fail -eq 0 ]
