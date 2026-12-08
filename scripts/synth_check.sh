#!/usr/bin/env bash
# Synthesizability check of the VHDL kernels with ghdl --synth (no vendor tool needed).
# Each kernel is elaborated with the generics of its first vector set (vectors/<kernel>_0/params.txt, *.mem).
# Usage: bash scripts/synth_check.sh [kernel ...]   (default: every kernel that has a <kernel>_0 vector set)
ROOT=$(cd "$(dirname "$0")/.." && pwd); GHDL=${GHDL:-$(command -v ghdl || echo ghdl)}
if [ $# -gt 0 ]; then KS="$*"; else KS=$(ls -d "$ROOT"/vectors/*_0 | xargs -n1 basename | sed 's/_0$//'); fi
fail=0
for k in $KS; do
  V=$ROOT/vectors/${k}_0; W=$ROOT/build/synth/$k; mkdir -p "$W"; rm -f "$W/work-obj08.cf"
  gens=()
  while IFS='=' read -r key val; do [ -n "$key" ] && gens+=("-g$key=$val"); done < "$V/params.txt"
  for f in "$V"/*.mem; do
    [ -e "$f" ] || continue
    case $(basename "$f") in
      weights.mem) gens+=("-gW_FILE=$f");; bias.mem) gens+=("-gB_FILE=$f");;
      mult.mem) gens+=("-gM_FILE=$f");;    shift.mem) gens+=("-gS_FILE=$f");;
      lut.mem) gens+=("-gLUT_FILE=$f");;
    esac
  done
  if (cd "$W" && "$GHDL" --synth --std=08 "${gens[@]}" "$ROOT/rtl/vhdl/tfb_pkg.vhd" "$ROOT/rtl/vhdl/tfb_$k.vhd" \
        -e "tfb_$k" > "tfb_$k.vhd" 2> "tfb_$k.log"); then
    echo "SYNTH OK   tfb_$k ($(wc -l < "$W/tfb_$k.vhd") lines netlist)"
  else
    echo "SYNTH FAIL tfb_$k: $(grep -m1 -i 'error\|crash\|constraint' "$W/tfb_$k.log")"; fail=1
  fi
done
exit $fail
