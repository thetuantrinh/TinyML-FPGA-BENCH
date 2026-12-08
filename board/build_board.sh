#!/usr/bin/env bash
# Quartus compile of a generated DE0-Nano harness: bash board/build_board.sh <design dir>   (QUARTUS_BIN=<dir>)
# Output: <dir>/board/output_files/de0nano.sof and a line in build/quartus/boards.csv
#   design,status,les,regs,mem_bits,m9k,mult9,fmax_mhz,power_mw
set -uo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
[ -n "${QUARTUS_BIN:-}" ] && export PATH=$QUARTUS_BIN:$PATH
D=$(cd "${1:?design dir}" && pwd); B=$D/board; name=$(basename "$D")
SUM=$ROOT/build/quartus/boards.csv; mkdir -p "$ROOT/build/quartus"
[ -f "$SUM" ] || echo "design,status,les,regs,mem_bits,m9k,mult9,fmax_mhz,power_mw" > "$SUM"
cd "$B"
cat > fmax.tcl <<'T'
project_open de0nano
create_timing_netlist -model slow
read_sdc
update_timing_netlist
set f [open fmax.txt w]
foreach d [get_clock_fmax_info] { puts $f [lindex $d 2] }
close $f
project_close
T
if quartus_sh --flow compile de0nano > compile.log 2>&1; then
  quartus_sta -t fmax.tcl > fmax.log 2>&1
  quartus_pow de0nano > pow.log 2>&1 || true
  S=output_files/de0nano.fit.summary
  g() { grep -m1 "$1" "$S" | sed 's/.*: *\([0-9,]*\).*/\1/' | tr -d ,; }
  m9k=$(grep -m1 "M9K" output_files/de0nano.fit.rpt | grep -o "[0-9,]* / 66" | head -1 | cut -d' ' -f1 | tr -d ,)
  pw=$(grep -m1 "Total Thermal Power Dissipation" output_files/de0nano.pow.summary 2>/dev/null | sed 's/.*: *\([0-9.]*\).*/\1/')
  line="$name,ok,$(g 'Total logic elements'),$(g 'Total registers'),$(g 'Total memory bits'),$m9k,$(g 'Embedded Multiplier 9-bit'),$(head -1 fmax.txt),$pw"
  rm -rf db incremental_db
else
  line="$name,fail: $(grep -m1 -E 'Error \(' compile.log | cut -c1-150 | tr ',' ';'),,,,,,,"
fi
echo "$line" >> "$SUM"; echo "$line"
