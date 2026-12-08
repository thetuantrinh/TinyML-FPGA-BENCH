#!/usr/bin/env bash
# Vendor synthesis of each VHDL kernel with Intel Quartus Prime (Lite) for a low-cost Cyclone IV E device.
# Each kernel is the top level with the generics and .mem files of its first vector set (vectors/<k>_0), all I/O as
# virtual pins (so the port count does not limit the device), clock constrained to 50 MHz.
# Usage: bash scripts/quartus_synth.sh [kernel ...]     (QUARTUS_BIN=<dir with quartus_sh>, DEVICE=EP4CE22F17C6)
# Output: build/quartus/<k>/ and build/quartus/summary.csv
#   kernel,les,regs,mem_bits,mult9,fmax_mhz (restricted Fmax, slow 1200 mV 85 C model)
set -uo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
[ -n "${QUARTUS_BIN:-}" ] && export PATH=$QUARTUS_BIN:$PATH
DEVICE=${DEVICE:-EP4CE22F17C6}; FAMILY=${FAMILY:-"Cyclone IV E"}
if [ $# -gt 0 ]; then KS="$*"; else KS=$(ls -d "$ROOT"/vectors/*_0 | xargs -n1 basename | sed 's/_0$//'); fi
OUT=$ROOT/build/quartus; mkdir -p "$OUT"
SUM=$OUT/summary.csv; [ -f "$SUM" ] || echo "kernel,les,regs,mem_bits,mult9,fmax_mhz" > "$SUM"
for k in $KS; do
  V=$ROOT/vectors/${k}_0; Q=$OUT/$k; rm -rf "$Q"; mkdir -p "$Q"
  TOPE=tfb_$k
  if ls "$V"/*.mem > /dev/null 2>&1; then           # ROMs: wrapper with the data as VHDL constants
    python3 "$ROOT/scripts/quartus_wrap.py" "$k" "$V" "$Q"; TOPE=qtop
  fi
  {
    echo "set_global_assignment -name FAMILY \"$FAMILY\""
    echo "set_global_assignment -name DEVICE $DEVICE"
    echo "set_global_assignment -name TOP_LEVEL_ENTITY $TOPE"
    echo "set_global_assignment -name VHDL_INPUT_VERSION VHDL_2008"
    echo "set_global_assignment -name VHDL_FILE $ROOT/rtl/vhdl/tfb_pkg.vhd"
    echo "set_global_assignment -name VHDL_FILE $ROOT/rtl/vhdl/tfb_$k.vhd"
    if [ "$TOPE" = qtop ]; then
      echo "set_global_assignment -name VHDL_FILE qrom.vhd"; echo "set_global_assignment -name VHDL_FILE qtop.vhd"
    fi
    echo "set_global_assignment -name SDC_FILE tfb.sdc"
    echo "set_global_assignment -name PROJECT_OUTPUT_DIRECTORY output_files"
    [ "$TOPE" = qtop ] || while IFS='=' read -r key val; do [ -n "$key" ] && echo "set_parameter -name $key $val"; done < "$V/params.txt"
    [ "$TOPE" = qtop ] || for f in "$V"/*.mem; do
      [ -e "$f" ] || continue
      case $(basename "$f") in
        weights.mem) g=W_FILE;; bias.mem) g=B_FILE;; mult.mem) g=M_FILE;; shift.mem) g=S_FILE;; *) continue;;
      esac
      echo "set_parameter -name $g \"$f\""
    done
    echo "set_instance_assignment -name VIRTUAL_PIN ON -to *"
  } > "$Q/tfb.qsf"
  echo "PROJECT_REVISION = \"tfb\"" > "$Q/tfb.qpf"
  printf "create_clock -name clk -period 20.0 [get_ports clk]\nderive_clock_uncertainty\n" > "$Q/tfb.sdc"
  cat > "$Q/fmax.tcl" <<'EOF'
project_open tfb
create_timing_netlist -model slow
read_sdc
derive_clock_uncertainty
update_timing_netlist
set f [open fmax.txt w]
foreach d [get_clock_fmax_info] { puts $f [lindex $d 2] }
close $f
project_close
EOF
  if (cd "$Q" && quartus_sh --flow compile tfb > compile.log 2>&1); then
    (cd "$Q" && quartus_sta -t fmax.tcl > fmax.log 2>&1)
    S=$Q/output_files/tfb.fit.summary
    les=$(grep -m1 "Total logic elements" "$S" | sed 's/.*: *\([0-9,]*\).*/\1/' | tr -d ,)
    regs=$(grep -m1 "Total registers" "$S" | sed 's/.*: *\([0-9,]*\).*/\1/' | tr -d ,)
    mem=$(grep -m1 "Total memory bits" "$S" | sed 's/.*: *\([0-9,]*\).*/\1/' | tr -d ,)
    mul=$(grep -m1 "Embedded Multiplier 9-bit" "$S" | sed 's/.*: *\([0-9,]*\).*/\1/' | tr -d ,)
    fmax=$(head -1 "$Q/fmax.txt" 2>/dev/null || echo NA)
    echo "$k,$les,$regs,$mem,$mul,$fmax" >> "$SUM"
    echo "QUARTUS OK   tfb_$k: LE=$les regs=$regs mem=$mem mult9=$mul fmax=$fmax"
    rm -rf "$Q/db" "$Q/incremental_db"
  else
    echo "QUARTUS FAIL tfb_$k: $(grep -m1 'Error' "$Q/compile.log")"
  fi
done
