# DE0-Nano Hardware Harness (`board/`)

This directory provides a complete UART-driven FPGA verification and latency-measurement harness for deploying any `tfbc`-compiled design onto the **Terasic DE0-Nano** (Intel Cyclone IV E `EP4CE22F17C6`, 50 MHz clock).

## Files

| File | Role |
|---|---|
| [`make_board.py`](make_board.py) | Generates `<design>/board/`: `board_top.vhd`, Quartus `.qpf`/`.qsf`/`.sdc`, and `tb_board.vhd` |
| [`de0nano/tfb_uart.vhd`](de0nano/tfb_uart.vhd) | Synthesizable 8N1 UART RX/TX transceiver |
| [`sim_board.sh`](sim_board.sh) | Simulates the full board harness (including UART bit-level protocol) in GHDL against TFLM outputs |
| [`build_board.sh`](build_board.sh) | Compiles `de0nano.sof` via Intel Quartus Prime Lite and logs LE/FF/M9K/DSP/Fmax/Power to `build/quartus/boards.csv` |
| [`host/tfb_host.py`](host/tfb_host.py) | PC host script (`pyserial`): streams test vectors over UART, verifies bit-exact outputs & checksums, and records hardware cycle counts to CSV |

## Pinout (Terasic DE0-Nano)

| Signal | Pin | Notes |
|---|---|---|
| `CLOCK_50` | `PIN_R8` | 50 MHz on-board oscillator |
| `KEY[0]` | `PIN_J15` | Active-low synchronous reset (synchronized in `board_top.vhd`) |
| `UART_RXD` | `PIN_D3` | GPIO_0 (3.3 V LVTTL) |
| `UART_TXD` | `PIN_C3` | GPIO_0 (3.3 V LVTTL) |
| `LED[6:0]` | `A15, A13, B13, A11, D1, F3, B1` | Argmax class index (`mod 128`) |
| `LED[7]` | `PIN_L3` | Busy indicator (high during inference cycle count) |

## Wire Protocol (8N1, default 115200 baud)

1. **Host → FPGA**: `0xA5` sync byte + `N_IN` signed `int8` input bytes (NHWC order).
2. **FPGA Execution**: Stores the complete frame in on-chip RAM (`ibuf`), then streams into `tfb_<name>` at full 50 MHz clock speed while incrementing a 32-bit cycle counter from the first accepted input beat to the last output beat.
3. **FPGA → Host**: `0x5A` header + `N_OUT` signed `int8` output bytes + `latency_cycles` (`uint32` little-endian) + XOR checksum over all preceding reply bytes.

## End-to-End Flow

```bash
python board/make_board.py build/kws
bash board/sim_board.sh build/kws                                      # verify full UART harness in GHDL
QUARTUS_BIN=/path/to/quartus/bin bash board/build_board.sh build/kws   # build de0nano.sof + fit report
quartus_pgm -m jtag -o "p;build/kws/board/output_files/de0nano.sof"
python board/host/tfb_host.py --design build/kws --port /dev/ttyUSB0 --log kws_hw.csv
```
