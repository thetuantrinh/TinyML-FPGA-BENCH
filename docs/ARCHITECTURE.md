# System Architecture

**TinyML-FPGA-BENCH** is built around a **golden-first, dual-HDL, streaming dataflow** architecture that guarantees bit-exact integer equivalence with microcontroller runtimes (**CMSIS-NN** and **TensorFlow Lite Micro**).

```mermaid
flowchart LR
    M["Trained Model<br/>(.tflite / .keras / .h5 / .onnx / .pt)"] --> FE["tfbc Frontends<br/>(INT8 PTQ)"]
    FE --> IR["Flatbuffer IR &<br/>TFLM Prepare() Lowering"]
    IR --> CHK["Bit-Exact Tensor Check<br/>(NumPy Golden vs TFLM)"]
    CHK --> HDL["Netlist Emitter<br/>(VHDL-2008 + Verilog-2005 + ROMs)"]
    HDL --> SIM["RTL Simulation & Synth<br/>(GHDL / Icarus / Quartus)"]
    HDL --> BRD["Board UART Harness<br/>(DE0-Nano + Host Verifier)"]
    SIM --> REG["Benchmark Registry &<br/>Leaderboard (results/)"]
    BRD --> REG
```

## 1. Core Design Principles

1. **Golden Model First**: Every kernel is defined by a pure-integer NumPy model in `golden/tfb/`. CMSIS-NN kernels are cross-checked against the compiled pure-C CMSIS-NN library (`scripts/xcheck_cmsis.py`), and compiler-lowered graphs are checked tensor by tensor against `tflite-micro`.
2. **Dual-HDL Interface Parity**: All 21 kernels exist in both **VHDL-2008** (`rtl/vhdl/tfb_*.vhd`) and **Verilog-2005** (`rtl/verilog/tfb_*.v`) with identical entity/module names, ports, generics/parameters, and memory file formats.
3. **Vendor-Neutral Synthesizable RTL**: Plain inferred RAMs/ROMs and standard `*` multiplication (mapped automatically by vendor tools to DSP blocks or LUTs), zero vendor primitives.
4. **Synthesis-Safe ROM Initialization**: Tools such as Intel Quartus Prime Lite ignore file I/O during VHDL elaboration. Every ROM-backed VHDL kernel therefore accepts optional `integer_vector` generics (`W_INIT`, `B_INIT`, `M_INIT`, `S_INIT`, `LUT_INIT`) via `tfb_pkg.rom_vals()`, falling back to `.mem` textio files in simulation.

## 2. Streaming Interface Convention

All datapath kernels communicate through a lightweight AXI-Stream-like handshake without `TLAST` (frame lengths are static generics):

| Signal | Direction | Convention |
|---|---|---|
| `clk` | in | Rising-edge synchronous clock |
| `rst` | in | Synchronous active-high reset |
| `in_valid` / `in_ready` | in / out | Beat transfers on rising `clk` when both are `'1'` |
| `in_data` | in | Packed signed int8 lane(s) (NHWC element order) |
| `out_valid` / `out_ready` | out / in | Beat transfers on rising `clk` when both are `'1'` |
| `out_data` | out | Packed signed int8 lane(s) |

All testbenches inject independent pseudo-random stalls on both `in_valid` and `out_ready` (`STALL=1`) and are also verified back-to-back (`STALL=0`).

## 3. Fixed-Point Arithmetic

### 3.1 FPGA Requantisation (`golden/tfb/quant.py`)
Used by standalone FPGA kernels (`tfb_requant`, `tfb_dense`):
```text
y = clamp(zp + ((acc * M + 2^(S-1)) >> S), lo, hi)
```
where `acc` is signed 32-bit, `M` is signed 16-bit, and `S ∈ [0, 47]`.

### 3.2 CMSIS-NN / TFLM Arithmetic (`golden/tfb/cmsis.py`, `golden/tfb/tflm.py`)
Used by all CMSIS-NN / TFLM compiler kernels to reproduce microcontroller outputs bit for bit (default double-rounding build):
```text
acc = bias[oc] + sum((x + in_off) * (w + filt_off))
y   = clamp(div_pow2(dhm_nosat(acc << max(shift, 0), mult[oc]), max(-shift, 0)) + out_off, act_min, act_max)
```
In `tfb_conv2d`, `tfb_tconv2d`, and `tfb_bmm`, this 32×32 requantisation is split across two pipeline stages (`rq_mul` and `rq_fin` in `tfb_pkg.vhd` / `tfb_func.vh`) to protect Fmax on low-cost fabrics.

## 4. Full-Frame vs. Line-Buffer Execution

- **Default (`LINEBUF = 0`)**: Each convolution kernel buffers one complete input frame (`H × W × CI` bytes). Layers still form a coarse frame-level pipeline across the graph.
- **Line-Buffer Mode (`--linebuf`, `LINEBUF = 1`)**: Each convolution buffers only `R = min((KH - 1) * DY + 1, H)` input rows in a circular row buffer (`R × W × CI` bytes). Rows are loaded on demand, unused trailing rows are drained cleanly at frame end, and upstream/downstream layers overlap row by row. For MLPerf Tiny KWS, `--linebuf` cuts on-chip RAM from ~810 Kbit to ~300 Kbit, enabling single-chip fit on a Cyclone IV EP4CE22 (594 Kbit M9K).

## 5. Compiler Pipeline (`tfbc`)

1. **Frontends** (`compiler/tfbc/frontends.py`): Accepts `.tflite` (int8), `.keras`, `.h5`, SavedModel, `.onnx` (via `onnx2tf`), and `.pt`/`.pth` (via ONNX export), producing a normalized batch-1 int8 TFLite flatbuffer.
2. **Reader** (`compiler/tfbc/reader.py`): Parses flatbuffer tensors, per-channel quantization parameters, and builtin operator options.
3. **Lowering** (`compiler/tfbc/lower.py`): Reproduces TFLM `Prepare()` integer constants. Any int8 unary op or `DEQUANTIZE → float elementwise → QUANTIZE` subgraph is collapsed into one exact 256-entry `tfb_lut`.
4. **Reference Check** (`compiler/tfbc/check.py`): Runs the lowered graph on NumPy golden models and asserts **zero discrepancy on every intermediate tensor** against `tflite-micro`.
5. **HDL Emission** (`compiler/tfbc/hdlgen.py`): Inserts `tfb_fork` at fan-out branches and `tfb_join` (zip/cat) at merge points (buffering both branches to guarantee deadlock-free reconvergence), emitting VHDL-2008 (`rtl/tfb_<name>.vhd` + `rtl/tfb_<name>_rom.vhd`), Verilog-2005 (`rtl/tfb_<name>.v`), `.mem` files, testbenches, and `report.md`.

## 6. Board UART Harness Protocol (`board/`)

`board/make_board.py` wraps any compiled design for the Terasic DE0-Nano (`EP4CE22F17C6`, 50 MHz, 8N1 UART on GPIO_0 `D3`/`C3`):
- **Host → FPGA**: `[0xA5] + N_IN int8 bytes` (NHWC order).
- **FPGA execution**: Buffers input frame, streams into `tfb_<name>` at full clock rate, counts exact hardware clock cycles (`uint32`) from first accepted input beat to last output beat.
- **FPGA → Host**: `[0x5A] + N_OUT int8 bytes + latency_cycles (uint32 LE) + XOR_checksum`.
- **Verification**: `board/host/tfb_host.py` compares every returned byte against `vectors/expected.txt` (TFLM reference) and logs cycle counts and latencies to CSV.
