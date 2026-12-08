# TinyML-FPGA-BENCH Roadmap

Scope, kernel status, benchmark tracks, and milestones.

## Design Principles

1. **Golden model first**: Every kernel has a pure-integer Python reference (`golden/tfb/`). Both HDLs must match it bit for bit across generated vectors; CI fails on any discrepancy.
2. **Dual-HDL interface parity**: Identical ports, generics/parameters, and memory file formats in VHDL-2008 and Verilog-2005.
3. **Vendor-neutral RTL**: Plain synthesizable RTL using inferred RAM/ROM and standard `*` multiplication—no vendor primitives.
4. **Low-cost FPGA targets**: Intel Cyclone IV/10 LP (DE0-Nano), Lattice iCE40UP5K, Gowin GW1N/GW2A (Tang Nano), AMD Artix-7 (Arty A7).
5. **Measured, not estimated**: Hardware energy per inference / per update measured on the board (core-rail shunt), with vendor estimates clearly distinguished in the submission schema.

## Kernel Status

| Group | Kernels | State |
|---|---|---|
| Quantization | `tfb_requant` | Done (dual-HDL + verified) |
| Inference (FPGA) | `tfb_dense` | Done (dual-HDL + verified) |
| Inference (CMSIS-NN int8) | `tfb_conv2d` (2D/1D/1×1/grouped/depthwise/FC + circular line-buffer `LINEBUF=1`), `tfb_tconv2d`, `tfb_bmm`, `tfb_pool2d`, `tfb_add`, `tfb_mul`, `tfb_minmax`, `tfb_clamp`, `tfb_softmax`, `tfb_pad`, `tfb_transpose`, `tfb_concat` | Done (12 kernels, dual-HDL + verified) |
| Inference (TFLM & Support) | `tfb_mean`, `tfb_lut`, `tfb_fork`, `tfb_join` | Done (4 kernels, dual-HDL + verified) |
| Spiking | `tfb_delta_encoder`, `tfb_lif_layer` | Done (dual-HDL + verified) |
| Spiking (next) | ISI-indexed synapse (interval counter + wide-word table) | Planned |
| On-Device Learning | `tfb_ncm` (multiplier-free EMA nearest-class-mean) | Done (dual-HDL + verified) |
| On-Device Learning (next) | Last-layer fixed-point SGD (int8 features, int16 weights), bias-only / TinyTL update, online ISI-table update | Planned |
| Inference (next) | int16 activations, int4 weights, `tfb_lstm`, `tfb_svdf`, `tfb_argmax`, binary/ternary dense, external weight streaming | Planned |

## Benchmark Tracks

| Track | Task | Dataset | Status |
|---|---|---|---|
| Inference | Anomaly Detection (`ad01`) | ToyADMOS (MLPerf Tiny v1.3) | Simulation baseline verified; hardware fit planned |
| Inference | Streaming Wakeword (`sww`) | Speech Commands v1.3 | Simulation baseline + DE0-Nano harness ready |
| Inference | Keyword Spotting (`kws`) | Speech Commands v2 | Simulation baseline + DE0-Nano harness ready (`--linebuf`) |
| Inference | Visual Wake Words (`vww`) | Visual Wake Words 96×96 | Simulation baseline verified; weight streaming planned |
| Inference | Image Classification (`ic`) | CIFAR-10 ResNet-8 | Simulation baseline verified; larger FPGA / weight streaming planned |
| Spiking | Spiking Audio (`spiking-shd`) | SHD | Planned |
| On-Device Learning | Vibration Drift Adaptation (`odl-vibration`) | CWRU / CbM (held-out load splits) | Planned |

## Milestones

| Milestone | Scope | Status |
|---|---|---|
| **M0** | Core conventions, v0 quantization/spiking/NCM kernels, dual-HDL + golden models | Done |
| **M0b** | CMSIS-NN int8 parity (17 operator groups bit-exact vs. C reference), `tfbc` compiler, all 5 MLPerf Tiny v1.3 models bit-exact in VHDL simulation | Done |
| **M1** | Full 21-kernel verification (including `fork`/`join`/`lut`, 108 vector sets), `--linebuf` row buffering, formal benchmark spec, JSON submission schema, leaderboard generator, cross-platform Python CLI & unit test suite | Done (v0.2.0) |
| **M2** | Green Verilog CI parity across all 21 kernels; post-fit synthesis & Fmax/LUT/BRAM/DSP Closed-division submissions on Cyclone IV (DE0-Nano) + Artix-7 / iCE40UP5K | In Progress |
| **M3** | On-device learning benchmark suite (NCM + last-layer SGD + drift protocol) and spiking SHD baseline | Planned |
| **M4** | Board shunt-power measurement campaign across 2+ low-cost FPGAs, published hardware Closed/Open leaderboard, benchmark paper | Planned |
