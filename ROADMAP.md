# TinyML-FPGA-BENCH: roadmap

Scope, conventions, kernels, benchmark tasks, metrics and milestones.

## Principles

1. **Golden model first.** Every kernel has an integer Python reference (`golden/`). Both HDLs must match
   it bit for bit on generated vectors (`vectors/`); CI fails on any mismatch.
2. **Same interface in both HDLs.** Same port names, generics/parameters, and file formats.
3. **Vendor-neutral RTL.** Plain synthesizable VHDL-2008 / Verilog-2005: inferred RAM/ROM, `*` for multiplies
   (mapped to DSPs or LUTs by the tool), no vendor primitives. Memories load from `.mem` hex files.
4. **Low-cost targets.** Intel Cyclone IV/10 LP (DE0-Nano), Lattice iCE40UP5K, Gowin GW1N/GW2A (Tang Nano),
   AMD Artix-7 (Arty A7).
5. **Measured, not estimated.** Energy per inference / per update measured on the board (shunt on the core rail),
   with the vendor estimate reported alongside.

## Conventions (v0)

- Activations int8 (two's complement), weights int8, bias and accumulators int32.
- Requantisation (FPGA form, see `golden/tfb/quant.py`): `y = clamp(zp + rshift_round(acc * M, S), lo, hi)`
  with `M` a signed 16-bit multiplier and `S` a right shift in 0..47. Round half up (add 2^(S-1), arithmetic
  shift). ReLU / ReLU6 are folded into `lo`/`hi`.
- Streaming interface: `in_valid/in_ready/in_data`, `out_valid/out_ready/out_data` (AXI-Stream-like, no TLAST;
  frames have a fixed length set by generics). Reset is synchronous, active high, `rst`.

## Kernel list

| Group | Kernel | Status |
|---|---|---|
| Quant | `requant` (acc32 × M16 >> S, zero point, clamp) | v0 |
| Inference | `dense` (sequential MAC, weights + bias ROM, requant) | v0 |
| Inference | CMSIS-NN int8 set: conv2d engine (conv/1D/1x1/grouped/depthwise/FC), tconv2d, bmm, pool2d, add, mul, minmax, clamp, softmax, pad, transpose, concat | v1 (VHDL verified) |
| Inference | int16 / int4 variants, LSTM, SVDF, argmax, line-buffer conv (streaming, no full-frame buffer) | todo |
| Inference | binary/ternary dense (XNOR-popcount) | todo |
| Spiking | `delta_encoder` (up/down spikes) | v0 |
| Spiking | `lif_layer` (shift leak, reset by subtraction) | v0 |
| Spiking | ISI-indexed synapse (interval counter + wide-word table) | planned |
| Learning | `ncm` nearest-class-mean (prototype accumulate + L1 classify), no multiplier | v0 |
| Learning | last-layer SGD (fixed point, int8 features, int16 weights) | todo |
| Learning | bias-only / TinyTL-style update, perceptron, STDP, online ISI-table update | todo |

## Benchmark tasks

| Task | Data | Mode |
|---|---|---|
| Keyword spotting | Speech Commands (MLPerf Tiny KWS) | inference |
| Visual wake words | VWW (MLPerf Tiny) | inference |
| Image classification | CIFAR-10 (MLPerf Tiny) | inference |
| Anomaly detection | ToyADMOS (MLPerf Tiny) | inference |
| Vibration faults | CWRU, CbM, motor (leakage-free splits: held-out recordings or loads) | inference + on-device adaptation to a new load |
| Spiking audio | SHD | inference (spiking) |
| Drift / few-shot | new class or new operating condition on-device | on-device learning |

## Metrics

Inference: accuracy, LUT/LE, FF, BRAM bits, DSP, Fmax, latency (cycles and µs), throughput, measured µJ/inference,
idle power. Learning: accuracy before/after adaptation, labelled samples needed, energy and cycles per update,
extra memory for learning state.

## Infrastructure

- `golden/tfb/`: Python package (NumPy only) with the integer references.
- `scripts/gen_vectors.py`: random and model-derived vectors for every kernel into `vectors/<kernel>/`.
- `rtl/vhdl/`, `rtl/verilog/`: kernels. `tb/vhdl/`, `tb/verilog/`: file-driven testbenches writing outputs.
- `scripts/run_tests.sh`: GHDL (VHDL) and Icarus Verilog / Verilator (Verilog), compare outputs to golden.
- Later: board harness (UART/SPI host, power capture), scoring rules, results database, website.

## Milestones

| M | Content |
|---|---|
| M0 | Skeleton, conventions, v0 kernels (requant, dense, delta encoder, LIF, NCM) in both HDLs, VHDL tests green — **VHDL done 2026-11-24: 13/13 vector sets bit-exact (with and without stalls), all 5 kernels pass ghdl --synth; Verilog written, not yet simulated** |
| M0b | **CMSIS-NN int8 parity, done 2026-11-25:** 17 int8 operator groups golden bit-exact vs compiled CMSIS-NN (8,327 cases); 12 new kernels (conv2d engine, tconv2d, bmm, pool2d, add, mul, minmax, clamp, softmax, pad, transpose, concat); 86/86 vector sets pass in VHDL with and without stalls; all 17 kernels pass ghdl --synth; Verilog written, not yet simulated |
| M1 | Verilog simulator available; both HDLs green in CI; conv1d/pool/argmax; one end-to-end vibration model |
| M2 | MLPerf Tiny models (int8) end-to-end in simulation; synthesis on Cyclone IV + one more vendor |
| M3 | On-device learning set (SGD last layer, NCM, ISI-table update) + drift protocol |
| M4 | Board measurement harness, energy numbers on 2+ boards, paper draft |
