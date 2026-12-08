# TinyML-FPGA-BENCH Specification (v0.2.0)

This document defines the benchmark tracks, divisions, verification rules, measurement methodology, and submission workflow for **TinyML-FPGA-BENCH**.

## 1. Benchmark Tracks

| Track | Scope | Reference Tasks | Primary Metrics |
|---|---|---|---|
| `inference` | Quantized int8 TinyML inference anchored to **MLPerf Tiny v1.3** | `ad01` (ToyADMOS), `sww` (Speech Commands v1.3), `kws` (Speech Commands v2), `vww` (Visual Wake Words 96×96), `ic` (CIFAR-10 ResNet-8) | Latency (cycles & ms), Throughput (inf/s), LUT/LE, FF, BRAM bits, DSPs, Fmax, Energy (µJ/inf) |
| `spiking` | Multiplier-light event-driven / neuromorphic inference | `spiking-shd` (planned; `tfb_delta_encoder` + `tfb_lif_layer` kernels ready) | Latency, LUT/LE, BRAM bits, Energy (µJ/inf) |
| `learning` | On-device continual learning and drift adaptation directly on FPGA fabric | `odl-vibration` (planned; `tfb_ncm` kernel ready) | Accuracy before/after adaptation, labeled samples, update cycles, update energy (µJ), extra state bytes |

All canonical task definitions, model SHA-256 digests, and target platforms live in [benchmarks/registry.json](../benchmarks/registry.json).

## 2. Divisions

Submissions are strictly separated into three divisions so cycle-accurate simulations, fixed-model hardware measurements, and custom architectural explorations are never conflated:

### 2.1 `closed` (Hardware Verified, Fixed Model)
- **Model**: Must use the exact pinned reference `.tflite` model (`model.sha256` must match [benchmarks/registry.json](../benchmarks/registry.json)).
- **Bit-exactness**: Must set `verification.bit_exact = true` against the TensorFlow Lite Micro (`tflite-micro`) runtime on every tested input, with `valid/ready` handshake stall testing enabled.
- **Hardware metrics**: Must report post-place-and-route `metrics.resources` (`luts_or_les`, `registers`, `bram_bits`, `dsp_blocks`, `fmax_mhz`) from the target vendor toolchain (slow timing corner).
- **Goal**: Apples-to-apples comparison of FPGA microarchitectures, memory hierarchies, and vendor toolchains executing identical arithmetic.

### 2.2 `open` (Hardware Verified, Custom Architecture / Quantization)
- **Model**: Custom architectures, structured pruning, weight compression, mixed/sub-8-bit precision, or alternative training pipelines are allowed.
- **Quality**: Must report `verification.quality` (`metric`, `value`, `samples`) evaluated on the official task test split and meet or document deviation from the task `quality_target`.
- **Hardware metrics**: Must report post-place-and-route `metrics.resources`.
- **Goal**: Encourage algorithmic + hardware co-design while keeping full reproducibility.

### 2.3 `simulation-reference` (Cycle-Accurate RTL Baseline)
- **Purpose**: Reproducible cycle-accurate simulation baselines (GHDL VHDL-2008, Icarus Verilog-2005, or Verilator) verified bit-exact against TFLite Micro prior to hardware place-and-route and board energy measurement.
- **Rules**: Must report exact `latency_cycles`, `throughput_cycles`, nominal reference `clock_mhz`, and `verification.bit_exact`. Hardware resource and board energy fields remain `null` until physically synthesized/measured and submitted under `closed` or `open`.

## 3. Target Low-Cost FPGA Platforms

| Platform ID | Board | Device | Logic | On-Chip RAM | DSPs | Nominal Clk |
|---|---|---|---:|---:|---:|---:|
| `de0nano-ep4ce22` | Terasic DE0-Nano | Intel Cyclone IV E `EP4CE22F17C6` | 22,320 LEs | 594 Kbit (M9K) | 66 (9×9) | 50 MHz |
| `ice40up5k` | iCE40UP5K-B-EVN / UPduino | Lattice `iCE40UP5K-SG48` | 5,280 LUT4 | 120 Kbit EBR + 1,024 Kbit SPRAM | 8 | 24 MHz |
| `tangnano-9k` | Sipeed Tang Nano 9K | Gowin `GW1NR-LV9QN88PC6/I5` | 8,640 LUT4 | 468 Kbit BSRAM | 20 | 27 MHz |
| `arty-a7-35t` | Digilent Arty A7-35T | AMD Artix-7 `XC7A35T` | 20,800 LUT6 | 1,800 Kbit BRAM | 90 | 100 MHz |

## 4. Metric Definitions & Measurement Protocol

1. **Single-Inference Latency (`latency_cycles`, `latency_ms`)**:
   - Measured from the clock cycle of the **first accepted input beat** (`in_valid && in_ready`) to the clock cycle of the **last accepted output beat** (`out_valid && out_ready`), with no external stalls (`out_ready = 1`).
   - `latency_ms = latency_cycles / (clock_mhz * 1000)` must agree within 2%.
2. **Pipelined Throughput (`throughput_cycles`, `throughput_inf_per_s`)**:
   - Average cycles per inference over back-to-back streaming inputs once the inter-layer pipeline is full: `(total_cycles_N - latency_cycles) / (N - 1)`.
3. **FPGA Resource Utilization (`metrics.resources`)**:
   - Reported after full place-and-route (fitter/implementation), **not** pre-fit synthesis estimates.
   - `fmax_mhz` must be the **restricted Fmax** at the worst-case slow corner (e.g., Quartus Slow 1200 mV 85 °C).
4. **Power & Energy (`metrics.power_energy`)**:
   - **Measured, not estimated**: `measurement_method` must explicitly label whether power was obtained via `measured_shunt` (core-rail shunt resistor), `measured_board` (board-level supply meter), `vendor_estimate` (e.g., Quartus Power Analyzer), or `none`.
   - `energy_per_inference_uj = active_power_mw * latency_ms` (or integrated energy over a back-to-back burst divided by inference count). Idle/static board power should be reported alongside active power.
5. **On-Device Learning (`metrics.learning`)**:
   - Report pre-adaptation accuracy, post-adaptation accuracy, number of labeled adaptation samples, cycles and energy per update step, and additional on-chip memory bytes required for mutable learning state.

## 5. Submission & Validation Workflow

1. Create a JSON file under `results/submissions/<release-or-org>/<submission_id>.json` matching [benchmarks/schema/submission.schema.json](../benchmarks/schema/submission.schema.json).
2. Validate locally and regenerate the leaderboard:
   ```bash
   python -m benchmarks validate
   python -m benchmarks leaderboard
   python -m unittest discover -s tests -v
   ```
3. Open a pull request using the repository PR template. GitHub Actions CI automatically verifies schema validity, task/platform registry membership, timing consistency, and leaderboard freshness.
