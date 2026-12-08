# TinyML-FPGA-BENCH Leaderboard

> **Auto-generated** from validated JSON records in `results/submissions/` via `python -m benchmarks leaderboard`.
> Do not edit manually; submit a JSON record following [docs/BENCHMARK_SPEC.md](../docs/BENCHMARK_SPEC.md).

- **Suite version**: `0.2.0`
- **Validated submissions**: `5`

## Closed Division (Hardware Verified)

_No submissions yet. See [docs/BENCHMARK_SPEC.md](../docs/BENCHMARK_SPEC.md) to submit the first hardware result._

## Open Division (Hardware Verified)

_No submissions yet. See [docs/BENCHMARK_SPEC.md](../docs/BENCHMARK_SPEC.md) to submit the first hardware result._

## Simulation Reference Baselines (Cycle-Accurate RTL)

| Task | Model | Platform / HDL | Bit-Exact | MACs | ROM (KiB) | Latency (cycles) | Throughput (cyc/inf) | Latency @ Clk (ms) |
|---|---|---|---|---:|---:|---:|---:|---:|
| Anomaly Detection (AD01) | `ad01_int8.tflite` | GHDL 4.1 (VHDL-2008) (VHDL-2008) | Yes (4 inputs) | 264,192 | 277.6 | 268,177 | 99,711 | 5.36 @ 50 MHz |
| Streaming Wakeword (SWW) | `str_ww_ref_model.tflite` | GHDL 4.1 (VHDL-2008) (VHDL-2008) | Yes (4 inputs) | 826,368 | 54.8 | 857,344 | 422,271 | 17.15 @ 50 MHz |
| Keyword Spotting (KWS) | `kws_ref_model.tflite` | GHDL 4.1 (VHDL-2008) (VHDL-2008) | Yes (4 inputs) | 2,656,768 | 28.4 | 2,810,552 | 616,008 | 56.21 @ 50 MHz |
| Visual Wake Words (VWW) | `vww_96_int8.tflite` | GHDL 4.1 (VHDL-2008) (VHDL-2008) | Yes (2 inputs) | 7,489,664 | 235.3 | 7,986,379 | 829,430 | 159.73 @ 50 MHz |
| Image Classification (ResNet-8) | `pretrainedResnet_quant.tflite` | GHDL 4.1 (VHDL-2008) (VHDL-2008) | Yes (4 inputs) | 12,501,632 | 79.6 | 12,481,357 | 5,308,385 | 249.63 @ 50 MHz |

---

### Notes
- **Bit-exact** means 100% integer output identity against TensorFlow Lite Micro (`tflite-micro`) on every tested input, with and without pseudo-random `valid/ready` handshake stalls.
- **Simulation Reference** latencies reflect 1 MAC/cycle per convolution engine at the nominal clock (`50 MHz` for DE0-Nano reference). Hardware Fmax, LUT/BRAM utilization, and shunt-measured board energy belong exclusively in the Closed and Open hardware divisions.
