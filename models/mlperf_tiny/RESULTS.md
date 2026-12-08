# MLPerf Tiny v1.3 Reference Models on TinyML-FPGA-BENCH

> Canonical machine-readable records for these baselines live in [`results/submissions/v0.1.0/`](../../results/submissions/v0.1.0/) and are aggregated in [`results/LEADERBOARD.md`](../../results/LEADERBOARD.md).

- **Source models**: `https://github.com/mlcommons/tiny`, commit `4addd0fa08d216e20637637874e084895f289da4` (Apache-2.0, see [LICENSE.md](LICENSE.md)). Fetch and verify SHA-256 checksums via `bash models/mlperf_tiny/fetch.sh`.
- **Compilation & verification flow**: `compiler/tfbc.sh <model> --out build/mlperf/<name>`. The compiler checks every intermediate tensor against the `tflite-micro` runtime, emits VHDL-2008 + Verilog-2005 RTL, and simulates the generated VHDL in GHDL with and without random handshake stalls.

## Official INT8 `.tflite` Simulation Baselines

| Task | Model | Ops | Kernels | MACs | Weights ROM | VHDL vs. TFLM | Latency (cycles) | Throughput (cyc/inf) |
|---|---|---|---:|---:|---:|---|---:|---:|
| Anomaly Detection | `ad01_int8` (FC autoencoder, 640 in) | 10 FC | 10 | 264,192 | 277.6 KiB | Bit-exact (4 inputs) | 268,177 | 99,711 |
| Streaming Wakeword (v1.3) | `str_ww_ref_model` (1D DS-CNN) | 4 conv, 4 dw, FC, softmax | 10 | 826,368 | 54.8 KiB | Bit-exact (4 inputs) | 857,344 | 422,271 |
| Keyword Spotting | `kws_ref_model` (2D DS-CNN) | 5 conv, 4 dw, avgpool, FC, softmax | 12 | 2,656,768 | 28.4 KiB | Bit-exact (4 inputs) | 2,810,552 | 616,008 |
| Visual Wake Words | `vww_96_int8` (MobileNetV1 0.25) | 14 conv, 13 dw, avgpool, FC, softmax | 30 | 7,489,664 | 235.3 KiB | Bit-exact (2 inputs) | 7,986,379 | 829,430 |
| Image Classification | `pretrainedResnet_quant` (ResNet-8) | 9 conv, 3 add, avgpool, FC, softmax | 21 (15 + 3 fork + 3 join) | 12,501,632 | 79.6 KiB | Bit-exact (4 inputs) | 12,481,357 | 5,308,385 |

### Architectural Notes
- **Latency vs. Throughput**: Latency counts single-inference cycles with no stalls; throughput is the steady-state average cycles per inference under back-to-back inputs across the pipelined layer cascade (1 MAC/cycle per conv engine).
- **ResNet-8 Parallelism**: Single-inference latency (`12,481,357` cycles) is slightly below total MACs (`12,501,632`) because 1×1 shortcut convolutions run concurrently with the main residual branches.
- **On-Chip Memory**: The ROM column counts weights/constants only; activation buffers are additional. With `--linebuf`, KWS and SWW fit comfortably within the Terasic DE0-Nano's 594 Kbit (74 KiB) M9K budget. AD01, VWW, and ResNet-8 require a larger device or external weight streaming (planned).

## Keras `.h5` Frontend Format Verification

`ad01.h5`, `str_ww_ref_model.h5`, `vww_96.h5`, and `pretrainedResnet.h5` are re-quantized through the Keras/TF frontend (`tf_keras` for legacy Keras 2 `.h5` files) using synthetic calibration data to validate format ingestion. All four compile cleanly and match TFLite Micro bit for bit in VHDL simulation.
