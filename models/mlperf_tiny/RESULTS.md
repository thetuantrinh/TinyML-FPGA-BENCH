# MLPerf Tiny reference models on TinyML-FPGA-BENCH (tfbc compiler)

Models: github.com/mlcommons/tiny, commit 4addd0f (2026-07-13), `benchmark/training/*/trained_models`
(Apache-2.0, see LICENSE.md). All five tasks of the current suite (v1.3).

Flow per model: `compiler/tfbc.sh <model> --out build/mlperf/<n>`. The compiler checks every intermediate tensor
of the lowered graph against the TFLite Micro runtime, then simulates the generated VHDL (GHDL 4.1). It
compares the outputs bit for bit with TFLM, with and without random handshake stalls.

## Official int8 `.tflite` models (2026-11-25)

| Task | Model | Ops (TFLite) | Kernels | MACs | Weights + constants | VHDL vs TFLM | Latency (cycles) | Throughput (cycles/inf.) |
|---|---|---|---|---:|---:|---|---:|---:|
| Anomaly detection | ad01_int8 (FC autoencoder, 640 in) | 10 FC | 10 | 264,192 | 277.6 KiB | bit-exact (4 inputs) | 268,177 | 99,711 |
| Streaming wakeword (v1.3) | str_ww_ref_model (1D DS-CNN) | 4 conv, 4 dw, FC, softmax | 10 | 826,368 | 54.8 KiB | bit-exact (4) | 857,344 | 422,271 |
| Keyword spotting | kws_ref_model (DS-CNN) | 5 conv, 4 dw, avgpool, FC, softmax | 12 | 2,656,768 | 28.4 KiB | bit-exact (4) | 2,810,552 | 616,008 |
| Visual wake words | vww_96_int8 (MobileNetV1 0.25, 96x96) | 14 conv, 13 dw, avgpool, FC, softmax | 30 | 7,489,664 | 235.3 KiB | bit-exact (2) | 7,986,379 | 829,430 |
| Image classification | pretrainedResnet_quant (ResNet-8, CIFAR-10) | 9 conv, 3 add, avgpool, FC, softmax | 15 (+3 fork, 3 join) | 12,501,632 | 79.6 KiB | bit-exact (4) | 12,481,357 | 5,308,385 |

- **Latency**: one input, no stalls, from the first input beat to the last output beat. **Throughput**: average
  cycles per inference with back-to-back inputs. The layers form a pipeline (each kernel buffers one frame), so
  throughput is set by the slowest layer. One MAC per cycle per conv engine. At 50 MHz, latency is 5.4 ms (AD),
  17 ms (SWW), 56 ms (KWS), 160 ms (VWW) and 250 ms (IC). Fmax has not been measured yet.
- ResNet latency is just below its MAC count because the shortcut convolutions run in parallel with the main
  branch.
- **Memory**: the weights column counts only ROM. Frame buffers (one input frame per kernel) come on top. The
  DE0-Nano (Cyclone IV EP4CE22) has 594 Kbit (74 KiB) of M9K: KWS and SWW fit on-chip. AD, VWW and IC need a
  larger device or weights in external memory (future work: weight streaming).

## Keras `.h5` sources (format test, random calibration)

vww_96.h5, pretrainedResnet.h5, ad01.h5 and str_ww_ref_model.h5 are re-quantised by the compiler. Calibration
used random data, so this tests the format path, not accuracy. All four compile, and their generated VHDL is
bit-exact with TFLM (1 input each). Legacy Keras 2 files load through `tf_keras`.

Not yet done: Verilog simulation (no simulator installed), synthesis on the target FPGAs (Fmax, LUT/BRAM use),
and accuracy on the MLPerf Tiny test sets. Accuracy equals TFLM's by construction, since the outputs are
bit-exact.
