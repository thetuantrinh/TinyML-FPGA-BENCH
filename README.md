# TinyML-FPGA-BENCH

[![ci](https://github.com/thetuantrinh/TinyML-FPGA-BENCH/actions/workflows/ci.yml/badge.svg)](https://github.com/thetuantrinh/TinyML-FPGA-BENCH/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)

An HDL-native kernel library, model compiler and benchmark suite for **TinyML inference and on-device learning on
low-cost FPGAs**. Every kernel exists in **VHDL-2008 and Verilog-2005** with identical ports, and is checked bit for
bit against an integer **Python golden model**.

Its two reference points are:

- **[CMSIS-NN](https://github.com/ARM-software/CMSIS-NN)**: the int8 kernels reproduce the CMSIS-NN / TensorFlow
  Lite Micro arithmetic exactly (per-channel requantisation, rounding, saturation). The golden models are
  cross-checked against the compiled CMSIS-NN C library.
- **[MLPerf Tiny](https://github.com/mlcommons/tiny)**: the five reference models compile to VHDL and match the
  TFLite Micro runtime on every output.

## Status

| Part | State |
|---|---|
| Golden models vs CMSIS-NN C library | 17 operator groups bit-exact (`scripts/xcheck_cmsis.py`) |
| VHDL kernels | 18 kernels, 91/91 vector sets bit-exact in GHDL 4.1, with and without handshake stalls; all pass `ghdl --synth` |
| Verilog kernels | written, **not yet simulated** (the CI `verilog` job, Icarus Verilog 12, is the first run) |
| Model compiler `tfbc` | `.tflite`, `.keras`/`.h5`, SavedModel, `.onnx`, `.pt`/`.pth` → VHDL + Verilog; checked tensor by tensor against TFLite Micro |
| MLPerf Tiny | AD, streaming wakeword, KWS, VWW and ResNet-8 bit-exact vs TFLite Micro in VHDL simulation ([results](models/mlperf_tiny/RESULTS.md)) |
| Vendor synthesis (Fmax, LUT, BRAM), board energy, on-device learning beyond NCM | planned ([ROADMAP.md](ROADMAP.md)) |

## Repository layout

| Path | Content |
|---|---|
| `golden/tfb/` | Integer reference models (NumPy only): the specification of every kernel |
| `rtl/vhdl/`, `rtl/verilog/` | Synthesizable kernels, vendor-neutral (inferred RAM/ROM, no primitives) |
| `tb/vhdl/`, `tb/verilog/` | File-driven testbenches with pseudo-random stalls on both handshakes |
| `vectors/<kernel>_<k>/` | Test vectors: `params.txt`, `in.txt`, `expected.txt`, `*.mem` |
| `scripts/` | Vector generators, test runner, synthesis check, CMSIS-NN cross-check |
| `compiler/` | `tfbc`: trained model → streaming VHDL/Verilog design + testbench ([README](compiler/README.md)) |
| `models/mlperf_tiny/` | MLPerf Tiny results; `fetch.sh` downloads the models |
| `board/` | DE0-Nano UART harness generator (`make_board.py`), harness simulation, Quartus build, PC host script |
| [`LAYERS.md`](LAYERS.md) | Coverage of the 118 TFLite Micro operators |

## Quick start

Requirements: Python ≥ 3.10 with NumPy, [GHDL](https://github.com/ghdl/ghdl) ≥ 4.1, optionally
[Icarus Verilog](https://github.com/steveicarus/iverilog) ≥ 12.

```bash
pip install -r requirements.txt
python scripts/gen_vectors.py              # golden vectors for every kernel
bash scripts/run_tests.sh                  # all kernels (GHDL, and Icarus if found); or: run_tests.sh conv2d
STALL=0 bash scripts/run_tests.sh          # without handshake stalls
bash scripts/synth_check.sh                # synthesizability (ghdl --synth)

bash scripts/build_cmsisnn_ref.sh          # build the CMSIS-NN C library (downloaded, test use only)
python scripts/xcheck_cmsis.py             # golden models vs CMSIS-NN
```

Tool paths can be set with `GHDL=`, `IVERILOG=`, `CMSISNN_LIB=` and `TFBC_PYTHON=`.

Vendor synthesis (Intel Quartus Prime Lite, Cyclone IV EP4CE22 by default; `QUARTUS_BIN=` points to its `bin`):

```bash
bash scripts/quartus_synth.sh                       # every kernel -> build/quartus/summary.csv
bash scripts/quartus_model.sh build/kws [DEVICE]    # a compiled design -> build/quartus/models.csv
```

Quartus Lite does not read files during VHDL elaboration (ROMs would silently become zero). The kernels therefore
accept the ROM contents as `integer_vector` generics (`W_INIT`, `B_INIT`, `M_INIT`, `S_INIT`, `LUT_INIT`), and the
compiler writes them as a VHDL package (`rtl/tfb_<name>_rom.vhd`).

Compile a model (needs `pip install -r compiler/requirements.txt`):

```bash
bash models/mlperf_tiny/fetch.sh
compiler/tfbc.sh models/mlperf_tiny/kws_ref_model.tflite --out build/kws --name kws --linebuf
cd build/kws && bash run_sim.sh            # simulate and compare with TFLite Micro
```

`--linebuf` makes every convolution keep only `(KH-1)*DY+1` input rows instead of the whole frame: same outputs,
far less memory, and layers overlap. KWS then needs about 300 kbit instead of 810 kbit of on-chip memory.

Run a design on a DE0-Nano (UART on GPIO_0 pins D3/C3, 3.3 V):

```bash
python board/make_board.py build/kws              # writes build/kws/board/ (top, Quartus project, testbench)
bash board/sim_board.sh build/kws                 # whole harness in GHDL, outputs vs TFLM
bash board/build_board.sh build/kws               # Quartus -> build/kws/board/output_files/de0nano.sof
quartus_pgm -m jtag -o "p;build/kws/board/output_files/de0nano.sof"
python board/host/tfb_host.py --design build/kws --port /dev/ttyUSB0
```

## Kernels

Spiking and learning kernels:

| Kernel | Function |
|---|---|
| `tfb_requant` | `y = clamp(zp + round((acc*M) >> S), lo, hi)`, int32 → int8 |
| `tfb_dense` | int8 fully connected layer + bias + requant, 1 MAC/cycle |
| `tfb_delta_encoder` | send-on-delta spike encoder (up/down) |
| `tfb_lif_layer` | H LIF neurons, shift leak, reset by subtraction, no multiplier |
| `tfb_ncm` | **on-device learning**: EMA nearest-class-mean classifier, no multiplier or divider |

CMSIS-NN compatible int8 kernels:

| Kernel | CMSIS-NN function(s) |
|---|---|
| `tfb_conv2d` | `arm_convolve_wrapper_s8` (incl. 1x1, 1xN, conv1d), grouped conv, `arm_depthwise_conv_wrapper_s8`, `arm_fully_connected_s8` / `_per_channel_s8` |
| `tfb_tconv2d` | `arm_transpose_conv_s8` |
| `tfb_bmm` | `arm_batch_matmul_s8` |
| `tfb_pool2d` | `arm_max_pool_s8`, `arm_avgpool_s8` |
| `tfb_add`, `tfb_mul` | `arm_elementwise_add_s8`, `arm_elementwise_mul_s8` |
| `tfb_minmax` | `arm_maximum_s8`, `arm_minimum_s8` |
| `tfb_clamp` | `arm_relu_q7`, `arm_relu6_s8`, fused activations |
| `tfb_softmax` | `arm_softmax_s8` |
| `tfb_pad`, `tfb_transpose`, `tfb_concat` | `arm_pad_s8`, `arm_transpose_s8`, `arm_concatenation_s8_{x,y,z,w}` |

Compiler support kernels: `tfb_mean` (TFLM int8 MEAN), `tfb_lut` (any int8 unary op as a 256-entry table),
`tfb_fork`, `tfb_join`. Not yet: int16 and int4 variants, LSTM, SVDF.

Conventions: synchronous active-high `rst`; `in_valid/in_ready` and `out_valid/out_ready` handshakes (a beat
transfers when both are high on a rising edge); memories load from hex `.mem` files.

## MLPerf Tiny (int8 reference models, VHDL simulation)

| Task | Model | MACs | Weights | vs TFLite Micro | Latency at 50 MHz |
|---|---|---:|---:|---|---:|
| Anomaly detection | ad01_int8 | 264 k | 277.6 KiB | bit-exact | 5.4 ms |
| Streaming wakeword | str_ww_ref_model | 826 k | 54.8 KiB | bit-exact | 17 ms |
| Keyword spotting | kws_ref_model | 2.66 M | 28.4 KiB | bit-exact | 56 ms |
| Visual wake words | vww_96_int8 | 7.49 M | 235.3 KiB | bit-exact | 160 ms |
| Image classification | ResNet-8 | 12.5 M | 79.6 KiB | bit-exact | 250 ms |

Latency is simulated cycles for one input at one MAC per cycle per conv engine. Fmax, resources and energy on
hardware are not measured yet. Details are in [RESULTS.md](models/mlperf_tiny/RESULTS.md).

## Contributing, license, citation

See [CONTRIBUTING.md](CONTRIBUTING.md). Licensed under the [Apache License 2.0](LICENSE), like CMSIS-NN and
MLPerf Tiny; third-party notices are in [NOTICE](NOTICE). To cite this project, use [CITATION.cff](CITATION.cff).
