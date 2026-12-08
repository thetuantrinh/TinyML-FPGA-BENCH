# TinyML-FPGA-BENCH

[![CI](https://github.com/thetuantrinh/TinyML-FPGA-BENCH/actions/workflows/ci.yml/badge.svg)](https://github.com/thetuantrinh/TinyML-FPGA-BENCH/actions/workflows/ci.yml)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
[![HDL: VHDL-2008 & Verilog-2005](https://img.shields.io/badge/HDL-VHDL--2008%20%7C%20Verilog--2005-0a7ea4.svg)](docs/KERNELS.md)
[![Benchmark Suite: v0.2.0](https://img.shields.io/badge/suite-v0.2.0-brightgreen.svg)](docs/BENCHMARK_SPEC.md)

An open, reproducible **benchmark suite, dual-HDL kernel library, and model compiler** for **TinyML inference and on-device learning on low-cost FPGAs**.

Every kernel is specified by an integer **Python golden model**, implemented with identical interfaces in both **VHDL-2008** and **Verilog-2005**, and verified **bit for bit** against microcontroller reference runtimes:

- **[CMSIS-NN](https://github.com/ARM-software/CMSIS-NN)**: 17 int8 operator groups cross-checked bit-exact against the compiled ARM CMSIS-NN pure-C reference library (`scripts/xcheck_cmsis.py`).
- **[MLPerf Tiny v1.3](https://github.com/mlcommons/tiny)**: All five official int8 reference models compile directly to streaming RTL via `tfbc` and match the **TensorFlow Lite Micro** runtime on every intermediate and output tensor.

---

## Architecture Overview

```mermaid
flowchart LR
    M["Trained Model<br/>.tflite · .keras · .h5 · .onnx · .pt"] --> C["tfbc Compiler<br/>(TFLM Lowering + Check)"]
    G["Integer Golden Models<br/>(golden/tfb/)"] --> V["Deterministic Vectors<br/>(108 sets, 21 kernels)"]
    C --> RTL["Dual-HDL Streaming RTL<br/>(VHDL-2008 & Verilog-2005)"]
    V --> SIM["Bit-Exact RTL Sim & Synth<br/>(GHDL / Icarus / Quartus)"]
    RTL --> SIM
    RTL --> HW["Low-Cost FPGA Harness<br/>(DE0-Nano UART + Shunt Power)"]
    SIM --> LB["Validated Registry &<br/>Leaderboard (results/)"]
    HW --> LB
```

## Suite Status

| Component | Status | Verification |
|---|---|---|
| **Golden Models vs. CMSIS-NN C** | 17 int8 operator groups | Bit-exact (`scripts/xcheck_cmsis.py`) |
| **VHDL-2008 Kernels** | **21 / 21 kernels** | **108 / 108 vector sets** bit-exact in GHDL (`STALL=1` & `STALL=0`), **21 / 21** pass `ghdl --synth` |
| **Verilog-2005 Kernels** | **21 / 21 kernels** | Matching testbenches written; simulated via Icarus Verilog in CI |
| **Model Compiler (`tfbc`)** | `.tflite`, `.keras`/`.h5`, SavedModel, `.onnx`, `.pt`/`.pth` → VHDL + Verilog | Checked tensor by tensor against `tflite-micro`; supports `--linebuf` row buffering |
| **MLPerf Tiny v1.3 Inference** | AD01, SWW, KWS, VWW, ResNet-8 | All 5 models bit-exact vs. TFLM in VHDL simulation ([Leaderboard](results/LEADERBOARD.md)) |
| **Benchmark Infrastructure** | Formal spec, JSON Schema, validator, leaderboard generator, cross-platform CLI | Automated in CI (`python -m benchmarks validate` & `--check`) |
| **Hardware Synthesis & Board Energy** | DE0-Nano Quartus + UART harness ready (`board/`) | Hardware Closed/Open submissions & multi-vendor synthesis in progress ([ROADMAP.md](ROADMAP.md)) |

---

## MLPerf Tiny v1.3 Reference Baselines

Validated simulation-reference baselines from [`results/LEADERBOARD.md`](results/LEADERBOARD.md) (1 MAC/cycle per conv engine, 50 MHz DE0-Nano reference clock):

| Task | Model | MACs | ROM (KiB) | vs. TFLite Micro | Latency (cycles) | Throughput (cyc/inf) | Latency @ 50 MHz |
|---|---|---:|---:|---|---:|---:|---:|
| Anomaly Detection | `ad01_int8.tflite` | 264,192 | 277.6 | Bit-exact (4 inputs) | 268,177 | 99,711 | 5.36 ms |
| Streaming Wakeword | `str_ww_ref_model.tflite` | 826,368 | 54.8 | Bit-exact (4 inputs) | 857,344 | 422,271 | 17.15 ms |
| Keyword Spotting | `kws_ref_model.tflite` | 2,656,768 | 28.4 | Bit-exact (4 inputs) | 2,810,552 | 616,008 | 56.21 ms |
| Visual Wake Words | `vww_96_int8.tflite` | 7,489,664 | 235.3 | Bit-exact (2 inputs) | 7,986,379 | 829,430 | 159.73 ms |
| Image Classification | `pretrainedResnet_quant.tflite` | 12,501,632 | 79.6 | Bit-exact (4 inputs) | 12,481,357 | 5,308,385 | 249.63 ms |

> Hardware place-and-route metrics (LE/LUT, BRAM, DSP, Fmax) and shunt-measured board energy are tracked separately in the **Closed** and **Open** hardware divisions; see [docs/BENCHMARK_SPEC.md](docs/BENCHMARK_SPEC.md).

---

## Quick Start

Requirements: Python ≥ 3.10 with NumPy, [GHDL](https://github.com/ghdl/ghdl) ≥ 4.1, and optionally [Icarus Verilog](https://github.com/steveicarus/iverilog) ≥ 12. The unified CLI works natively on **Linux, macOS, and Windows**.

### 1. Install & Verify Kernels

```bash
pip install -e .                              # or: pip install -r requirements.txt
python -m benchmarks info                     # print suite summary and detected simulators
python -m benchmarks vectors                  # generate all 108 deterministic golden vector sets
python -m benchmarks sim --stall 1            # simulate all 21 kernels with random handshake stalls
python -m benchmarks sim --stall 0            # simulate all 21 kernels back-to-back (no stalls)
python -m benchmarks synth                    # verify VHDL synthesizability (ghdl --synth)
python -m unittest discover -s tests -v       # run golden, RTL parity, and schema unit tests
```

Run a single kernel or cross-check against ARM CMSIS-NN:

```bash
python -m benchmarks sim --filter conv2d      # filter vector sets by substring
bash scripts/build_cmsisnn_ref.sh             # build pure-C CMSIS-NN reference (testing only)
python scripts/xcheck_cmsis.py                # cross-check golden models vs. CMSIS-NN C
```

### 2. Compile & Simulate a Model (`tfbc`)

Install compiler dependencies (`pip install -r compiler/requirements.txt`), fetch the pinned MLPerf Tiny models, and compile:

```bash
bash models/mlperf_tiny/fetch.sh
compiler/tfbc.sh models/mlperf_tiny/kws_ref_model.tflite --out build/kws --name kws --linebuf
cd build/kws && bash run_sim.sh               # simulate generated RTL and compare bit-exact vs. TFLM
```

`--linebuf` switches every convolution from full-frame buffering to a circular `(KH - 1) * DY + 1`-row line buffer—producing identical outputs while cutting KWS on-chip memory from ~810 Kbit to ~300 Kbit (fitting inside a Cyclone IV EP4CE22's 594 Kbit M9K).

### 3. Synthesize & Deploy on DE0-Nano

```bash
# Vendor synthesis (Intel Quartus Prime Lite; set QUARTUS_BIN=<quartus/bin>)
bash scripts/quartus_synth.sh                         # all kernels -> build/quartus/summary.csv
bash scripts/quartus_model.sh build/kws [DEVICE]      # compiled design -> build/quartus/models.csv

# DE0-Nano UART harness (GPIO_0 pins D3/C3, 3.3 V)
python board/make_board.py build/kws                  # generates build/kws/board/ (top, QSF/SDC, TB)
bash board/sim_board.sh build/kws                     # full UART harness simulation in GHDL
bash board/build_board.sh build/kws                   # Quartus -> build/kws/board/output_files/de0nano.sof
quartus_pgm -m jtag -o "p;build/kws/board/output_files/de0nano.sof"
python board/host/tfb_host.py --design build/kws --port /dev/ttyUSB0 --log run.csv
```

### 4. Validate & Submit Benchmark Results

```bash
python -m benchmarks validate                 # validate all JSON records in results/submissions/
python -m benchmarks leaderboard              # regenerate results/LEADERBOARD.md & leaderboard.csv
python -m benchmarks leaderboard --check      # verify leaderboard is in sync (CI gate)
```

---

## Repository Layout

| Path | Description |
|---|---|
| [`benchmarks/`](benchmarks/) | Benchmark suite registry (`registry.json`), JSON Schema (`schema/`), validator, leaderboard generator, and cross-platform CLI (`cli.py`) |
| [`results/`](results/) | Validated JSON benchmark submissions (`submissions/`) and auto-generated [`LEADERBOARD.md`](results/LEADERBOARD.md) / `leaderboard.csv` |
| [`golden/tfb/`](golden/tfb/) | Pure-integer NumPy golden models—the formal specification of every kernel |
| [`rtl/vhdl/`](rtl/vhdl/), [`rtl/verilog/`](rtl/verilog/) | 21 vendor-neutral synthesizable kernels in VHDL-2008 and Verilog-2005 |
| [`tb/vhdl/`](tb/vhdl/), [`tb/verilog/`](tb/verilog/) | 21 paired file-driven testbenches with pseudo-random handshake stalls |
| [`compiler/`](compiler/) | `tfbc`: multi-framework trained model → streaming VHDL/Verilog compiler ([README](compiler/README.md)) |
| [`board/`](board/) | Terasic DE0-Nano UART harness generator, Quartus build flow, and host verifier ([README](board/README.md)) |
| [`models/mlperf_tiny/`](models/mlperf_tiny/) | Pinned MLPerf Tiny v1.3 model fetcher (`fetch.sh`) and detailed notes ([RESULTS.md](models/mlperf_tiny/RESULTS.md)) |
| [`scripts/`](scripts/) | Vector generators, CMSIS-NN cross-check, Quartus synthesis scripts, and MLPerf batch runners |
| [`tests/`](tests/) | Automated Python unit tests (golden math, dual-HDL parity, schema/leaderboard validation) |
| [`docs/`](docs/) | Formal [Benchmark Spec](docs/BENCHMARK_SPEC.md), [Architecture](docs/ARCHITECTURE.md), and [Kernel Catalog](docs/KERNELS.md) |

---

## Documentation

- [Benchmark Specification & Submission Rules](docs/BENCHMARK_SPEC.md)
- [System Architecture & Fixed-Point Semantics](docs/ARCHITECTURE.md)
- [Complete 21-Kernel Catalog](docs/KERNELS.md)
- [TFLite Micro 118-Operator Coverage](LAYERS.md)
- [Model Compiler (`tfbc`) Guide](compiler/README.md)
- [DE0-Nano Hardware Harness Guide](board/README.md)
- [Project Roadmap](ROADMAP.md) & [Changelog](CHANGELOG.md)

## Contributing, License & Citation

- Contributions (new kernels, FPGA platform ports, and hardware benchmark submissions) are welcome—see [CONTRIBUTING.md](CONTRIBUTING.md) and [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md).
- Security disclosures: see [SECURITY.md](SECURITY.md).
- Licensed under the [Apache License 2.0](LICENSE) (matching CMSIS-NN and MLPerf Tiny); third-party attributions are in [NOTICE](NOTICE).
- If you use **TinyML-FPGA-BENCH** in research, please cite it via [CITATION.cff](CITATION.cff).
