# Changelog

All notable changes to **TinyML-FPGA-BENCH** are documented in this file. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [0.2.0] - 2026-12-08

### Added
- **Formal Benchmark Suite Architecture**:
  - Canonical benchmark registry (`benchmarks/registry.json`) defining tasks, SHA-256 pinned models, target low-cost FPGA platforms, and all 21 RTL kernels.
  - JSON Schema (`benchmarks/schema/submission.schema.json`), standalone semantic validator (`benchmarks/validate.py`), and auto-generated leaderboard builder (`benchmarks/leaderboard.py` → `results/LEADERBOARD.md` & `results/leaderboard.csv`).
  - Five validated MLPerf Tiny v1.3 simulation-reference JSON submissions in `results/submissions/v0.1.0/`.
- **Unified Cross-Platform CLI (`benchmarks/cli.py`, `tfb-bench`)** & packaging (`pyproject.toml`, `Makefile`) supporting Linux, macOS, and Windows natively (`info`, `vectors`, `sim`, `synth`, `validate`, `leaderboard`).
- **Complete 21-Kernel Verification**: Added standalone VHDL-2008 & Verilog-2005 testbenches and deterministic golden vector generators (`scripts/vec_stream.py`) for `tfb_fork`, `tfb_join`, and `tfb_lut`, bringing verified coverage to 21/21 kernels and 108/108 vector sets.
- **Automated Python Test Suite (`tests/`)**: Unit tests for golden integer arithmetic (`test_golden.py`), dual-HDL + testbench + registry structural parity (`test_rtl_parity.py`), and benchmark schema/leaderboard validation (`test_benchmark_schema.py`).
- **Documentation & Governance**: Added `docs/BENCHMARK_SPEC.md`, `docs/ARCHITECTURE.md`, `docs/KERNELS.md`, `board/README.md`, `SECURITY.md`, `CODE_OF_CONDUCT.md`, GitHub issue/PR templates, and upgraded CI workflows.

### Changed
- Untracked 380 auto-generated files in `vectors/` from git (now deterministically generated via `python -m benchmarks vectors` and CI).
- Synchronized all documentation metrics (`README.md`, `ROADMAP.md`, `models/mlperf_tiny/RESULTS.md`, `CONTRIBUTING.md`, `CITATION.cff`).

### Fixed
- Replaced unsafe `eval()` shape-product computation in `board/make_board.py` with `math.prod()` and added Windows-safe fallback for `mem` directory linking.
- Added `lut.mem` generic mapping in `scripts/synth_check.sh`.
- Removed unused dead code and no-op commands from `scripts/mlperf_latency.sh`, `scripts/mlperf_summary.sh`, `compiler/tfbc/__main__.py`, `compiler/tfbc/hdlgen.py`, and stale docstring reference in `scripts/tflite_ref.py`.

## [0.1.0] - 2026-12-07

### Added
- Initial release: dual-HDL kernel library (VHDL-2008 & Verilog-2005), NumPy integer golden models cross-checked against CMSIS-NN C, `tfbc` multi-frontend model compiler with `--linebuf` row buffering, MLPerf Tiny v1.3 VHDL simulation verification, and Terasic DE0-Nano UART hardware harness.
