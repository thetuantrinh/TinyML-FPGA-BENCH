# Contributing to TinyML-FPGA-BENCH

Contributions are welcome across three areas: **RTL kernels**, **FPGA platform/toolchain ports**, and **benchmark result submissions**. Every contribution must preserve bit-exact verification and reproducibility.

## 1. Adding or Modifying a Kernel

Every kernel is specified by its integer golden model; both VHDL and Verilog implementations must match it bit for bit.

1. **Golden model** in `golden/tfb/` (NumPy integer arithmetic only, explicit width assertions). Kernels mirroring CMSIS-NN operators must also pass `scripts/xcheck_cmsis.py` against the compiled pure-C CMSIS-NN library.
2. **Vector generator** in `scripts/gen_vectors.py` or `scripts/vec_*.py` covering random inputs and edge/saturation corner cases (do not commit generated files in `vectors/`).
3. **Dual-HDL RTL**: `rtl/vhdl/tfb_<kernel>.vhd` (VHDL-2008) and `rtl/verilog/tfb_<kernel>.v` (Verilog-2005) with identical ports, generics/parameters, synchronous active-high `rst`, `valid/ready` handshakes, vendor-neutral inferred RAM/ROM, and `*_INIT` generics for VHDL ROMs.
4. **Testbenches**: `tb/vhdl/tb_<kernel>.vhd` and `tb/verilog/tb_<kernel>.v` (generated via `scripts/make_tbs.py` for standard streaming kernels, or custom with independent stalls).
5. **Registry & Docs**: Register the kernel in `benchmarks/registry.json` and document it in `docs/KERNELS.md` (and `LAYERS.md` if applicable).
6. **Pre-PR Verification**:

```bash
python -m benchmarks vectors
python -m benchmarks sim --filter <kernel> --stall 1
python -m benchmarks sim --filter <kernel> --stall 0
python -m benchmarks synth <kernel>
python -m unittest discover -s tests -v
```

## 2. Submitting Benchmark Results

Follow the formal rules in [docs/BENCHMARK_SPEC.md](docs/BENCHMARK_SPEC.md):

1. Place your submission JSON in `results/submissions/<release-or-org>/<submission_id>.json`.
2. Report results **only** for checks actually executed (simulator/toolchain version, exact board/device, timing corner, and power measurement method).
3. Validate and regenerate the leaderboard:

```bash
python -m benchmarks validate
python -m benchmarks leaderboard
python -m unittest discover -s tests -v
```

## 3. Code Style & Licensing

- Python code follows `pyproject.toml` (`ruff` with 120-char line length, Python ≥ 3.10).
- All contributions are accepted under the [Apache License 2.0](LICENSE) and governed by our [Code of Conduct](CODE_OF_CONDUCT.md).
