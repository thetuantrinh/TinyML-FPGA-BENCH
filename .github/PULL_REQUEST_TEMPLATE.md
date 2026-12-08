## Summary

<!-- Briefly describe the change (new kernel, compiler improvement, platform port, or benchmark submission). -->

## Type of Change

- [ ] RTL kernel addition / fix (VHDL-2008 + Verilog-2005)
- [ ] Model compiler (`tfbc`) or board harness (`board/`)
- [ ] Benchmark result submission (`results/submissions/`)
- [ ] Documentation / tooling / CI

## Verification Checklist

- [ ] `python -m unittest discover -s tests -v` passes
- [ ] `python -m benchmarks vectors` regenerates cleanly (no `vectors/` committed)
- [ ] `python -m benchmarks sim --stall 1` and `--stall 0` pass for affected kernels
- [ ] `python -m benchmarks synth` passes for affected VHDL kernels
- [ ] If submitting benchmark results: `python -m benchmarks validate` and `python -m benchmarks leaderboard --check` pass

## Verified Environment

<!-- Report only checks that were actually run (simulator/toolchain version, FPGA device, number of vector sets). -->
- Simulator / Toolchain:
- Verified Scope:
