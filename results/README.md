# Benchmark Results Registry

This directory stores validated, reproducible benchmark submissions and the auto-generated leaderboard for **TinyML-FPGA-BENCH**.

## Layout

| Path | Description |
|---|---|
| `submissions/<release>/<name>.json` | Validated JSON benchmark submission records conforming to [submission.schema.json](../benchmarks/schema/submission.schema.json) |
| [`LEADERBOARD.md`](LEADERBOARD.md) | Auto-generated Markdown leaderboard tables grouped by division |
| [`leaderboard.csv`](leaderboard.csv) | Machine-readable flat CSV export for analysis and paper plots |

## Submitting Results

1. Read the division rules and measurement protocol in [docs/BENCHMARK_SPEC.md](../docs/BENCHMARK_SPEC.md).
2. Add your JSON file under `results/submissions/<version-or-org>/`.
3. Validate and rebuild the leaderboard:

```bash
python -m benchmarks validate
python -m benchmarks leaderboard
```

4. Open a pull request using the **Benchmark Submission** checklist. CI automatically validates every submission against the schema and suite registry.
