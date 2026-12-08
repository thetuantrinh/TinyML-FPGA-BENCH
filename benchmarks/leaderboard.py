"""Generate results/LEADERBOARD.md and results/leaderboard.csv from validated JSON submissions."""
from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

from .validate import ROOT, SUBMISSIONS_DIR, load_registry, validate_directory

LEADERBOARD_MD = ROOT / "results" / "LEADERBOARD.md"
LEADERBOARD_CSV = ROOT / "results" / "leaderboard.csv"


def _fmt_int(v: int | None) -> str:
    return f"{v:,}" if v is not None else "—"


def _fmt_float(v: float | None, digits: int = 2) -> str:
    return f"{v:.{digits}f}" if v is not None else "—"


def _division_label(div: str) -> str:
    return {
        "closed": "Closed Division (Hardware Verified)",
        "open": "Open Division (Hardware Verified)",
        "simulation-reference": "Simulation Reference Baselines (Cycle-Accurate RTL)",
    }.get(div, div)


def build_leaderboard_markdown(submissions: list[dict[str, Any]], registry: dict[str, Any]) -> str:
    tasks = {t["id"]: t for t in registry["tasks"]}
    task_order = {t["id"]: i for i, t in enumerate(registry["tasks"])}

    lines = [
        "# TinyML-FPGA-BENCH Leaderboard",
        "",
        "> **Auto-generated** from validated JSON records in `results/submissions/` via `python -m benchmarks leaderboard`.",
        "> Do not edit manually; submit a JSON record following [docs/BENCHMARK_SPEC.md](../docs/BENCHMARK_SPEC.md).",
        "",
        f"- **Suite version**: `{registry['version']}`",
        f"- **Validated submissions**: `{len(submissions)}`",
        "",
    ]

    for div in ("closed", "open", "simulation-reference"):
        div_subs = [s for s in submissions if s["division"] == div]
        lines.append(f"## {_division_label(div)}")
        lines.append("")
        if not div_subs:
            lines.append("_No submissions yet. See [docs/BENCHMARK_SPEC.md](../docs/BENCHMARK_SPEC.md) to submit the first hardware result._")
            lines.append("")
            continue

        div_subs.sort(key=lambda s: (task_order.get(s["task_id"], 999), s["metrics"]["latency_cycles"]))

        if div == "simulation-reference":
            lines.extend([
                "| Task | Model | Platform / HDL | Bit-Exact | MACs | ROM (KiB) | Latency (cycles) | Throughput (cyc/inf) | Latency @ Clk (ms) |",
                "|---|---|---|---|---:|---:|---:|---:|---:|",
            ])
            for s in div_subs:
                tname = tasks.get(s["task_id"], {}).get("name", s["task_id"])
                m = s["model"]
                p = s["platform"]
                v = s["verification"]
                met = s["metrics"]
                rom_kib = m["rom_bytes"] / 1024.0
                lat_ms = met.get("latency_ms")
                if lat_ms is None:
                    lat_ms = met["latency_cycles"] / (p["clock_mhz"] * 1000.0)
                bx = f"Yes ({v['tested_inputs']} inputs)" if v["bit_exact"] else "No"
                lines.append(
                    f"| {tname} | `{m['name']}` | {p['device']} ({p['hdl']}) | {bx} | "
                    f"{_fmt_int(m.get('macs'))} | {rom_kib:.1f} | {_fmt_int(met['latency_cycles'])} | "
                    f"{_fmt_int(met.get('throughput_cycles'))} | {lat_ms:.2f} @ {p['clock_mhz']:.0f} MHz |"
                )
        else:
            lines.extend([
                "| Task | Model | Board / Device | Bit-Exact | LEs / LUTs | BRAM (bits) | DSPs | Fmax (MHz) | Latency (ms) | Energy (µJ/inf) | Method |",
                "|---|---|---|---|---:|---:|---:|---:|---:|---:|---|",
            ])
            for s in div_subs:
                tname = tasks.get(s["task_id"], {}).get("name", s["task_id"])
                m = s["model"]
                p = s["platform"]
                v = s["verification"]
                met = s["metrics"]
                res = met.get("resources") or {}
                pe = met.get("power_energy") or {}
                lat_ms = met.get("latency_ms")
                if lat_ms is None:
                    lat_ms = met["latency_cycles"] / (p["clock_mhz"] * 1000.0)
                bx = "Yes" if v["bit_exact"] else "No"
                lines.append(
                    f"| {tname} | `{m['name']}` | {p['board']} (`{p['device']}`) | {bx} | "
                    f"{_fmt_int(res.get('luts_or_les'))} | {_fmt_int(res.get('bram_bits'))} | "
                    f"{_fmt_int(res.get('dsp_blocks'))} | {_fmt_float(res.get('fmax_mhz'), 1)} | "
                    f"{lat_ms:.2f} | {_fmt_float(pe.get('energy_per_inference_uj'), 1)} | "
                    f"{pe.get('measurement_method', 'none')} |"
                )
        lines.append("")

    lines.extend([
        "---",
        "",
        "### Notes",
        "- **Bit-exact** means 100% integer output identity against TensorFlow Lite Micro (`tflite-micro`) on every tested input, with and without pseudo-random `valid/ready` handshake stalls.",
        "- **Simulation Reference** latencies reflect 1 MAC/cycle per convolution engine at the nominal clock (`50 MHz` for DE0-Nano reference). Hardware Fmax, LUT/BRAM utilization, and shunt-measured board energy belong exclusively in the Closed and Open hardware divisions.",
        "",
    ])
    return "\n".join(lines)


CSV_COLUMNS = [
    "submission_id",
    "submitted_at",
    "division",
    "track",
    "task_id",
    "model_name",
    "precision",
    "macs",
    "rom_bytes",
    "platform_id",
    "device",
    "hdl",
    "clock_mhz",
    "bit_exact",
    "tested_inputs",
    "latency_cycles",
    "throughput_cycles",
    "latency_ms",
    "luts_or_les",
    "registers",
    "bram_bits",
    "dsp_blocks",
    "fmax_mhz",
    "energy_per_inference_uj",
    "power_method",
]


def write_leaderboard(
    submissions_dir: Path = SUBMISSIONS_DIR,
    md_path: Path = LEADERBOARD_MD,
    csv_path: Path = LEADERBOARD_CSV,
) -> tuple[int, dict[Path, list[str]]]:
    registry = load_registry()
    valid, errors = validate_directory(submissions_dir)
    if errors:
        return 0, errors

    md_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.write_text(build_leaderboard_markdown(valid, registry), encoding="utf-8")

    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        for s in sorted(valid, key=lambda r: (r["division"], r["task_id"], r["submission_id"])):
            met = s["metrics"]
            res = met.get("resources") or {}
            pe = met.get("power_energy") or {}
            p = s["platform"]
            lat_ms = met.get("latency_ms")
            if lat_ms is None:
                lat_ms = round(met["latency_cycles"] / (p["clock_mhz"] * 1000.0), 4)
            writer.writerow({
                "submission_id": s["submission_id"],
                "submitted_at": s["submitted_at"],
                "division": s["division"],
                "track": s["track"],
                "task_id": s["task_id"],
                "model_name": s["model"]["name"],
                "precision": s["model"]["precision"],
                "macs": s["model"].get("macs", ""),
                "rom_bytes": s["model"]["rom_bytes"],
                "platform_id": p["id"],
                "device": p["device"],
                "hdl": p["hdl"],
                "clock_mhz": p["clock_mhz"],
                "bit_exact": s["verification"]["bit_exact"],
                "tested_inputs": s["verification"]["tested_inputs"],
                "latency_cycles": met["latency_cycles"],
                "throughput_cycles": met.get("throughput_cycles", ""),
                "latency_ms": lat_ms,
                "luts_or_les": res.get("luts_or_les", ""),
                "registers": res.get("registers", ""),
                "bram_bits": res.get("bram_bits", ""),
                "dsp_blocks": res.get("dsp_blocks", ""),
                "fmax_mhz": res.get("fmax_mhz", ""),
                "energy_per_inference_uj": pe.get("energy_per_inference_uj", ""),
                "power_method": pe.get("measurement_method", "none"),
            })

    return len(valid), {}
