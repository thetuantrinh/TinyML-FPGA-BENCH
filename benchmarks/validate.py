"""Validate TinyML-FPGA-BENCH benchmark submissions against the JSON schema and suite rules.

Works with Python stdlib only; if `jsonschema` is installed, performs full Draft 2020-12 schema checking
in addition to semantic benchmark rules (task/platform registry membership, timing consistency, and
division-specific metric requirements).
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
REGISTRY_PATH = ROOT / "benchmarks" / "registry.json"
SCHEMA_PATH = ROOT / "benchmarks" / "schema" / "submission.schema.json"
SUBMISSIONS_DIR = ROOT / "results" / "submissions"

ID_RE = re.compile(r"^[a-z0-9][a-z0-9._-]{2,80}$")
DATE_RE = re.compile(r"^[0-9]{4}-[0-9]{2}-[0-9]{2}$")
SHA256_RE = re.compile(r"^[a-f0-9]{64}$")

REQUIRED_TOP_LEVEL = {
    "schema_version",
    "submission_id",
    "submitted_at",
    "submitter",
    "division",
    "track",
    "task_id",
    "model",
    "platform",
    "verification",
    "metrics",
    "reproducibility",
}
VALID_DIVISIONS = {"closed", "open", "simulation-reference"}
VALID_TRACKS = {"inference", "spiking", "learning"}
VALID_HDLS = {"VHDL-2008", "Verilog-2005", "SystemVerilog", "HLS", "Other"}
VALID_POWER_METHODS = {"measured_shunt", "measured_board", "vendor_estimate", "none"}


def load_registry(path: Path = REGISTRY_PATH) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _is_int(v: Any) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def _is_num(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def validate_submission_data(data: dict[str, Any], registry: dict[str, Any] | None = None) -> list[str]:
    """Validate a single submission dict. Returns a list of human-readable error strings (empty = valid)."""
    errors: list[str] = []
    if not isinstance(data, dict):
        return ["submission root must be a JSON object"]

    reg = registry if registry is not None else load_registry()
    tasks_by_id = {t["id"]: t for t in reg["tasks"]}
    platforms_by_id = {p["id"]: p for p in reg["platforms"]}

    # Optional jsonschema check if package is available
    try:
        import jsonschema  # type: ignore

        with SCHEMA_PATH.open("r", encoding="utf-8") as f:
            schema = json.load(f)
        validator = jsonschema.Draft202012Validator(schema)
        for err in sorted(validator.iter_errors(data), key=lambda e: list(e.path)):
            loc = ".".join(str(p) for p in err.path) or "<root>"
            errors.append(f"schema({loc}): {err.message}")
    except ImportError:
        pass

    # Stdlib structural validation (always runs so validation works with zero extra deps)
    missing = sorted(REQUIRED_TOP_LEVEL - set(data.keys()))
    if missing:
        errors.append(f"missing required top-level fields: {', '.join(missing)}")
        return errors

    extra = sorted(set(data.keys()) - REQUIRED_TOP_LEVEL)
    if extra:
        errors.append(f"unexpected top-level fields: {', '.join(extra)}")

    if data["schema_version"] != "1.0.0":
        errors.append(f"unsupported schema_version: {data['schema_version']!r} (expected '1.0.0')")
    if not isinstance(data["submission_id"], str) or not ID_RE.match(data["submission_id"]):
        errors.append(f"invalid submission_id: {data['submission_id']!r}")
    if not isinstance(data["submitted_at"], str) or not DATE_RE.match(data["submitted_at"]):
        errors.append(f"invalid submitted_at date: {data['submitted_at']!r} (expected YYYY-MM-DD)")

    division = data["division"]
    if division not in VALID_DIVISIONS:
        errors.append(f"invalid division: {division!r}")
    track = data["track"]
    if track not in VALID_TRACKS:
        errors.append(f"invalid track: {track!r}")

    task_id = data["task_id"]
    if task_id not in tasks_by_id:
        errors.append(f"unknown task_id {task_id!r} (not in benchmarks/registry.json)")
    elif tasks_by_id[task_id]["track"] != track:
        errors.append(
            f"task_id {task_id!r} belongs to track {tasks_by_id[task_id]['track']!r}, not {track!r}"
        )

    # Submitter
    sub = data["submitter"]
    if not isinstance(sub, dict) or not sub.get("name") or not sub.get("organization"):
        errors.append("submitter must include non-empty 'name' and 'organization'")

    # Model
    model = data["model"]
    if not isinstance(model, dict):
        errors.append("model must be an object")
    else:
        if not isinstance(model.get("name"), str) or not model["name"]:
            errors.append("model.name must be a non-empty string")
        if not _is_int(model.get("rom_bytes")) or model["rom_bytes"] < 0:
            errors.append("model.rom_bytes must be a non-negative integer")
        sha = model.get("sha256")
        if sha is not None and (not isinstance(sha, str) or not SHA256_RE.match(sha)):
            errors.append("model.sha256 must be a 64-char lowercase hex digest or null")
        if division == "closed" and task_id in tasks_by_id:
            ref_sha = tasks_by_id[task_id].get("model_sha256")
            if ref_sha and sha != ref_sha:
                errors.append(f"closed division requires reference model_sha256 {ref_sha}")

    # Platform
    plat = data["platform"]
    if not isinstance(plat, dict):
        errors.append("platform must be an object")
    else:
        pid = plat.get("id")
        if pid not in platforms_by_id:
            errors.append(f"unknown platform.id {pid!r} (not in benchmarks/registry.json)")
        if plat.get("hdl") not in VALID_HDLS:
            errors.append(f"invalid platform.hdl: {plat.get('hdl')!r}")
        if not _is_num(plat.get("clock_mhz")) or plat["clock_mhz"] <= 0:
            errors.append("platform.clock_mhz must be a positive number")

    # Verification
    ver = data["verification"]
    if not isinstance(ver, dict):
        errors.append("verification must be an object")
    else:
        if not isinstance(ver.get("bit_exact"), bool):
            errors.append("verification.bit_exact must be a boolean")
        if not _is_int(ver.get("tested_inputs")) or ver["tested_inputs"] < 1:
            errors.append("verification.tested_inputs must be >= 1")
        if not isinstance(ver.get("tested_with_stalls"), bool):
            errors.append("verification.tested_with_stalls must be a boolean")
        if division == "closed" and ver.get("bit_exact") is not True:
            errors.append("closed division submissions must be bit_exact=true against the reference runtime")

    # Metrics
    met = data["metrics"]
    if not isinstance(met, dict):
        errors.append("metrics must be an object")
    else:
        lat_c = met.get("latency_cycles")
        thr_c = met.get("throughput_cycles")
        lat_ms = met.get("latency_ms")
        clk = plat.get("clock_mhz") if isinstance(plat, dict) else None
        if not _is_int(lat_c) or lat_c < 1:
            errors.append("metrics.latency_cycles must be a positive integer")
        if thr_c is not None and (not _is_int(thr_c) or thr_c < 1):
            errors.append("metrics.throughput_cycles must be a positive integer or null")
        if lat_ms is not None:
            if not _is_num(lat_ms) or lat_ms <= 0:
                errors.append("metrics.latency_ms must be a positive number or null")
            elif _is_int(lat_c) and _is_num(clk) and clk > 0:
                expected_ms = lat_c / (clk * 1000.0)
                if abs(lat_ms - expected_ms) / expected_ms > 0.02:
                    errors.append(
                        f"metrics.latency_ms ({lat_ms}) inconsistent with latency_cycles/clock_mhz ({expected_ms:.4f})"
                    )

        res = met.get("resources")
        if division in ("closed", "open") and res is None:
            errors.append(f"{division!r} division submissions require metrics.resources (LUT/LE, FF, BRAM, DSP, Fmax)")
        if res is not None:
            if not isinstance(res, dict):
                errors.append("metrics.resources must be an object or null")
            else:
                for k in ("luts_or_les", "registers", "bram_bits", "dsp_blocks"):
                    if not _is_int(res.get(k)) or res[k] < 0:
                        errors.append(f"metrics.resources.{k} must be a non-negative integer")
                if not _is_num(res.get("fmax_mhz")) or res["fmax_mhz"] <= 0:
                    errors.append("metrics.resources.fmax_mhz must be a positive number")

        pe = met.get("power_energy")
        if pe is not None:
            if not isinstance(pe, dict) or pe.get("measurement_method") not in VALID_POWER_METHODS:
                errors.append("metrics.power_energy.measurement_method is invalid")

    # Reproducibility
    rep = data["reproducibility"]
    if not isinstance(rep, dict) or not rep.get("command") or not rep.get("repo_commit"):
        errors.append("reproducibility must include non-empty 'command' and 'repo_commit'")

    # Deduplicate errors while preserving order
    return list(dict.fromkeys(errors))


def validate_file(path: Path, registry: dict[str, Any] | None = None) -> tuple[dict[str, Any] | None, list[str]]:
    try:
        with path.open("r", encoding="utf-8") as f:
            data = json.load(f)
    except json.JSONDecodeError as exc:
        return None, [f"invalid JSON: {exc}"]
    return data, validate_submission_data(data, registry=registry)


def validate_directory(submissions_dir: Path = SUBMISSIONS_DIR) -> tuple[list[dict[str, Any]], dict[Path, list[str]]]:
    """Validate every *.json submission under submissions_dir. Returns (valid_records, errors_by_file)."""
    reg = load_registry()
    valid: list[dict[str, Any]] = []
    errors_by_file: dict[Path, list[str]] = {}
    seen_ids: dict[str, Path] = {}

    for path in sorted(submissions_dir.rglob("*.json")):
        data, errs = validate_file(path, registry=reg)
        if data is not None and isinstance(data.get("submission_id"), str):
            sid = data["submission_id"]
            if sid in seen_ids:
                errs.append(f"duplicate submission_id {sid!r} (also in {seen_ids[sid].name})")
            else:
                seen_ids[sid] = path
        if errs:
            errors_by_file[path] = errs
        elif data is not None:
            valid.append(data)

    return valid, errors_by_file
