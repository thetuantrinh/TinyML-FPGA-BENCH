"""Unified cross-platform CLI for TinyML-FPGA-BENCH.

Usage:
    python -m benchmarks info
    python -m benchmarks vectors [--seed 1] [kernel ...]
    python -m benchmarks sim [--filter NAME] [--stall 1] [--hdl both|vhdl|verilog]
    python -m benchmarks synth [kernel ...]
    python -m benchmarks validate [--dir results/submissions]
    python -m benchmarks leaderboard [--check]
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

from . import __version__
from .leaderboard import LEADERBOARD_CSV, LEADERBOARD_MD, build_leaderboard_markdown, write_leaderboard
from .validate import ROOT, SUBMISSIONS_DIR, load_registry, validate_directory

MEM_GENERICS = {
    "weights.mem": "W_FILE",
    "bias.mem": "B_FILE",
    "mult.mem": "M_FILE",
    "shift.mem": "S_FILE",
    "lut.mem": "LUT_FILE",
}


def _find_tool(explicit: str | None, env_var: str, default_name: str) -> str | None:
    if explicit:
        return explicit
    env_val = os.environ.get(env_var)
    if env_val:
        return env_val
    return shutil.which(default_name)


def _read_lines_norm(path: Path) -> list[str]:
    return [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _parse_params(vec_dir: Path) -> list[tuple[str, str]]:
    params: list[tuple[str, str]] = []
    pfile = vec_dir / "params.txt"
    if pfile.exists():
        for raw in pfile.read_text(encoding="utf-8").splitlines():
            line = raw.strip()
            if line and "=" in line:
                k, v = line.split("=", 1)
                params.append((k.strip(), v.strip()))
    return params


def _tool_version(binary: str | None, flag: str = "--version") -> str:
    if not binary:
        return "not found"
    try:
        r = subprocess.run([binary, flag], capture_output=True, text=True, timeout=5)
        first = (r.stdout or r.stderr).strip().splitlines()
        return first[0] if first else binary
    except Exception:
        return "not available"


def cmd_info(_args: argparse.Namespace) -> int:
    reg = load_registry()
    ghdl = _find_tool(None, "GHDL", "ghdl")
    iverilog = _find_tool(None, "IVERILOG", "iverilog")
    print(f"TinyML-FPGA-BENCH v{__version__} (schema v{reg['schema_version']})")
    print(f"  Repository root : {ROOT}")
    print(f"  RTL kernels     : {len(reg['kernels'])} (VHDL-2008 + Verilog-2005)")
    active_tasks = [t for t in reg["tasks"] if t["status"] == "active"]
    planned_tasks = [t for t in reg["tasks"] if t["status"] != "active"]
    print(f"  Benchmark tasks : {len(active_tasks)} active, {len(planned_tasks)} planned")
    print(f"  Target platforms: {len(reg['platforms'])}")
    print(f"  GHDL            : {_tool_version(ghdl, '--version')}")
    print(f"  Icarus Verilog  : {_tool_version(iverilog, '-V')}")
    return 0


def cmd_vectors(args: argparse.Namespace) -> int:
    gen_script = ROOT / "scripts" / "gen_vectors.py"
    cmd = [sys.executable, str(gen_script), "--seed", str(args.seed), *args.kernels]
    return subprocess.run(cmd, cwd=str(ROOT)).returncode


def cmd_sim(args: argparse.Namespace) -> int:
    vec_root = ROOT / "vectors"
    if not vec_root.is_dir() or not any(vec_root.iterdir()):
        print("No vectors found in vectors/. Run `python -m benchmarks vectors` first.", file=sys.stderr)
        return 2

    ghdl = _find_tool(args.ghdl, "GHDL", "ghdl") if args.hdl in ("both", "vhdl") else None
    iverilog = _find_tool(args.iverilog, "IVERILOG", "iverilog") if args.hdl in ("both", "verilog") else None
    vvp = None
    if iverilog:
        cand = Path(iverilog).parent / ("vvp.exe" if os.name == "nt" else "vvp")
        vvp = str(cand) if cand.exists() else shutil.which("vvp")

    if args.hdl in ("both", "vhdl") and not ghdl:
        print("GHDL not found (set --ghdl or GHDL env var).", file=sys.stderr)
        return 2
    if args.hdl == "verilog" and not iverilog:
        print("Icarus Verilog not found (set --iverilog or IVERILOG env var).", file=sys.stderr)
        return 2

    if ghdl:
        print(f"VHDL simulator   : {ghdl}")
    if iverilog:
        print(f"Verilog simulator: {iverilog}")
    elif args.hdl == "both":
        print("Verilog simulator: none (Verilog runs skipped)")

    work_root = ROOT / "build" / "sim"
    work_root.mkdir(parents=True, exist_ok=True)
    compiled_vhdl: dict[str, bool] = {}

    passed = 0
    failed = 0
    skipped = 0

    for vec_dir in sorted(p for p in vec_root.iterdir() if p.is_dir()):
        test_name = vec_dir.name
        if args.filter and args.filter not in test_name:
            continue
        kernel = test_name.rsplit("_", 1)[0]
        exp_path = vec_dir / "expected.txt"
        exp_lines = _read_lines_norm(exp_path)
        nexp = len(exp_lines)
        params = _parse_params(vec_dir)
        vec_posix = vec_dir.as_posix()

        # ---- VHDL
        if ghdl:
            kd = work_root / "vhdl" / kernel
            kd.mkdir(parents=True, exist_ok=True)
            if kernel not in compiled_vhdl:
                for cf in kd.glob("*.cf"):
                    cf.unlink()
                c_res = subprocess.run(
                    [
                        ghdl,
                        "-a",
                        "--std=08",
                        str(ROOT / "rtl" / "vhdl" / "tfb_pkg.vhd"),
                        str(ROOT / "rtl" / "vhdl" / f"tfb_{kernel}.vhd"),
                        str(ROOT / "tb" / "vhdl" / f"tb_{kernel}.vhd"),
                    ],
                    cwd=str(kd),
                    capture_output=True,
                    text=True,
                )
                (kd / "compile.log").write_text(c_res.stdout + c_res.stderr, encoding="utf-8")
                compiled_vhdl[kernel] = c_res.returncode == 0

            out_v = vec_dir / "out_vhdl.txt"
            if out_v.exists():
                out_v.unlink()
            if not compiled_vhdl[kernel]:
                print(f"FAIL vhdl    {test_name} (compile error, see {kd / 'compile.log'})")
                failed += 1
            else:
                gens = [f"-g{k}={v}" for k, v in params]
                r_res = subprocess.run(
                    [
                        ghdl,
                        "-r",
                        "--std=08",
                        f"tb_{kernel}",
                        f"-gVEC={vec_posix}",
                        f"-gNEXP={nexp}",
                        f"-gSTALL={args.stall}",
                        *gens,
                    ],
                    cwd=str(kd),
                    capture_output=True,
                    text=True,
                )
                (work_root / f"{test_name}.vhdl.log").write_text(r_res.stdout + r_res.stderr, encoding="utf-8")
                if r_res.returncode == 0 and out_v.exists() and _read_lines_norm(out_v) == exp_lines:
                    print(f"PASS vhdl    {test_name:24s} ({nexp} beats)")
                    passed += 1
                else:
                    print(f"FAIL vhdl    {test_name:24s} (see {work_root / f'{test_name}.vhdl.log'})")
                    failed += 1

        # ---- Verilog
        if iverilog and vvp:
            out_ver = vec_dir / "out_verilog.txt"
            if out_ver.exists():
                out_ver.unlink()
            vvp_out = work_root / f"{test_name}.vvp"
            vparams = [f"-Ptb_{kernel}.{k}={v}" for k, v in params]
            c_res = subprocess.run(
                [
                    iverilog,
                    "-g2005",
                    "-I",
                    str(ROOT / "rtl" / "verilog"),
                    "-o",
                    str(vvp_out),
                    "-s",
                    f"tb_{kernel}",
                    f'-Ptb_{kernel}.VEC="{vec_posix}"',
                    f"-Ptb_{kernel}.NEXP={nexp}",
                    f"-Ptb_{kernel}.STALL={args.stall}",
                    *vparams,
                    str(ROOT / "rtl" / "verilog" / f"tfb_{kernel}.v"),
                    str(ROOT / "tb" / "verilog" / f"tb_{kernel}.v"),
                ],
                capture_output=True,
                text=True,
            )
            log_text = c_res.stdout + c_res.stderr
            ok = False
            if c_res.returncode == 0:
                r_res = subprocess.run([vvp, "-n", str(vvp_out)], capture_output=True, text=True)
                log_text += r_res.stdout + r_res.stderr
                ok = r_res.returncode == 0 and out_ver.exists() and _read_lines_norm(out_ver) == exp_lines
            (work_root / f"{test_name}.verilog.log").write_text(log_text, encoding="utf-8")
            if ok:
                print(f"PASS verilog {test_name:24s} ({nexp} beats)")
                passed += 1
            else:
                print(f"FAIL verilog {test_name:24s} (see {work_root / f'{test_name}.verilog.log'})")
                failed += 1
        elif args.hdl == "both":
            skipped += 1

    print(f"summary: {passed} passed, {failed} failed, {skipped} Verilog runs skipped")
    return 0 if failed == 0 else 1


def cmd_synth(args: argparse.Namespace) -> int:
    ghdl = _find_tool(args.ghdl, "GHDL", "ghdl")
    if not ghdl:
        print("GHDL not found (set --ghdl or GHDL env var).", file=sys.stderr)
        return 2

    vec_root = ROOT / "vectors"
    if args.kernels:
        kernels = list(args.kernels)
    else:
        kernels = sorted(p.name[:-2] for p in vec_root.glob("*_0") if p.is_dir())
    if not kernels:
        print("No <kernel>_0 vector sets found in vectors/. Run `python -m benchmarks vectors` first.", file=sys.stderr)
        return 2

    failed = 0
    for k in kernels:
        vdir = vec_root / f"{k}_0"
        if not vdir.is_dir():
            print(f"SYNTH FAIL tfb_{k}: missing vector directory {vdir}")
            failed += 1
            continue
        wdir = ROOT / "build" / "synth" / k
        wdir.mkdir(parents=True, exist_ok=True)
        for cf in wdir.glob("*.cf"):
            cf.unlink()

        gens = [f"-g{key}={val}" for key, val in _parse_params(vdir)]
        for mem_name, generic_name in MEM_GENERICS.items():
            mp = vdir / mem_name
            if mp.exists():
                gens.append(f"-g{generic_name}={mp.as_posix()}")

        res = subprocess.run(
            [
                ghdl,
                "--synth",
                "--std=08",
                *gens,
                str(ROOT / "rtl" / "vhdl" / "tfb_pkg.vhd"),
                str(ROOT / "rtl" / "vhdl" / f"tfb_{k}.vhd"),
                "-e",
                f"tfb_{k}",
            ],
            cwd=str(wdir),
            capture_output=True,
            text=True,
        )
        (wdir / f"tfb_{k}.vhd").write_text(res.stdout, encoding="utf-8")
        (wdir / f"tfb_{k}.log").write_text(res.stderr, encoding="utf-8")
        if res.returncode == 0:
            nlines = len(res.stdout.splitlines())
            print(f"SYNTH OK   tfb_{k:16s} ({nlines:5d} lines netlist)")
        else:
            first_err = next((l for l in res.stderr.splitlines() if l.strip()), "unknown error")
            print(f"SYNTH FAIL tfb_{k:16s}: {first_err}")
            failed += 1

    print(f"synth summary: {len(kernels) - failed}/{len(kernels)} kernels synthesizable")
    return 0 if failed == 0 else 1


def cmd_validate(args: argparse.Namespace) -> int:
    sdir = Path(args.dir)
    valid, errors = validate_directory(sdir)
    for path, errs in errors.items():
        print(f"INVALID {path}:")
        for err in errs:
            print(f"  - {err}")
    print(f"validation summary: {len(valid)} valid, {len(errors)} invalid")
    return 0 if not errors else 1


def cmd_leaderboard(args: argparse.Namespace) -> int:
    sdir = Path(args.dir)
    if args.check:
        reg = load_registry()
        valid, errors = validate_directory(sdir)
        if errors:
            for path, errs in errors.items():
                print(f"INVALID {path}: {'; '.join(errs)}", file=sys.stderr)
            return 1
        expected_md = build_leaderboard_markdown(valid, reg)
        if not LEADERBOARD_MD.exists() or LEADERBOARD_MD.read_text(encoding="utf-8") != expected_md:
            print("results/LEADERBOARD.md is out of date. Run `python -m benchmarks leaderboard`.", file=sys.stderr)
            return 1
        if not LEADERBOARD_CSV.exists():
            print("results/leaderboard.csv is missing. Run `python -m benchmarks leaderboard`.", file=sys.stderr)
            return 1
        print(f"leaderboard up to date ({len(valid)} submissions)")
        return 0

    count, errors = write_leaderboard(sdir)
    if errors:
        for path, errs in errors.items():
            print(f"INVALID {path}: {'; '.join(errs)}", file=sys.stderr)
        return 1
    print(f"wrote {LEADERBOARD_MD.relative_to(ROOT)} and {LEADERBOARD_CSV.relative_to(ROOT)} ({count} submissions)")
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="tfb-bench",
        description="TinyML-FPGA-BENCH verification, synthesis, and benchmark registry CLI.",
    )
    sub = ap.add_subparsers(dest="command", required=True)

    p_info = sub.add_parser("info", help="Display suite metadata and detected simulator toolchains")
    p_info.set_defaults(func=cmd_info)

    p_vec = sub.add_parser("vectors", help="Generate deterministic golden test vectors for kernels")
    p_vec.add_argument("--seed", type=int, default=1)
    p_vec.add_argument("kernels", nargs="*", help="Optional subset of kernel names")
    p_vec.set_defaults(func=cmd_vectors)

    p_sim = sub.add_parser("sim", help="Run bit-exact RTL simulations (VHDL via GHDL, Verilog via Icarus)")
    p_sim.add_argument("--filter", default="", help="Substring filter on vector test names (e.g. conv2d)")
    p_sim.add_argument("--stall", type=int, choices=[0, 1], default=1, help="Enable pseudo-random handshake stalls")
    p_sim.add_argument("--hdl", choices=["both", "vhdl", "verilog"], default="both")
    p_sim.add_argument("--ghdl", default=None, help="Explicit path to ghdl binary")
    p_sim.add_argument("--iverilog", default=None, help="Explicit path to iverilog binary")
    p_sim.set_defaults(func=cmd_sim)

    p_syn = sub.add_parser("synth", help="Run VHDL synthesizability check (ghdl --synth) on kernels")
    p_syn.add_argument("--ghdl", default=None, help="Explicit path to ghdl binary")
    p_syn.add_argument("kernels", nargs="*", help="Optional subset of kernel names (default: all)")
    p_syn.set_defaults(func=cmd_synth)

    p_val = sub.add_parser("validate", help="Validate JSON benchmark submissions against schema and rules")
    p_val.add_argument("--dir", default=str(SUBMISSIONS_DIR))
    p_val.set_defaults(func=cmd_validate)

    p_lb = sub.add_parser("leaderboard", help="Generate results/LEADERBOARD.md and results/leaderboard.csv")
    p_lb.add_argument("--dir", default=str(SUBMISSIONS_DIR))
    p_lb.add_argument("--check", action="store_true", help="Exit non-zero if leaderboard files are stale")
    p_lb.set_defaults(func=cmd_leaderboard)

    return ap


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
