"""tfbc: compile a trained model to a TinyML-FPGA-BENCH VHDL / Verilog design.

    python -m tfbc MODEL --out DIR [--name NAME] [--calib calib.npy] [--input-shape 1,3,32,32]
                   [--model-class file.py:Class] [--input-range -1,1] [--tests 4] [--hdl both|vhdl|verilog]

MODEL: .tflite (int8) | .keras | .h5 | SavedModel dir | .onnx | .pt | .pth
Output in DIR:
    model_int8.tflite    the int8 model that was compiled (TFLite int8 semantics define every integer)
    rtl/tfb_<name>.vhd, rtl/tfb_<name>.v   top level (instantiates the library kernels of rtl/vhdl, rtl/verilog)
    mem/*.mem            weights, biases, requantisation constants, lookup tables
    tb/                  file-driven testbenches (VHDL + Verilog); vectors/ in.txt, expected.txt
    run_sim.sh           GHDL (and Icarus, if installed) simulation; compares with the TFLite reference
    report.md            op -> kernel mapping, parameters and memory
Run it with a Python that has TensorFlow (see compiler/requirements.txt): python -m tfbc ...
"""
import argparse
import os
import shutil
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "scripts"))

from . import check as C  # noqa: E402
from .frontends import FrontendError, load_model  # noqa: E402
from .hdlgen import Netlist  # noqa: E402
from .lower import Lowerer, LoweringError  # noqa: E402
from .reader import Graph  # noqa: E402

LIB_FILES = {"fork", "join"}


def compile_model(model, out, name="net", calib=None, input_shape=None, model_class=None, input_range=(-1, 1),
                  tests=4, hdl="both", seed=0, log=print, linebuf=False):
    os.makedirs(out, exist_ok=True)
    buf, fe = load_model(model, calib=calib, input_shape=input_shape, model_class=model_class,
                         input_range=input_range)
    open(os.path.join(out, "model_int8.tflite"), "wb").write(buf)
    g = Graph(buf)
    log(f"[tfbc] frontend {fe}: {len(g.ops)} ops\n{g.summary()}")
    if len(g.inputs) != 1 or len(g.outputs) != 1:
        raise LoweringError("only single-input single-output models are supported yet")
    low = Lowerer(g, lut_eval=C.lut_evaluator(g), linebuf=linebuf)
    nodes = low.run()
    in_t, out_t = low.src(g.inputs[0]), low.src(g.outputs[0])
    log(f"[tfbc] lowered to {len(nodes)} kernels: " + ", ".join(n.kernel for n in nodes))

    # bit-exact check of the lowered graph against the TFLite reference interpreter, tensor by tensor
    rng = np.random.default_rng(seed)
    shp = g.tensors[g.inputs[0]].shape
    xs = [rng.integers(-128, 128, shp) for _ in range(tests)]
    if calib is not None and fe == "keras":
        t = g.tensors[g.inputs[0]]
        q = np.clip(np.round(np.asarray(calib[:tests], np.float64) / float(t.s)) + t.z, -128, 127)
        xs = [qi.reshape(shp) for qi in q] + xs[len(q):]
    bad = C.check(g, nodes, low.src, xs)
    if bad:
        raise LoweringError("golden execution differs from the TFLite Micro reference at: " + str(bad[:5]))
    log(f"[tfbc] golden kernels == TFLite Micro reference on {len(xs)} inputs, every intermediate tensor")
    refs, _ = C.run_reference(buf, xs)

    sizes = {t.idx: int(np.prod(t.shape)) for t in g.tensors}
    net = Netlist(nodes, in_t, out_t, sizes, name)
    net.write_mems(out)
    os.makedirs(os.path.join(out, "rtl"), exist_ok=True)
    os.makedirs(os.path.join(out, "tb"), exist_ok=True)
    if hdl in ("both", "vhdl"):
        open(os.path.join(out, "rtl", f"tfb_{name}_rom.vhd"), "w").write(net.vhdl_rom_pkg())
        open(os.path.join(out, "rtl", f"tfb_{name}.vhd"), "w").write(net.vhdl())
    if hdl in ("both", "verilog"):
        open(os.path.join(out, "rtl", f"tfb_{name}.v"), "w").write(net.verilog())
    import make_tbs
    open(os.path.join(out, "tb", f"tb_{name}.vhd"), "w").write(make_tbs.vhdl_tb(name, [], [], 1, 1, timeout_ms=100000))
    open(os.path.join(out, "tb", f"tb_{name}.v"), "w").write(make_tbs.verilog_tb(name, [], [], 1, 1, timeout_ms=100000))
    vec = os.path.join(out, "vectors")
    os.makedirs(vec, exist_ok=True)
    with open(os.path.join(vec, "in.txt"), "w") as f:
        f.writelines(f"{int(v)}\n" for x in xs for v in np.ravel(x))
    with open(os.path.join(vec, "expected.txt"), "w") as f:
        f.writelines(f"{int(v)}\n" for y in refs for v in np.ravel(y))

    kernels = net.kernels_used()
    vhdl_lib = " ".join(f"$LIB/rtl/vhdl/tfb_{k}.vhd" for k in kernels if k != "pkg")
    v_lib = " ".join(f"$LIB/rtl/verilog/tfb_{k}.v" for k in kernels)
    nexp = sum(int(np.prod(y.shape)) for y in refs)
    script = f"""#!/usr/bin/env bash
# Simulate the generated design and compare with the TFLite reference.
set -u
cd "$(dirname "$0")"
LIB={ROOT}
GHDL=${{GHDL:-$(command -v ghdl || echo ghdl)}}
IVERILOG=${{IVERILOG:-$(command -v iverilog || true)}}
STALL=${{STALL:-1}}
rc=0
mkdir -p build && rm -f build/work-obj08.cf
if "$GHDL" -a --std=08 --workdir=build $LIB/rtl/vhdl/tfb_pkg.vhd {vhdl_lib} rtl/tfb_{name}_rom.vhd rtl/tfb_{name}.vhd tb/tb_{name}.vhd \
     > build/sim_vhdl.log 2>&1 &&
   "$GHDL" -r --std=08 --workdir=build tb_{name} -gVEC=$PWD/vectors -gNEXP={nexp} -gSTALL=$STALL >> build/sim_vhdl.log 2>&1 &&
   cmp -s vectors/out_vhdl.txt vectors/expected.txt; then echo "PASS vhdl    {name} ({nexp} outputs)"
else echo "FAIL vhdl    {name} (see build/sim_vhdl.log)"; rc=1; fi
if [ -n "$IVERILOG" ]; then
  if "$IVERILOG" -g2005 -I $LIB/rtl/verilog -o build/sim.vvp -s tb_{name} -Ptb_{name}.VEC=\\"$PWD/vectors\\" \\
       -Ptb_{name}.NEXP={nexp} -Ptb_{name}.STALL=$STALL {v_lib} rtl/tfb_{name}.v tb/tb_{name}.v > build/sim_v.log 2>&1 &&
     $(dirname "$IVERILOG")/vvp -n build/sim.vvp >> build/sim_v.log 2>&1 && cmp -s vectors/out_verilog.txt vectors/expected.txt
  then echo "PASS verilog {name}"; else echo "FAIL verilog {name} (see build/sim_v.log)"; rc=1; fi
else echo "SKIP verilog (no simulator)"; fi
exit $rc
"""
    sp = os.path.join(out, "run_sim.sh")
    open(sp, "w").write(script)
    os.chmod(sp, 0o755)

    # report
    rep = [f"# tfbc report: {name}", "", f"Source: `{model}` (frontend {fe}); int8 model: `model_int8.tflite`.", "",
           f"Input: {g.tensors[g.inputs[0]].shape} int8, scale {float(g.tensors[g.inputs[0]].s):.6g}, "
           f"zero point {g.tensors[g.inputs[0]].z}. Output: {g.tensors[g.outputs[0]].shape} int8, "
           f"scale {float(g.tensors[g.outputs[0]].s):.6g}, zero point {g.tensors[g.outputs[0]].z}.", "",
           "| Instance | TFLite op | Kernel | Generics | ROM bits |", "|---|---|---|---|---|"]
    for n in nodes:
        gs = ", ".join(f"{k}={v}" for k, v in n.generics.items())
        rom = sum(len(v) * b for v, b in n.mems.values())
        rep.append(f"| {n.name} | {n.op.name} | tfb_{n.kernel} | {gs} | {rom} |")
    total = sum(len(v) * b for n in nodes for v, b in n.mems.values())
    rep += ["", f"Total ROM: {total} bits ({total / 8192:.1f} KiB). Kernels used: {', '.join(kernels)}.",
            f"Check: golden kernels bit-exact with the TFLite Micro reference on {len(xs)} inputs (all tensors)."]
    open(os.path.join(out, "report.md"), "w").write("\n".join(rep) + "\n")
    log(f"[tfbc] wrote {out}: rtl/, mem/, tb/, vectors/, run_sim.sh, report.md (ROM {total} bits)")
    return net


def main():
    ap = argparse.ArgumentParser(prog="tfbc", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model")
    ap.add_argument("--out", required=True)
    ap.add_argument("--name", default="net")
    ap.add_argument("--calib", help=".npy calibration inputs (N, ...)")
    ap.add_argument("--input-shape", help="e.g. 1,3,32,32 (PyTorch)")
    ap.add_argument("--model-class", help="file.py:ClassName for a PyTorch state_dict")
    ap.add_argument("--input-range", default="-1,1")
    ap.add_argument("--tests", type=int, default=4)
    ap.add_argument("--hdl", default="both", choices=["both", "vhdl", "verilog"])
    ap.add_argument("--linebuf", action="store_true",
                    help="convolutions buffer only (KH-1)*DY+1 input rows instead of the whole frame (less memory)")
    a = ap.parse_args()
    calib = np.load(a.calib) if a.calib else None
    shape = tuple(int(v) for v in a.input_shape.split(",")) if a.input_shape else None
    rng_ = tuple(float(v) for v in a.input_range.split(","))
    try:
        compile_model(a.model, a.out, a.name, calib, shape, a.model_class, rng_, a.tests, a.hdl, linebuf=a.linebuf)
    except (FrontendError, LoweringError) as e:
        print(f"[tfbc] error: {e}", file=sys.stderr)
        sys.exit(2)


if __name__ == "__main__":
    main()
