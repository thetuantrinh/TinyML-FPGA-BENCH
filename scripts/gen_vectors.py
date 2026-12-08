#!/usr/bin/env python3
"""Generate test vectors for every kernel from the golden models.

vectors/<test>/params.txt   NAME=value lines (passed as generics/parameters to the testbench)
vectors/<test>/in.txt       one input beat per line (decimal integers, space separated)
vectors/<test>/expected.txt one output beat per line
vectors/<test>/*.mem        ROM contents, one hex word per line (two's complement), for $readmemh and VHDL textio

Usage: python scripts/gen_vectors.py [--seed 1]
"""
import argparse
import os
import shutil
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "golden"))
import tfb  # noqa: E402
sys.path.insert(0, HERE)
import glob  # noqa: E402
import importlib  # noqa: E402
import vec_cmsis  # noqa: E402
for _f in sorted(glob.glob(os.path.join(HERE, "vec_*.py"))):    # every vec_*.py registers generators in vec_cmsis.GEN
    importlib.import_module(os.path.basename(_f)[:-3])

VEC = os.path.join(ROOT, "vectors")


def hexw(v, bits):
    return format(int(v) & ((1 << bits) - 1), f"0{(bits + 3) // 4}x")


class Test:
    def __init__(self, name, **params):
        self.dir = os.path.join(VEC, name)
        shutil.rmtree(self.dir, ignore_errors=True)
        os.makedirs(self.dir)
        self.params = params
        self.inp, self.exp = [], []

    def mem(self, fname, values, bits):
        with open(os.path.join(self.dir, fname), "w") as f:
            f.writelines(hexw(v, bits) + "\n" for v in values)

    def write(self):
        with open(os.path.join(self.dir, "params.txt"), "w") as f:
            f.writelines(f"{k}={v}\n" for k, v in self.params.items())
        for fn, rows in (("in.txt", self.inp), ("expected.txt", self.exp)):
            with open(os.path.join(self.dir, fn), "w") as f:
                f.writelines(" ".join(str(int(v)) for v in r) + "\n" for r in rows)
        print(f"{os.path.basename(self.dir):24s} {len(self.inp):6d} in  {len(self.exp):6d} out  {self.params}")


def gen_requant(rng):
    cases = [dict(M=21845, S=20, ZP=0, LO=-128, HI=127), dict(M=-12000, S=17, ZP=-5, LO=-128, HI=127),
             dict(M=32767, S=31, ZP=3, LO=3, HI=127), dict(M=1, S=0, ZP=0, LO=-128, HI=127)]
    for k, p in enumerate(cases):
        t = Test(f"requant_{k}", **p)
        acc = np.r_[rng.integers(-(1 << 31), 1 << 31, 500), rng.integers(-5000, 5000, 500),
                    [-(1 << 31), (1 << 31) - 1, 0, -1, 1]]
        y = tfb.requant(acc, p["M"], p["S"], p["ZP"], p["LO"], p["HI"])
        t.inp = [[a] for a in acc]
        t.exp = [[v] for v in y]
        t.write()


def gen_dense(rng):
    for k, (nin, nout, frames, relu) in enumerate([(16, 8, 20, False), (64, 10, 10, True), (3, 1, 30, False)]):
        W = rng.integers(-128, 128, (nout, nin))
        b = rng.integers(-20000, 20000, nout)
        if k == 2:                                           # extremes: saturating accumulators
            W[:] = -128
        M, S, ZP = 18000, 22 if nin > 8 else 14, 0
        t = Test(f"dense_{k}", N_IN=nin, N_OUT=nout, M=M, S=S, ZP=ZP, LO=0 if relu else -128, HI=127)
        t.mem("weights.mem", W.ravel(), 8)
        t.mem("bias.mem", b, 32)
        for _ in range(frames):
            x = rng.integers(-128, 128, nin)
            if k == 2:
                x[:] = -128
            y, _ = tfb.dense(x, W, b, M, S, ZP, 0 if relu else -128, 127)
            t.inp += [[v] for v in x]
            t.exp += [[v] for v in y]
        t.write()


def gen_delta(rng):
    for k, (nc, w, th, frames) in enumerate([(3, 64, 8, 6), (6, 32, 4, 4), (1, 16, 1, 3)]):
        t = Test(f"delta_encoder_{k}", NC=nc, W=w, TH=th)
        for f in range(frames):
            if f == 0:
                x = np.full((w, nc), 17)                     # constant frame: no spikes
            elif f == 1:
                x = np.tile(np.where(np.arange(w) % 2 == 0, 127, -127)[:, None], (1, nc))   # full-scale alternation
            else:
                x = np.clip(np.cumsum(rng.integers(-12, 13, (w, nc)), 0), -127, 127)
            s = tfb.delta_encoder(x, th)
            t.inp += [list(r) for r in x]
            t.exp += [list(r) for r in s]
        t.write()


def gen_lif(rng):
    for k, (h, w, kk, th, frames) in enumerate([(8, 64, 3, 20, 5), (32, 32, 2, 7, 3)]):
        t = Test(f"lif_layer_{k}", H=h, W=w, K=kk, TH=th, I_BITS=10, V_BITS=16)
        for f in range(frames):
            I = rng.integers(-60, 61, (w, h)) if f else np.full((w, h), 511)   # frame 0: max current
            if f == 0:
                I[w // 2:] = -512
            S, _ = tfb.lif_layer(I, kk, th, 16)
            t.inp += [list(r) for r in I]
            t.exp += [list(r) for r in S]
        t.write()


def gen_ncm(rng):
    C, D = 4, 16
    t = Test("ncm_0", C=C, D=D, K=3, F=4, P_BITS=16, D_BITS=24)
    m = tfb.EmaPrototypeClassifier(C, D, 3, 4, 16, 24)
    centers = rng.integers(-80, 81, (C, D))
    t.inp.append([0, 0] + list(rng.integers(-128, 128, D)))      # infer before any learning
    t.exp.append(list(m.infer(t.inp[-1][2:])))
    for step in range(300):
        c = int(rng.integers(0, C - 1))                           # class C-1 is never learned
        x = np.clip(centers[c] + rng.integers(-30, 31, D), -128, 127)
        learn = step < 120 or rng.random() < 0.2
        t.inp.append([int(learn), c] + list(x))
        t.exp.append(list(m.learn(x, c) if learn else m.infer(x)))
    t.write()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("only", nargs="*", help="kernel names to generate (default: all)")
    a = ap.parse_args()
    os.makedirs(VEC, exist_ok=True)
    base = {"requant": gen_requant, "dense": gen_dense, "delta_encoder": gen_delta, "lif_layer": gen_lif,
            "ncm": gen_ncm}
    for name, g in list(base.items()) + list(vec_cmsis.GEN.items()):
        if a.only and name not in a.only:
            continue
        rng = np.random.default_rng([a.seed, sum(map(ord, name))])     # per-kernel stream: order independent
        if name in base:
            g(rng)
        else:
            g(rng, Test)


if __name__ == "__main__":
    main()
