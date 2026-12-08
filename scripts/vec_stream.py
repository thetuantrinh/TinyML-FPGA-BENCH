"""Vector generators for compiler-support streaming kernels: tfb_lut, tfb_fork, tfb_join."""
import numpy as np
from vec_cmsis import gen


@gen("lut")
def gen_lut(rng, Test):
    # Case 0: exhaustive int8 sweep (-128..127) with a nonlinear saturating map (e.g. tanh-like)
    x_all = np.arange(-128, 128, dtype=np.int64)
    lut0 = np.clip(np.round(127.0 * np.tanh(x_all / 32.0)), -128, 127).astype(np.int64)
    t0 = Test("lut_0")
    t0.mem("lut.mem", lut0, 8)
    xs0 = np.concatenate([x_all, rng.integers(-128, 128, 128)])
    t0.inp = [[int(v)] for v in xs0]
    t0.exp = [[int(lut0[int(v) + 128])] for v in xs0]
    t0.write()

    # Case 1: random bijection / arbitrary table (e.g. quantized GELU/Swish/requant)
    lut1 = rng.integers(-128, 128, 256)
    t1 = Test("lut_1")
    t1.mem("lut.mem", lut1, 8)
    xs1 = rng.integers(-128, 128, 300)
    t1.inp = [[int(v)] for v in xs1]
    t1.exp = [[int(lut1[int(v) + 128])] for v in xs1]
    t1.write()


@gen("fork")
def gen_fork(rng, Test):
    # Case 0: 8-bit stream (standard activation stream)
    t0 = Test("fork_0", WIDTH=8)
    xs0 = np.concatenate([np.array([-128, -1, 0, 1, 127], dtype=np.int64), rng.integers(-128, 128, 123)])
    t0.inp = [[int(v)] for v in xs0]
    t0.exp = [[int(v), int(v)] for v in xs0]
    t0.write()

    # Case 1: 16-bit stream (wide lane / joined stream)
    t1 = Test("fork_1", WIDTH=16)
    xs1 = np.concatenate([np.array([-32768, -1, 0, 1, 32767], dtype=np.int64), rng.integers(-32768, 32768, 95)])
    t1.inp = [[int(v)] for v in xs1]
    t1.exp = [[int(v), int(v)] for v in xs1]
    t1.write()


@gen("join")
def gen_join(rng, Test):
    # Mode 0 (zip): NA == NB, emits NA beats of (a[i], b[i])
    for k, (na, nb, frames) in enumerate([(8, 8, 4), (1, 1, 8), (37, 37, 3)]):
        t = Test(f"join_{k}", NA=na, NB=nb, MODE=0)
        for _ in range(frames):
            a = rng.integers(-128, 128, na)
            b = rng.integers(-128, 128, nb)
            t.inp += [[int(v)] for v in a] + [[int(v)] for v in b]
            t.exp += [[int(av), int(bv)] for av, bv in zip(a, b)]
        t.write()

    # Mode 1 (cat): asymmetric lengths, emits NA + NB beats of A then B
    for offset, (na, nb, frames) in enumerate([(5, 9, 4), (12, 1, 5), (1, 7, 4)]):
        t = Test(f"join_{3 + offset}", NA=na, NB=nb, MODE=1)
        for _ in range(frames):
            a = rng.integers(-128, 128, na)
            b = rng.integers(-128, 128, nb)
            t.inp += [[int(v)] for v in a] + [[int(v)] for v in b]
            t.exp += [[int(v)] for v in a] + [[int(v)] for v in b]
        t.write()
