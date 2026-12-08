#!/usr/bin/env python3
"""Cross-check the golden models in golden/tfb/cmsis.py against the compiled CMSIS-NN C library (pure-C build).

Build the library once (scripts/build_cmsisnn_ref.sh does this):
  gcc -O1 -fPIC -shared -std=c11 -I<cmsis-nn>/Include <cmsis-nn>/Source/*/*.c (int8/int16 files) -o libcmsisnn.so
Usage: python scripts/xcheck_cmsis.py [--lib path] [--trials 40] [--seed 0]
"""
import argparse
import ctypes as C
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "golden"))
from tfb import cmsis as G  # noqa: E402

i32, P = C.c_int32, C.POINTER


class Ctx(C.Structure):
    _fields_ = [("buf", C.c_void_p), ("size", i32)]


class Dims(C.Structure):
    _fields_ = [("n", i32), ("h", i32), ("w", i32), ("c", i32)]


class Tile(C.Structure):
    _fields_ = [("w", i32), ("h", i32)]


class Act(C.Structure):
    _fields_ = [("min", i32), ("max", i32)]


class ConvP(C.Structure):
    _fields_ = [("in_off", i32), ("out_off", i32), ("stride", Tile), ("pad", Tile), ("dil", Tile), ("act", Act)]


class DwP(C.Structure):
    _fields_ = [("in_off", i32), ("out_off", i32), ("ch_mult", i32), ("stride", Tile), ("pad", Tile),
                ("dil", Tile), ("act", Act)]


class TrP(C.Structure):
    _fields_ = [("in_off", i32), ("out_off", i32), ("stride", Tile), ("pad", Tile), ("pad_off", Tile),
                ("dil", Tile), ("act", Act)]


class PoolP(C.Structure):
    _fields_ = [("stride", Tile), ("pad", Tile), ("act", Act)]


class FcP(C.Structure):
    _fields_ = [("in_off", i32), ("filt_off", i32), ("out_off", i32), ("act", Act)]


class BmmP(C.Structure):
    _fields_ = [("adj_x", C.c_bool), ("adj_y", C.c_bool), ("fc", FcP)]


class PCQ(C.Structure):
    _fields_ = [("mult", P(i32)), ("shift", P(i32))]


class PTQ(C.Structure):
    _fields_ = [("mult", i32), ("shift", i32)]


class TranspP(C.Structure):
    _fields_ = [("num_dims", i32), ("perm", P(C.c_uint32))]


def arr(a, t=C.c_int8):
    a = np.ascontiguousarray(a, dtype={C.c_int8: np.int8, i32: np.int32, C.c_uint32: np.uint32}[t])
    return a, a.ctypes.data_as(P(t))


def dims(*s):
    s = (list(s) + [1, 1, 1, 1])[:4]
    return Dims(*s)


class Lib:
    def __init__(self, path):
        self.L = C.CDLL(path)
        self.buf = (C.c_int8 * (1 << 22))()
        self.ctx = Ctx(C.cast(self.buf, C.c_void_p), 1 << 22)


def rand_q(rng, n):
    """Random realistic (multiplier, shift) pairs from real scales in [1e-4, 0.9]."""
    ms = [G.quantize_multiplier(float(r)) for r in np.exp(rng.uniform(np.log(1e-4), np.log(0.9), n))]
    return np.array([m for m, _ in ms]), np.array([s for _, s in ms])


def rand_act(rng):
    lo = int(rng.choice([-128, -128, int(rng.integers(-128, 0))]))
    return lo, int(rng.choice([127, 127, int(rng.integers(lo + 1, 128))]))


def check(name, got, exp, info):
    got, exp = np.asarray(got).ravel().astype(np.int64), np.asarray(exp).ravel().astype(np.int64)
    if got.shape != exp.shape or not np.array_equal(got, exp):
        bad = np.flatnonzero(got != exp)[:5] if got.shape == exp.shape else "shape"
        print(f"MISMATCH {name} {info} first bad idx {bad}")
        return False
    return True


# ------------------------------------------------------------------ per-operator tests
def t_conv(lib, rng):
    N, H, W = int(rng.integers(1, 3)), int(rng.integers(1, 9)), int(rng.integers(1, 9))
    groups = int(rng.choice([1, 1, 2]))
    Cg, cpg = int(rng.integers(1, 6)), int(rng.integers(1, 5))
    Ci, Co = Cg * groups, cpg * groups
    KH, KW = int(rng.integers(1, min(H, 3) + 1)), int(rng.integers(1, min(W, 4) + 1))
    sy, sx = int(rng.integers(1, 3)), int(rng.integers(1, 3))
    dy, dx = (1, 1) if rng.random() < .6 else (int(rng.integers(1, 3)), int(rng.integers(1, 3)))
    py, px = int(rng.integers(0, KH)), int(rng.integers(0, KW))
    OH = (H + 2 * py - dy * (KH - 1) - 1) // sy + 1
    OW = (W + 2 * px - dx * (KW - 1) - 1) // sx + 1
    if OH < 1 or OW < 1:
        return None
    x = rng.integers(-128, 128, (N, H, W, Ci)); w = rng.integers(-127, 128, (Co, KH, KW, Cg))
    b = rng.integers(-5000, 5000, Co); m, s = rand_q(rng, Co)
    io, oo = int(rng.integers(-127, 129)), int(rng.integers(-128, 128)); act = rand_act(rng)
    exp = G.conv_s8(x, w, b, io, oo, m, s, (sy, sx), (py, px), (dy, dx), act)
    xa, xp = arr(x); wa, wp = arr(w); ba, bp = arr(b, i32); ma, mp = arr(m, i32); sa, sp = arr(s, i32)
    out = np.zeros(exp.size, np.int8)
    p = ConvP(io, oo, Tile(sx, sy), Tile(px, py), Tile(dx, dy), Act(*act))
    st = lib.L.arm_convolve_wrapper_s8(C.byref(lib.ctx), C.byref(p), C.byref(PCQ(mp, sp)), C.byref(dims(N, H, W, Ci)),
                                        xp, C.byref(dims(Co, KH, KW, Cg)), wp, C.byref(dims(1, 1, 1, Co)), bp,
                                        C.byref(dims(N, OH, OW, Co)), out.ctypes.data_as(P(C.c_int8)))
    return check("conv", out, exp, (st, x.shape, w.shape, (sy, sx), (py, px), (dy, dx)))


def t_dw(lib, rng):
    N, H, W = int(rng.integers(1, 3)), int(rng.integers(1, 9)), int(rng.integers(1, 9))
    Ci, cm = int(rng.integers(1, 7)), int(rng.choice([1, 1, 2, 3]))
    Co = Ci * cm
    KH, KW = int(rng.integers(1, min(H, 3) + 1)), int(rng.integers(1, min(W, 3) + 1))
    sy, sx = int(rng.integers(1, 3)), int(rng.integers(1, 3))
    dy, dx = (1, 1) if rng.random() < .6 else (int(rng.integers(1, 3)), int(rng.integers(1, 3)))
    py, px = int(rng.integers(0, KH)), int(rng.integers(0, KW))
    OH = (H + 2 * py - dy * (KH - 1) - 1) // sy + 1
    OW = (W + 2 * px - dx * (KW - 1) - 1) // sx + 1
    if OH < 1 or OW < 1:
        return None
    x = rng.integers(-128, 128, (N, H, W, Ci)); w = rng.integers(-127, 128, (1, KH, KW, Co))
    b = rng.integers(-5000, 5000, Co); m, s = rand_q(rng, Co)
    io, oo = int(rng.integers(-127, 129)), int(rng.integers(-128, 128)); act = rand_act(rng)
    exp = G.depthwise_conv_s8(x, w, b, io, oo, m, s, cm, (sy, sx), (py, px), (dy, dx), act)
    xa, xp = arr(x); wa, wp = arr(w); ba, bp = arr(b, i32); ma, mp = arr(m, i32); sa, sp = arr(s, i32)
    out = np.zeros(exp.size, np.int8)
    p = DwP(io, oo, cm, Tile(sx, sy), Tile(px, py), Tile(dx, dy), Act(*act))
    st = lib.L.arm_depthwise_conv_wrapper_s8(C.byref(lib.ctx), C.byref(p), C.byref(PCQ(mp, sp)),
                                              C.byref(dims(N, H, W, Ci)), xp, C.byref(dims(1, KH, KW, Co)), wp,
                                              C.byref(dims(1, 1, 1, Co)), bp, C.byref(dims(N, OH, OW, Co)),
                                              out.ctypes.data_as(P(C.c_int8)))
    return check("dwconv", out, exp, (st, x.shape, w.shape, cm, (sy, sx), (py, px), (dy, dx)))


def t_tconv(lib, rng):
    N, H, W = 1, int(rng.integers(1, 6)), int(rng.integers(1, 6))
    Ci, Co = int(rng.integers(1, 5)), int(rng.integers(1, 5))
    KH, KW = int(rng.integers(1, 4)), int(rng.integers(1, 4))
    sy, sx = int(rng.integers(1, 3)), int(rng.integers(1, 3))
    py, px = int(rng.integers(0, KH)), int(rng.integers(0, KW))
    OH, OW = (H - 1) * sy + KH - 2 * py, (W - 1) * sx + KW - 2 * px
    if OH < 1 or OW < 1:
        return None
    x = rng.integers(-128, 128, (N, H, W, Ci)); w = rng.integers(-127, 128, (Co, KH, KW, Ci))
    b = rng.integers(-5000, 5000, Co); m, s = rand_q(rng, Co)
    io, oo = int(rng.integers(-127, 129)), int(rng.integers(-128, 128)); act = rand_act(rng)
    exp = G.transpose_conv_s8(x, w, b, io, oo, m, s, (OH, OW), (sy, sx), (py, px), act)
    xa, xp = arr(x); wa, wp = arr(w); ba, bp = arr(b, i32); ma, mp = arr(m, i32); sa, sp = arr(s, i32)
    out = np.zeros(exp.size, np.int8)
    p = TrP(io, oo, Tile(sx, sy), Tile(px, py), Tile(0, 0), Tile(1, 1), Act(*act))
    octx = Ctx(None, 0)
    st = lib.L.arm_transpose_conv_s8(C.byref(lib.ctx), C.byref(octx), C.byref(p), C.byref(PCQ(mp, sp)),
                                      C.byref(dims(N, H, W, Ci)), xp, C.byref(dims(Co, KH, KW, Ci)), wp,
                                      C.byref(dims(1, 1, 1, Co)), bp, C.byref(dims(N, OH, OW, Co)),
                                      out.ctypes.data_as(P(C.c_int8)))
    return check("tconv", out, exp, (st, x.shape, w.shape, (sy, sx), (py, px)))


def t_fc(lib, rng, per_channel=False):
    N, K, Co = int(rng.integers(1, 4)), int(rng.integers(1, 70)), int(rng.integers(1, 12))
    x = rng.integers(-128, 128, (N, K)); w = rng.integers(-127, 128, (Co, K)); b = rng.integers(-9000, 9000, Co)
    io, oo = int(rng.integers(-127, 129)), int(rng.integers(-128, 128)); act = rand_act(rng)
    m, s = rand_q(rng, Co if per_channel else 1)
    exp = G.fully_connected_s8(x, w, b, io, 0, oo, m if per_channel else m[0], s if per_channel else s[0], act)
    xa, xp = arr(x); wa, wp = arr(w); ba, bp = arr(b, i32); ma, mp = arr(m, i32); sa, sp = arr(s, i32)
    out = np.zeros(exp.size, np.int8)
    p = FcP(io, 0, oo, Act(*act))
    args = (C.byref(dims(N, 1, 1, K)), xp, C.byref(dims(K, 1, 1, Co)), wp, C.byref(dims(1, 1, 1, Co)), bp,
            C.byref(dims(N, 1, 1, Co)), out.ctypes.data_as(P(C.c_int8)))
    ksum = np.zeros(Co, np.int32)
    lib.L.arm_vector_sum_s8(ksum.ctypes.data_as(P(i32)), K, Co, wp, io, 0, bp)
    ctx = Ctx(ksum.ctypes.data_as(C.c_void_p), Co * 4)
    if per_channel:
        st = lib.L.arm_fully_connected_per_channel_s8(C.byref(ctx), C.byref(p), C.byref(PCQ(mp, sp)), *args)
    else:
        st = lib.L.arm_fully_connected_s8(C.byref(ctx), C.byref(p), C.byref(PTQ(int(m[0]), int(s[0]))), *args)
    return check("fc_pc" if per_channel else "fc", out, exp, (st, x.shape, w.shape))


def t_bmm(lib, rng):
    R, K, Cc = int(rng.integers(1, 6)), int(rng.integers(1, 20)), int(rng.integers(1, 6))
    nl, nr = (int(rng.integers(1, 3)),) * 2
    hl, hr = int(rng.integers(1, 3)), int(rng.integers(1, 3))
    if rng.random() < .5:
        hl = 1 if rng.random() < .5 else hl
    if hl != hr and min(hl, hr) != 1:
        hr = 1
    lhs = rng.integers(-128, 128, (nl, hl, R, K)); rhs = rng.integers(-128, 128, (nr, hr, Cc, K))
    io, fo, oo = int(rng.integers(-127, 129)), int(rng.integers(-127, 129)), int(rng.integers(-128, 128))
    act = rand_act(rng); m, s = rand_q(rng, 1)
    exp = G.batch_matmul_s8(lhs, rhs, io, fo, oo, int(m[0]), int(s[0]), act)
    la, lp = arr(lhs); ra, rp = arr(rhs)
    out = np.zeros(exp.size, np.int8)
    p = BmmP(False, False, FcP(io, fo, oo, Act(*act)))
    st = lib.L.arm_batch_matmul_s8(C.byref(lib.ctx), C.byref(p), C.byref(PTQ(int(m[0]), int(s[0]))),
                                    C.byref(dims(nl, hl, R, K)), lp, C.byref(dims(nr, hr, Cc, K)), rp,
                                    C.byref(dims(*exp.shape)), out.ctypes.data_as(P(C.c_int8)))
    return check("bmm", out, exp, (st, lhs.shape, rhs.shape))


def t_pool(lib, rng, kind):
    N, H, W, Cc = 1, int(rng.integers(1, 10)), int(rng.integers(1, 10)), int(rng.integers(1, 20))
    KH, KW = int(rng.integers(1, H + 1)), int(rng.integers(1, W + 1))
    sy, sx = int(rng.integers(1, 3)), int(rng.integers(1, 3))
    py, px = int(rng.integers(0, KH)), int(rng.integers(0, KW))
    OH, OW = (H + 2 * py - KH) // sy + 1, (W + 2 * px - KW) // sx + 1
    x = rng.integers(-128, 128, (N, H, W, Cc)); act = rand_act(rng)
    exp = (G.avgpool_s8 if kind == "avg" else G.max_pool_s8)(x, (KH, KW), (sy, sx), (py, px), (OH, OW), act)
    xa, xp = arr(x)
    out = np.zeros(exp.size, np.int8)
    p = PoolP(Tile(sx, sy), Tile(px, py), Act(*act))
    f = lib.L.arm_avgpool_s8 if kind == "avg" else lib.L.arm_max_pool_s8
    st = f(C.byref(lib.ctx), C.byref(p), C.byref(dims(N, H, W, Cc)), xp, C.byref(dims(1, KH, KW, 1)),
           C.byref(dims(N, OH, OW, Cc)), out.ctypes.data_as(P(C.c_int8)))
    return check(kind + "pool", out, exp, (st, x.shape, (KH, KW), (sy, sx), (py, px)))


def t_add(lib, rng):
    n = int(rng.integers(1, 200)); a = rng.integers(-128, 128, n); b = rng.integers(-128, 128, n)
    ls = 20
    sa, sb = float(rng.uniform(.01, .1)), float(rng.uniform(.01, .1)); so = float(rng.uniform(.02, .2))
    twice = 2 * max(sa, sb)
    am, ash = G.quantize_multiplier(sa / twice); bm, bsh = G.quantize_multiplier(sb / twice)
    om, osh = G.quantize_multiplier(twice / ((1 << ls) * so))
    ao, bo, oo = int(rng.integers(-127, 129)), int(rng.integers(-127, 129)), int(rng.integers(-128, 128))
    act = rand_act(rng)
    exp = G.elementwise_add_s8(a, b, ao, am, ash, bo, bm, bsh, ls, oo, om, osh, act)
    aa, ap = arr(a); ba, bp = arr(b); out = np.zeros(n, np.int8)
    st = lib.L.arm_elementwise_add_s8(ap, bp, ao, am, ash, bo, bm, bsh, ls, out.ctypes.data_as(P(C.c_int8)),
                                       oo, om, osh, act[0], act[1], n)
    return check("add", out, exp, (st, n))


def t_mul(lib, rng):
    n = int(rng.integers(1, 200)); a = rng.integers(-128, 128, n); b = rng.integers(-128, 128, n)
    om, osh = G.quantize_multiplier(float(rng.uniform(1e-4, 1e-2)))
    ao, bo, oo = int(rng.integers(-127, 129)), int(rng.integers(-127, 129)), int(rng.integers(-128, 128))
    act = rand_act(rng)
    exp = G.elementwise_mul_s8(a, b, ao, bo, oo, om, osh, act)
    aa, ap = arr(a); ba, bp = arr(b); out = np.zeros(n, np.int8)
    st = lib.L.arm_elementwise_mul_s8(ap, bp, ao, bo, out.ctypes.data_as(P(C.c_int8)), oo, om, osh,
                                       act[0], act[1], n)
    return check("mul", out, exp, (st, n))


def t_minmax(lib, rng, kind):
    shp = [int(rng.integers(1, 4)) for _ in range(4)]
    s1 = [d if rng.random() < .7 else 1 for d in shp]; s2 = [d if rng.random() < .7 else 1 for d in shp]
    a = rng.integers(-128, 128, s1); b = rng.integers(-128, 128, s2)
    exp = (G.maximum_s8 if kind == "max" else G.minimum_s8)(a, b)
    aa, ap = arr(a); ba, bp = arr(b); out = np.zeros(exp.size, np.int8)
    f = lib.L.arm_maximum_s8 if kind == "max" else lib.L.arm_minimum_s8
    st = f(C.byref(lib.ctx), ap, C.byref(dims(*s1)), bp, C.byref(dims(*s2)), out.ctypes.data_as(P(C.c_int8)),
           C.byref(dims(*exp.shape)))
    return check(kind, out, exp, (st, s1, s2))


def t_relu(lib, rng):
    n = int(rng.integers(1, 300)); x = rng.integers(-128, 128, n)
    ok = True
    for f, g in ((lib.L.arm_relu_q7, G.relu_q7), (lib.L.arm_relu6_s8, G.relu6_s8)):
        xa, xp = arr(x); f(xp, C.c_uint16(n)); ok &= check(f.__name__, xa, g(x), n)
    return ok


def t_softmax(lib, rng):
    rows, cols = int(rng.integers(1, 5)), int(rng.integers(1, 40))
    x = rng.integers(-128, 128, (rows, cols))
    beta_scale = float(np.exp(rng.uniform(np.log(1e-3), np.log(2.0))))
    m, sh = G.quantize_multiplier(min(beta_scale * (1 << (31 - 5)), (1 << 31) - 1))
    sh = max(sh, 0)
    radius = int(((1 << 5) - 1) * (1 << (31 - 5)) / (1 << sh)) if sh < 31 else 0
    diff_min = -radius
    exp = G.softmax_s8(x, m, sh, diff_min)
    xa, xp = arr(x); out = np.zeros(x.size, np.int8)
    lib.L.arm_softmax_s8(xp, rows, cols, m, sh, diff_min, out.ctypes.data_as(P(C.c_int8)))
    return check("softmax", out, exp, (rows, cols, m, sh, diff_min))


def t_pad(lib, rng):
    shp = [int(rng.integers(1, 4)) for _ in range(4)]
    pre = [int(rng.integers(0, 3)) for _ in range(4)]; post = [int(rng.integers(0, 3)) for _ in range(4)]
    x = rng.integers(-128, 128, shp); v = int(rng.integers(-128, 128))
    exp = G.pad_s8(x, pre, post, v)
    xa, xp = arr(x); out = np.zeros(exp.size, np.int8)
    st = lib.L.arm_pad_s8(xp, out.ctypes.data_as(P(C.c_int8)), C.c_int8(v), C.byref(dims(*shp)),
                          C.byref(dims(*pre)), C.byref(dims(*post)))
    return check("pad", out, exp, (st, shp, pre, post))


def t_transpose(lib, rng):
    shp = [int(rng.integers(1, 5)) for _ in range(4)]
    perm = rng.permutation(4)
    x = rng.integers(-128, 128, shp)
    exp = G.transpose_s8(x, perm)
    xa, xp = arr(x); pa, pp = arr(perm, C.c_uint32); out = np.zeros(exp.size, np.int8)
    st = lib.L.arm_transpose_s8(xp, out.ctypes.data_as(P(C.c_int8)), C.byref(dims(*shp)),
                                C.byref(dims(*exp.shape)), C.byref(TranspP(4, pp)))
    return check("transpose", out, exp, (st, shp, perm))


def t_concat(lib, rng):
    axis = int(rng.integers(0, 4))                      # NumPy axis on (w, z, y, x) = NHWC order
    shp = [int(rng.integers(1, 4)) for _ in range(4)]
    s2 = list(shp); s2[axis] = int(rng.integers(1, 4))
    a = rng.integers(-128, 128, shp); b = rng.integers(-128, 128, s2)
    exp = G.concatenation_s8([a, b], axis)
    out = np.zeros(exp.size, np.int8); op = out.ctypes.data_as(P(C.c_int8))
    w_, z_, y_, x_ = exp.shape
    name = "wzyx"[axis]
    off = 0
    for t in (a, b):
        ta, tp = arr(t); tw, tz, ty, tx = t.shape
        if name == "w":
            lib.L.arm_concatenation_s8_w(tp, tx, ty, tz, tw, op, C.c_uint32(off))
        else:
            outd = {"z": z_, "y": y_, "x": x_}[name]
            getattr(lib.L, "arm_concatenation_s8_" + name)(tp, tx, ty, tz, tw, op, C.c_uint16(outd), C.c_uint32(off))
        off += t.shape[axis]
    return check("concat_" + name, out, exp, (shp, s2))


TESTS = {"conv": t_conv, "dwconv": t_dw, "tconv": t_tconv, "fc": t_fc, "fc_pc": lambda l, r: t_fc(l, r, True),
         "bmm": t_bmm, "avgpool": lambda l, r: t_pool(l, r, "avg"), "maxpool": lambda l, r: t_pool(l, r, "max"),
         "add": t_add, "mul": t_mul, "max": lambda l, r: t_minmax(l, r, "max"),
         "min": lambda l, r: t_minmax(l, r, "min"), "relu": t_relu, "softmax": t_softmax, "pad": t_pad,
         "transpose": t_transpose, "concat": t_concat}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lib", default=os.environ.get("CMSISNN_LIB", os.path.join(ROOT, "build", "cmsisnn", "libcmsisnn.so")))
    ap.add_argument("--trials", type=int, default=40)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("ops", nargs="*")
    a = ap.parse_args()
    lib = Lib(a.lib)
    rng = np.random.default_rng(a.seed)
    allok = True
    for name in a.ops or TESTS:
        ok = run = 0
        for _ in range(a.trials):
            r = TESTS[name](lib, rng)
            if r is None:
                continue
            run += 1; ok += bool(r)
        allok &= ok == run
        print(f"{'OK  ' if ok == run else 'FAIL'} {name:10s} {ok}/{run} bit-exact vs CMSIS-NN")
    sys.exit(0 if allok else 1)


if __name__ == "__main__":
    main()
