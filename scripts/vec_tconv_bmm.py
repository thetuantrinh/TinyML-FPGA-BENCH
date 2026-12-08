"""Vector generators for tfb_tconv2d (arm_transpose_conv_s8) and tfb_bmm (arm_batch_matmul_s8).
Golden: golden/tfb/cmsis.py transpose_conv_s8 / batch_matmul_s8. Imported by gen_vectors.py."""
import numpy as np
from vec_cmsis import gen, calib, q_mems, G


def _stats(t, y, lo, hi):
    y = np.asarray(y).ravel()
    sat = float(np.mean((y == lo) | (y == hi))) * 100
    t.note = (t.note or "") + f" uniq={len(np.unique(y))} sat={sat:.1f}%"
    print(f"    {t.note}")


@gen("tconv2d")
def gen_tconv2d(rng, Test):
    # (name, H, W, CI, CO, KH, KW, stride, pad, (OH, OW) or None for the natural size (H-1)*S + K - 2P)
    cases = [("k3s2p1", 4, 4, 3, 4, 3, 3, (2, 2), (1, 1), None),
             ("k2x3s1", 5, 3, 2, 3, 2, 3, (1, 1), (0, 1), None),
             ("k1s2_holes", 3, 4, 4, 2, 1, 1, (2, 2), (0, 0), None),
             ("k3x2s21_ohw", 4, 5, 2, 5, 3, 2, (2, 1), (0, 1), (10, 3)),
             ("tconv1d", 1, 8, 5, 3, 1, 3, (1, 2), (0, 2), None),
             ("k2s2_relu", 3, 3, 6, 6, 2, 2, (2, 2), (0, 0), None)]
    for k, (nm, H, W, CI, CO, KH, KW, st, pd, ohw) in enumerate(cases):
        OH, OW = ohw or ((H - 1) * st[0] + KH - 2 * pd[0], (W - 1) * st[1] + KW - 2 * pd[1])
        io, oo = int(rng.integers(-127, 129)), int(rng.integers(-40, 41))
        relu = nm.endswith("relu")                                 # fused ReLU: zero point as lower bound
        lo, hi = (oo, 127) if relu else (-128, 127)
        w = rng.integers(-127, 128, (CO, KH, KW, CI))
        xs = [rng.integers(-128, 128, (1, H, W, CI)) for _ in range(2)]
        z = np.zeros(CO, np.int64)

        def run(x, b, m, s, acc=False):
            return G.transpose_conv_s8(x, w, b, io, oo, m, s, (OH, OW), st, pd, (lo, hi), return_acc=acc)
        acc = np.concatenate([run(x, z, z, z, True).reshape(-1, CO) for x in xs])
        b, m, s = calib(rng, acc, target=30.0 if relu else 45.0)
        if relu:                                                   # shift the mean up so few outputs clip at 0
            b = b + np.round(1.6 * acc.std(0)).astype(np.int64)
        t = Test(f"tconv2d_{k}", H=H, W=W, CI=CI, CO=CO, KH=KH, KW=KW, SY=st[0], SX=st[1], PY=pd[0], PX=pd[1],
                 OH=OH, OW=OW, IN_OFF=io, OUT_OFF=oo, ACT_MIN=lo, ACT_MAX=hi)
        t.note = nm
        q_mems(t, w, b, m, s)
        ys = []
        for x in xs:
            y = run(x, b, m, s)
            ys.append(y)
            t.inp += [[v] for v in x.ravel()]
            t.exp += [[v] for v in y.ravel()]
        t.write()
        _stats(t, ys, lo, hi)


@gen("bmm")
def gen_bmm(rng, Test):
    # (name, B, R, C, K, relu)
    cases = [("b2", 2, 3, 4, 8, False), ("k1", 1, 4, 5, 1, False), ("b3k16", 3, 2, 2, 16, False),
             ("b2_relu", 2, 5, 3, 7, True), ("row_k32", 1, 1, 12, 32, False)]
    for k, (nm, B, R, C, K, relu) in enumerate(cases):
        io, fo = int(rng.integers(-127, 129)), int(rng.integers(-127, 129))
        if k == 4:
            io, fo = 128, -127                                     # extreme offsets
        if relu:                                                   # same-sign offsets: acc mostly > 0
            io, fo = 100, 90
        lhs = [rng.integers(-128, 128, (1, B, R, K)) for _ in range(2)]
        rhs = [rng.integers(-128, 128, (1, B, C, K)) for _ in range(2)]
        acc = np.concatenate([((l + io) @ np.swapaxes(r + fo, -1, -2)).reshape(-1, 1) for l, r in zip(lhs, rhs)])
        # per-tensor scale from the accumulator spread; there is no bias and the mean can be large
        # (calib cannot centre it with a bias), so the scale also bounds the mean and OUT_OFF centres the result
        real = min(40.0 / (acc.std() + 1.0), 60.0 / (abs(acc.mean()) + 1.0)) * np.exp(rng.uniform(-0.2, 0.2))
        mult, shift = G.quantize_multiplier(float(real))
        q = G.requantize(acc, mult, shift)
        oo = int(np.clip(-np.round(q.mean()), -128, 127))
        lo, hi = (oo, 127) if relu else (-128, 127)
        t = Test(f"bmm_{k}", B=B, R=R, C=C, K=K, IN_OFF=io, FILT_OFF=fo, OUT_OFF=oo, MULT=mult, SHIFT=shift,
                 ACT_MIN=lo, ACT_MAX=hi)
        t.note = nm
        ys = []
        for l, r in zip(lhs, rhs):
            y = G.batch_matmul_s8(l, r, io, fo, oo, mult, shift, (lo, hi))
            ys.append(y)
            t.inp += [[v] for v in l.ravel()] + [[v] for v in r.ravel()]
            t.exp += [[v] for v in y.ravel()]
        t.write()
        _stats(t, ys, lo, hi)
