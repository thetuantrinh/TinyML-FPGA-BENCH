"""Vector generators for the CMSIS-NN pooling and elementwise kernels: pool2d, add, mul, minmax, clamp.
Golden: golden/tfb/cmsis.py (max_pool_s8, avgpool_s8, elementwise_add_s8, elementwise_mul_s8, maximum_s8,
minimum_s8, relu_q7, relu6_s8). Registered in vec_cmsis.GEN; run through scripts/gen_vectors.py."""
import numpy as np
from vec_cmsis import gen, calib, q_mems, G  # noqa: F401  (calib/q_mems unused: no ROMs here)


def _stats(name, y, lo=-128, hi=127):
    y = np.asarray(y).ravel()
    sat = np.mean((y == lo) | (y == hi)) * 100
    print(f"    {name}: {len(np.unique(y))} unique values, {sat:.1f}% at the clamp limits")


@gen("pool2d")
def gen_pool2d(rng, Test):
    # (note, mode, H, W, C, KH, KW, (sy, sx), (py, px), out_hw or None, act, frames)   mode 0 = max, 1 = avg
    cases = [("max3x3_s2_p1", 0, 7, 7, 3, 3, 3, (2, 2), (1, 1), None, (-128, 127), 3),
             ("avg3x3_s1_p1", 1, 6, 5, 2, 3, 3, (1, 1), (1, 1), None, (-128, 127), 3),   # counts 4/6/9
             ("avg2x2_s2", 1, 8, 8, 4, 2, 2, (2, 2), (0, 0), None, (-128, 127), 3),
             ("max2x3_relu", 0, 6, 7, 2, 2, 3, (1, 2), (0, 1), None, (0, 127), 3),
             ("avg_global", 1, 5, 4, 8, 5, 4, (1, 1), (0, 0), None, (-128, 127), 6),
             ("avg_empty_win", 1, 3, 4, 2, 1, 2, (1, 2), (1, 0), (5, 2), (-128, 127), 3),  # rows 0, 4: count 0
             ("max_empty_win", 0, 3, 4, 2, 2, 1, (2, 1), (2, 0), (3, 4), (-20, 100), 3),    # count-0 -> -128
             ("avg_act_even", 1, 5, 6, 3, 2, 4, (1, 2), (1, 2), None, (-80, 90), 3),
             ("avg_odd_extreme", 1, 4, 4, 2, 3, 3, (1, 1), (0, 0), None, (-128, 127), 4)]
    for k, (nm, mode, H, W, C, KH, KW, st, pd, ohw, act, frames) in enumerate(cases):
        if ohw is None:
            ohw = ((H + 2 * pd[0] - KH) // st[0] + 1, (W + 2 * pd[1] - KW) // st[1] + 1)
        OH, OW = ohw
        t = Test(f"pool2d_{k}", MODE=mode, H=H, W=W, C=C, KH=KH, KW=KW, SY=st[0], SX=st[1], PY=pd[0], PX=pd[1],
                 OH=OH, OW=OW, ACT_MIN=act[0], ACT_MAX=act[1])
        t.note = nm
        ys = []
        for f in range(frames):
            if f == 0 and frames >= 3:
                x = np.full((1, H, W, C), -128)                              # extremes
                x[..., ::2] = 127 if mode == 0 else -128
            elif f == 1 and frames >= 4:
                x = np.full((1, H, W, C), 127)
            elif f == 2 and mode == 1:
                x = rng.integers(-128, 40, (1, H, W, C))                     # mostly negative sums
            else:
                x = rng.integers(-128, 128, (1, H, W, C))
            fn = G.max_pool_s8 if mode == 0 else G.avgpool_s8
            y = fn(x, (KH, KW), st, pd, (OH, OW), act)
            t.inp += [[v] for v in x.ravel()]
            t.exp += [[v] for v in y.ravel()]
            ys.append(y.ravel())
        t.write()
        _stats(nm, np.concatenate(ys), *act)


def _add_params(rng, sa, sb, so, ls=20):
    twice = 2 * max(sa, sb)
    am, ash = G.quantize_multiplier(sa / twice)
    bm, bsh = G.quantize_multiplier(sb / twice)
    om, osh = G.quantize_multiplier(twice / ((1 << ls) * so))
    return am, ash, bm, bsh, om, osh


@gen("add")
def gen_add(rng, Test):
    # (note, sa, sb, so, a_off, b_off, out_off, act, n)   TFLite-derived (LEFT_SHIFT = 20, as TFLM does)
    cases = [("tflite_rand", .05, .03, .08, None, None, None, (-128, 127), 600),
             ("relu_fused", .02, .09, .15, None, None, None, (-3, 127), 400),
             ("equal_scales", .04, .04, .06, 128, -127, -128, (-128, 127), 400),
             ("small_out_scale", .07, .012, .05, -5, 17, 3, (-128, 127), 400)]
    for k, (nm, sa, sb, so, ao, bo, oo, act, n) in enumerate(cases):
        am, ash, bm, bsh, om, osh = _add_params(rng, sa, sb, so)
        ao = int(rng.integers(-127, 129)) if ao is None else ao
        bo = int(rng.integers(-127, 129)) if bo is None else bo
        oo = int(rng.integers(-40, 41)) if oo is None else oo
        a = rng.integers(-128, 128, n)
        b = rng.integers(-128, 128, n)
        a[:8] = [-128, -128, 127, 127, 0, -1, 1, -ao if -128 <= -ao <= 127 else 0]
        b[:8] = [-128, 127, -128, 127, 0, 1, -1, -bo if -128 <= -bo <= 127 else 0]
        y = G.elementwise_add_s8(a, b, ao, am, ash, bo, bm, bsh, 20, oo, om, osh, act)
        _write_elem(Test, f"add_{k}", nm, a, b, y, act, A_OFF=ao, A_MULT=am, A_SHIFT=ash, B_OFF=bo, B_MULT=bm,
                    B_SHIFT=bsh, LEFT_SHIFT=20, OUT_OFF=oo, OUT_MULT=om, OUT_SHIFT=osh, ACT_MIN=act[0],
                    ACT_MAX=act[1])
    # extreme: positive output shift, LEFT_SHIFT 0, multipliers near the limits (exercises the left-shift path)
    a, b = rng.integers(-128, 128, 300), rng.integers(-128, 128, 300)
    p = dict(A_OFF=3, A_MULT=(1 << 31) - 1, A_SHIFT=1, B_OFF=-9, B_MULT=1 << 30, B_SHIFT=2, LEFT_SHIFT=0,
             OUT_OFF=-7, OUT_MULT=1288490189, OUT_SHIFT=-3, ACT_MIN=-128, ACT_MAX=127)
    y = G.elementwise_add_s8(a, b, 3, p["A_MULT"], 1, -9, p["B_MULT"], 2, 0, -7, p["OUT_MULT"], -3)
    _write_elem(Test, "add_4", "pos_shifts", a, b, y, (-128, 127), **p)


def _write_elem(Test, name, note, a, b, y, act, **params):
    t = Test(name, **params)
    t.note = note
    t.inp = [[int(u), int(v)] for u, v in zip(a, b)]
    t.exp = [[int(v)] for v in np.ravel(y)]
    t.write()
    _stats(note, y, *act)


@gen("mul")
def gen_mul(rng, Test):
    # (note, a_off, b_off, out_off, act, target std)
    cases = [("tflite_rand", None, None, None, (-128, 127), 40.0),
             ("relu_fused", None, None, None, (-10, 127), 35.0),
             ("extreme_offsets", 128, 128, -128, (-128, 127), 30.0),
             ("neg_offsets", -127, 5, 20, (-100, 100), 45.0)]
    for k, (nm, ao, bo, oo, act, tgt) in enumerate(cases):
        ao = int(rng.integers(-127, 129)) if ao is None else ao
        bo = int(rng.integers(-127, 129)) if bo is None else bo
        oo = int(rng.integers(-40, 41)) if oo is None else oo
        n = 500
        a, b = rng.integers(-128, 128, n), rng.integers(-128, 128, n)
        a[:6] = [-128, 127, -128, 127, 0, 1]
        b[:6] = [-128, -128, 127, 127, 0, -1]
        prod = (a + ao) * (b + bo)
        om, osh = G.quantize_multiplier(tgt / (prod.std() + 1.0))
        y = G.elementwise_mul_s8(a, b, ao, bo, oo, om, osh, act)
        _write_elem(Test, f"mul_{k}", nm, a, b, y, act, A_OFF=ao, B_OFF=bo, OUT_OFF=oo, OUT_MULT=om,
                    OUT_SHIFT=osh, ACT_MIN=act[0], ACT_MAX=act[1])


@gen("minmax")
def gen_minmax(rng, Test):
    for k, mode in enumerate([0, 1]):
        a, b = rng.integers(-128, 128, 400), rng.integers(-128, 128, 400)
        a[:6] = [-128, 127, -128, 127, 5, -1]
        b[:6] = [-128, -128, 127, 127, 5, 0]
        y = G.maximum_s8(a, b) if mode == 0 else G.minimum_s8(a, b)
        _write_elem(Test, f"minmax_{k}", "max" if mode == 0 else "min", a, b, y, (-128, 127), MODE=mode)


@gen("clamp")
def gen_clamp(rng, Test):
    x = np.r_[np.arange(-128, 128), rng.integers(-128, 128, 300)]
    for k, (lo, hi, fn) in enumerate([(0, 127, G.relu_q7), (0, 6, G.relu6_s8),
                                      (-20, 50, lambda v: np.clip(v, -20, 50)),
                                      (-128, 127, lambda v: np.clip(v, -128, 127))]):
        y = fn(x)
        t = Test(f"clamp_{k}", LO=lo, HI=hi)
        t.inp = [[int(v)] for v in x]
        t.exp = [[int(v)] for v in y]
        t.write()
