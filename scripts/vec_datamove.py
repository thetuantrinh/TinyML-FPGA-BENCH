"""Vector generators for the CMSIS-NN compatible int8 data-movement kernels pad, transpose and concat
(golden: golden/tfb/cmsis.py pad_s8, transpose_s8, concatenation_s8). Registered into vec_cmsis.GEN."""
import numpy as np
from vec_cmsis import gen, G


def _x(rng, shape):
    return rng.integers(-128, 128, shape)


@gen("pad")
def gen_pad(rng, Test):
    # (input dims NHWC, pre, post, pad value)
    cases = [((1, 4, 5, 3), (0, 1, 2, 0), (0, 2, 1, 0), -3),          # spatial padding (typical arm_pad_s8)
             ((2, 3, 2, 4), (1, 0, 1, 2), (1, 1, 0, 1), 5),           # pads on every axis, N > 1
             ((1, 3, 4, 2), (0, 0, 0, 0), (0, 0, 0, 0), 9),           # identity
             ((1, 1, 1, 1), (0, 2, 0, 1), (1, 0, 3, 0), -128),        # dims of 1
             ((1, 1, 6, 1), (0, 0, 3, 0), (0, 0, 0, 2), 127),         # 1-D, pre only on W, post only on C
             ((3, 2, 1, 2), (2, 0, 0, 0), (0, 0, 2, 3), 0)]           # zero pad value
    for k, (d, pre, post, val) in enumerate(cases):
        p = {f"D{i}": d[i] for i in range(4)}
        p.update({f"PRE{i}": pre[i] for i in range(4)})
        p.update({f"POST{i}": post[i] for i in range(4)})
        p["PAD_VAL"] = val
        t = Test(f"pad_{k}", **p)
        for _ in range(3 if k % 2 else 2):
            x = _x(rng, d)
            y = G.pad_s8(x, pre, post, val)
            t.inp += [[v] for v in x.ravel()]
            t.exp += [[v] for v in y.ravel()]
        t.write()


@gen("transpose")
def gen_transpose(rng, Test):
    cases = [((1, 4, 5, 3), (0, 3, 1, 2)),     # NHWC -> NCHW
             ((1, 3, 4, 2), (0, 1, 2, 3)),     # identity
             ((2, 3, 4, 2), (3, 2, 1, 0)),     # full reversal
             ((3, 2, 2, 5), (1, 0, 3, 2)),
             ((1, 5, 3, 2), (0, 2, 1, 3)),     # H <-> W
             ((2, 2, 3, 3), (2, 3, 0, 1)),
             ((1, 1, 1, 1), (3, 1, 2, 0)),     # single element
             ((1, 3, 1, 4), (0, 3, 2, 1))]     # NCHW -> NHWC style with W = 1
    for k, (d, perm) in enumerate(cases):
        p = {f"D{i}": d[i] for i in range(4)}
        p.update({f"P{i}": perm[i] for i in range(4)})
        t = Test(f"transpose_{k}", **p)
        for _ in range(3 if k % 2 else 2):
            x = _x(rng, d)
            y = G.transpose_s8(x, perm)
            t.inp += [[v] for v in x.ravel()]
            t.exp += [[v] for v in y.ravel()]
        t.write()


@gen("concat")
def gen_concat(rng, Test):
    # (dims of A, size of B along AXIS, AXIS)
    cases = [((1, 3, 4, 2), 3, 3),             # channels (arm_concatenation_s8_x)
             ((1, 3, 2, 4), 5, 2),             # W (_y)
             ((2, 2, 3, 2), 1, 1),             # H (_z)
             ((1, 2, 3, 2), 2, 0),             # N (_w)
             ((2, 1, 1, 1), 1, 3),             # dims of 1
             ((1, 1, 2, 3), 2, 1),             # one outer block: pure pass-through
             ((3, 2, 2, 1), 2, 0)]             # batch concat with N > 1
    for k, (a, bax, axis) in enumerate(cases):
        b = list(a)
        b[axis] = bax
        p = {f"A{i}": a[i] for i in range(4)}
        p.update(B_AX=bax, AXIS=axis)
        t = Test(f"concat_{k}", **p)
        for _ in range(3 if k % 2 else 2):
            xa, xb = _x(rng, a), _x(rng, tuple(b))
            y = G.concatenation_s8([xa, xb], axis)
            t.inp += [[v] for v in xa.ravel()] + [[v] for v in xb.ravel()]
            t.exp += [[v] for v in y.ravel()]
        t.write()
