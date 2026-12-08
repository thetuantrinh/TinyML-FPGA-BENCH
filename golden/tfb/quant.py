"""Requantisation used by all int8 kernels (FPGA form).

    y = clamp(zp + rshift_round(acc * M, S), lo, hi)

acc: int32 accumulator, M: signed 16-bit multiplier, S: right shift 0..47, rounding half up
(add 2^(S-1), then arithmetic shift right). ReLU is lo = zp, ReLU6 is (lo, hi) = (zp, q(6)).
The product acc*M needs 48 bits; S <= 47 keeps the rounding constant inside that word.
"""
import numpy as np

ACC_BITS, M_BITS, PROD_BITS = 32, 16, 48


def rshift_round(p, s):
    p = np.asarray(p, dtype=object)
    if s == 0:
        return p
    return (p + (1 << (s - 1))) >> s


def clamp(v, lo, hi):
    return np.minimum(np.maximum(v, lo), hi)


def requant(acc, M, S, zp=0, lo=-128, hi=127):
    assert -(1 << 15) <= M < (1 << 15) and 0 <= S <= 47
    acc = np.asarray(acc, dtype=object)
    assert all(-(1 << 31) <= int(a) < (1 << 31) for a in np.ravel(acc)), "accumulator exceeds int32"
    y = clamp(rshift_round(acc * M, S) + zp, lo, hi)
    return np.asarray(y, dtype=np.int64)
