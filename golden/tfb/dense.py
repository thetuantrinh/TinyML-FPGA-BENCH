"""Fully connected int8 layer: acc[o] = b[o] + sum_i x[i] * W[o, i]; y = requant(acc)."""
import numpy as np
from .quant import requant


def dense(x, W, b, M, S, zp=0, lo=-128, hi=127):
    """x (N_IN,) int8, W (N_OUT, N_IN) int8, b (N_OUT,) int32 -> y (N_OUT,) int8 and acc (N_OUT,) int32."""
    x = np.asarray(x, dtype=object)
    W = np.asarray(W, dtype=object)
    acc = np.asarray(b, dtype=object) + W.dot(x)
    return requant(acc, M, S, zp, lo, hi), np.asarray(acc, dtype=np.int64)
