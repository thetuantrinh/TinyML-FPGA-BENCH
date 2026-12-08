"""Integer reference models of TensorFlow Lite Micro int8 kernels that are not in CMSIS-NN.
Each function mirrors the TFLM reference kernel (tensorflow/lite/micro/kernels/...); the compiler checks them
against the TFLM runtime on every compiled model (compiler/tfbc/check.py)."""
import numpy as np


def mbqm64(x, m, s):
    """MultiplyByQuantizedMultiplier(int64 x, int32 m, int shift) (micro/kernels/internal/common.cc, default build):
    16-bit reduced multiplier, one rounding."""
    red = (m + (1 << 15)) >> 16 if m < 0x7FFF0000 else 0x7FFF
    ts = 15 - s
    return (np.asarray(x, dtype=np.int64) * red + (1 << (ts - 1))) >> ts


def mean_params(m, s, n):
    """Multiplier/shift adjusted by the element count, as in QuantizedMeanOrSum (compute_sum = false)."""
    sh = 63 - (64 - int(n).bit_length())          # 63 - clz64(n) = floor(log2 n)
    sh = min(sh, 32)
    sh = min(sh, 31 + s)
    m2 = (int(m) << sh) // int(n)                 # int64 division of non-negative values
    return m2, s - sh


def mbqm32(x, m, s):
    """MultiplyByQuantizedMultiplier(int32 x, ...), default (double rounding) build:
    RoundingDivideByPOT(SaturatingRoundingDoublingHighMul(x << max(s,0), m), max(-s,0))."""
    from .cmsis import doubling_high_mult, divide_by_power_of_two, wrap32
    x = wrap32(np.asarray(x, dtype=np.int64) << max(s, 0))
    return divide_by_power_of_two(doubling_high_mult(x, m), max(-s, 0))


def mean_s8(x, axes, in_zp, out_zp, m, s, keep_dims=True):
    """TFLM int8 MEAN (QuantizedMeanOrSum, U = int32): out = clamp(mbqm32(sum - in_zp*n, m', s') + out_zp).
    m, s = QuantizeMultiplier(in_scale / out_scale). The int32 accumulator selects the int32 overload of
    MultiplyByQuantizedMultiplier (double rounding), not the int64 one."""
    from .cmsis import wrap32
    x = np.asarray(x, dtype=np.int64)
    axes = tuple(sorted(a % x.ndim for a in axes))
    n = int(np.prod([x.shape[a] for a in axes]))
    tot = x.sum(axis=axes, keepdims=keep_dims)
    m2, s2 = mean_params(m, s, n)
    return np.clip(mbqm32(wrap32(tot - in_zp * n), m2, s2) + out_zp, -128, 127)
