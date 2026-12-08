"""Integer reference models of the CMSIS-NN int8 operators (bit-exact with CMSIS-NN / TFLM reference kernels).

Every function mirrors one CMSIS-NN entry point (default build: double rounding, no DSP/MVE). Tensors are NHWC
NumPy integer arrays. `scripts/xcheck_cmsis.py` checks each function against the compiled CMSIS-NN C library.

Quantisation (TFLite int8 spec):
    offsets: input_offset = -input_zero_point, output_offset = output_zero_point
    acc = bias + sum (x + input_offset) * (w + filter_offset)
    y   = clamp(requantize(acc, multiplier, shift) + output_offset, act_min, act_max)
    requantize(v, M, s) = div_pow2(doubling_high_mult(v << max(s, 0), M), max(-s, 0))
"""
import numpy as np

I32_MIN, I32_MAX = -(1 << 31), (1 << 31) - 1


def _i64(a):
    return np.asarray(a, dtype=np.int64)


def wrap32(v):
    v = _i64(v)
    return ((v + (1 << 31)) & 0xFFFFFFFF) - (1 << 31)


# ------------------------------------------------------------------ fixed-point helpers (arm_nnsupportfunctions.h)
def doubling_high_mult_no_sat(m1, m2):
    """(m1*m2 + 2^30) >> 31 (floor), truncated to int32."""
    return wrap32((_i64(m1) * _i64(m2) + (1 << 30)) >> 31)


def doubling_high_mult(m1, m2):
    """Saturating rounding doubling high multiply (gemmlowp SRDHM): rounds half away from zero."""
    m1, m2 = _i64(m1), _i64(m2)
    p = m1 * m2
    nudge = np.where((m1 < 0) ^ (m2 < 0), 1 - (1 << 30), 1 << 30)
    s = p + nudge
    q = np.where(s >= 0, s >> 31, -((-s) >> 31))          # C division truncates toward zero
    q = np.where((m1 == I32_MIN) & (m2 == I32_MIN), I32_MAX, q)
    return wrap32(q)


def divide_by_power_of_two(x, e):
    """Rounding arithmetic shift right, midpoint away from zero. e in [0, 31]."""
    x, e = _i64(x), _i64(e)
    mask = (np.int64(1) << e) - 1
    rem = x & mask
    res = x >> e
    thr = (mask >> 1) + (res < 0)
    return res + (rem > thr)


def requantize(v, mult, shift):
    v, mult, shift = _i64(v), _i64(mult), _i64(shift)
    ls = np.maximum(shift, 0)
    rs = np.maximum(-shift, 0)
    return divide_by_power_of_two(doubling_high_mult_no_sat(wrap32(v << ls), mult), rs)


def _out(acc, mult, shift, out_off, act_min, act_max):
    return np.clip(requantize(acc, mult, shift) + out_off, act_min, act_max).astype(np.int64)


# ------------------------------------------------------------------ convolutions
def conv_s8(x, w, bias, in_off, out_off, mult, shift, stride=(1, 1), pad=(0, 0), dil=(1, 1),
            act=(-128, 127), out_hw=None, return_acc=False):
    """arm_convolve_s8 / arm_convolve_wrapper_s8. x (N,H,W,Ci), w (Co,KH,KW,Ci/groups), bias (Co,) or None,
    mult/shift (Co,). stride/pad/dil are (h, w). Grouped convolution when w.shape[3] < Ci."""
    x, w = _i64(x), _i64(w)
    N, H, W, Ci = x.shape
    Co, KH, KW, Cg = w.shape
    groups = Ci // Cg
    sy, sx = stride; py, px = pad; dy, dx = dil
    if out_hw is None:
        out_hw = ((H + 2 * py - dy * (KH - 1) - 1) // sy + 1, (W + 2 * px - dx * (KW - 1) - 1) // sx + 1)
    OH, OW = out_hw
    xo = x + in_off
    acc = np.zeros((N, OH, OW, Co), dtype=np.int64)
    if bias is not None:
        acc += _i64(bias)
    cpg = Co // groups
    for ky in range(KH):
        for kx in range(KW):
            iy = np.arange(OH) * sy - py + ky * dy
            ix = np.arange(OW) * sx - px + kx * dx
            vy, vx = (iy >= 0) & (iy < H), (ix >= 0) & (ix < W)
            patch = np.zeros((N, OH, OW, Ci), dtype=np.int64)
            patch[:, vy[:, None] & vx[None, :]] = xo[:, iy[vy]][:, :, ix[vx]].reshape(N, -1, Ci)
            for g in range(groups):
                sl = slice(g * cpg, (g + 1) * cpg)
                acc[..., sl] += patch[..., g * Cg:(g + 1) * Cg] @ w[sl, ky, kx, :].T
    return acc if return_acc else _out(acc, _i64(mult), _i64(shift), out_off, *act)


def depthwise_conv_s8(x, w, bias, in_off, out_off, mult, shift, ch_mult=1, stride=(1, 1), pad=(0, 0),
                      dil=(1, 1), act=(-128, 127), out_hw=None, return_acc=False):
    """arm_depthwise_conv_wrapper_s8. x (N,H,W,Ci), w (1,KH,KW,Co) with Co = Ci*ch_mult,
    output channel oc = ic*ch_mult + m reads input channel ic."""
    x, w = _i64(x), _i64(w)
    N, H, W, Ci = x.shape
    _, KH, KW, Co = w.shape
    assert Co == Ci * ch_mult
    sy, sx = stride; py, px = pad; dy, dx = dil
    if out_hw is None:
        out_hw = ((H + 2 * py - dy * (KH - 1) - 1) // sy + 1, (W + 2 * px - dx * (KW - 1) - 1) // sx + 1)
    OH, OW = out_hw
    xo = np.repeat(x + in_off, ch_mult, axis=3)                # channel oc -> input oc // ch_mult
    acc = np.zeros((N, OH, OW, Co), dtype=np.int64)
    if bias is not None:
        acc += _i64(bias)
    for ky in range(KH):
        for kx in range(KW):
            iy = np.arange(OH) * sy - py + ky * dy
            ix = np.arange(OW) * sx - px + kx * dx
            vy, vx = (iy >= 0) & (iy < H), (ix >= 0) & (ix < W)
            patch = np.zeros((N, OH, OW, Co), dtype=np.int64)
            patch[:, vy[:, None] & vx[None, :]] = xo[:, iy[vy]][:, :, ix[vx]].reshape(N, -1, Co)
            acc += patch * w[0, ky, kx]
    return acc if return_acc else _out(acc, _i64(mult), _i64(shift), out_off, *act)


def transpose_conv_s8(x, w, bias, in_off, out_off, mult, shift, out_hw, stride=(1, 1), pad=(0, 0),
                      act=(-128, 127), return_acc=False):
    """arm_transpose_conv_s8. x (N,H,W,Ci), w (Co,KH,KW,Ci). Scatter form:
    out[iy*sy - py + ky, ix*sx - px + kx, oc] += (x[iy, ix, ic] + in_off) * w[oc, ky, kx, ic]."""
    x, w = _i64(x), _i64(w)
    N, H, W, Ci = x.shape
    Co, KH, KW, _ = w.shape
    sy, sx = stride; py, px = pad
    OH, OW = out_hw
    acc = np.zeros((N, OH, OW, Co), dtype=np.int64)
    if bias is not None:
        acc += _i64(bias)
    xo = x + in_off
    for ky in range(KH):
        for kx in range(KW):
            contrib = xo @ w[:, ky, kx, :].T                   # (N,H,W,Co)
            for iy in range(H):
                oy = iy * sy - py + ky
                if not 0 <= oy < OH:
                    continue
                for ix in range(W):
                    ox = ix * sx - px + kx
                    if 0 <= ox < OW:
                        acc[:, oy, ox] += contrib[:, iy, ix]
    return acc if return_acc else _out(acc, _i64(mult), _i64(shift), out_off, *act)


# ------------------------------------------------------------------ fully connected / matmul
def fully_connected_s8(x, w, bias, in_off, filt_off, out_off, mult, shift, act=(-128, 127), return_acc=False):
    """arm_fully_connected_s8 (scalar mult/shift) and arm_fully_connected_per_channel_s8 (arrays).
    x (N,K), w (Co,K) (CMSIS stores the filter as [Co][K]), bias (Co,) or None."""
    x, w = _i64(x), _i64(w)
    acc = (x + in_off) @ (w + filt_off).T
    if bias is not None:
        acc = acc + _i64(bias)
    return acc if return_acc else _out(acc, _i64(mult), _i64(shift), out_off, *act)


def batch_matmul_s8(lhs, rhs, in_off, filt_off, out_off, mult, shift, act=(-128, 127)):
    """arm_batch_matmul_s8 (adj_x = adj_y = false, rhs already transposed as in TFLM).
    lhs (N,H,R,K), rhs (N',H',C,K) broadcast on N and H -> out (max N, max H, R, C)."""
    lhs, rhs = _i64(lhs) + in_off, _i64(rhs) + filt_off
    acc = lhs @ np.swapaxes(rhs, -1, -2)
    return _out(acc, mult, shift, out_off, *act)


# ------------------------------------------------------------------ pooling
def _pool_windows(H, W, KH, KW, stride, pad, OH, OW):
    sy, sx = stride; py, px = pad
    for oy in range(OH):
        y0 = oy * sy - py
        ys = range(max(0, y0), min(H, y0 + KH))
        for ox in range(OW):
            x0 = ox * sx - px
            yield oy, ox, ys, range(max(0, x0), min(W, x0 + KW))


def avgpool_s8(x, k, stride, pad, out_hw, act=(-128, 127)):
    """arm_avgpool_s8: mean over the valid window, sum/count rounded half away from zero (C division)."""
    x = _i64(x)
    N, H, W, C = x.shape
    y = np.zeros((N,) + tuple(out_hw) + (C,), dtype=np.int64)
    for oy, ox, ys, xs in _pool_windows(H, W, *k, stride, pad, *out_hw):
        cnt = len(ys) * len(xs)
        if cnt == 0:
            continue
        s = x[:, ys.start:ys.stop, xs.start:xs.stop].sum(axis=(1, 2))
        s = np.where(s > 0, s + cnt // 2, s - cnt // 2)
        q = np.where(s >= 0, s // cnt, -((-s) // cnt))
        y[:, oy, ox] = np.clip(q, *act)
    return y


def max_pool_s8(x, k, stride, pad, out_hw, act=(-128, 127)):
    """arm_max_pool_s8."""
    x = _i64(x)
    N, H, W, C = x.shape
    y = np.full((N,) + tuple(out_hw) + (C,), -128, dtype=np.int64)
    for oy, ox, ys, xs in _pool_windows(H, W, *k, stride, pad, *out_hw):
        if len(ys) and len(xs):
            y[:, oy, ox] = np.clip(x[:, ys.start:ys.stop, xs.start:xs.stop].max(axis=(1, 2)), *act)
    return y


# ------------------------------------------------------------------ elementwise
def elementwise_add_s8(a, b, a_off, a_mult, a_shift, b_off, b_mult, b_shift, left_shift,
                       out_off, out_mult, out_shift, act=(-128, 127)):
    """arm_elementwise_add_s8 (same shape)."""
    ia = requantize((_i64(a) + a_off) << left_shift, a_mult, a_shift)
    ib = requantize((_i64(b) + b_off) << left_shift, b_mult, b_shift)
    return _out(ia + ib, out_mult, out_shift, out_off, *act)


def elementwise_mul_s8(a, b, a_off, b_off, out_off, out_mult, out_shift, act=(-128, 127)):
    """arm_elementwise_mul_s8 (same shape)."""
    return _out((_i64(a) + a_off) * (_i64(b) + b_off), out_mult, out_shift, out_off, *act)


def maximum_s8(a, b):
    """arm_maximum_s8 (NumPy broadcasting on NHWC, as in CMSIS-NN)."""
    return np.maximum(_i64(a), _i64(b))


def minimum_s8(a, b):
    """arm_minimum_s8."""
    return np.minimum(_i64(a), _i64(b))


def relu_q7(x):
    return np.maximum(_i64(x), 0)


def relu6_s8(x):
    return np.clip(_i64(x), 0, 6)


# ------------------------------------------------------------------ softmax (arm_nn_softmax_common_s8)
def _mul_pow2(v, e):
    thr = (1 << (31 - e)) - 1
    return np.where(v > thr, I32_MAX, np.where(v < -thr, I32_MIN, wrap32(_i64(v) << e)))


def exp_on_negative_values(val):
    val = _i64(val)
    sh = 24
    vmq = (val & ((1 << sh) - 1)) - (1 << sh)
    rem = vmq - val
    x = wrap32((vmq << 5) + (1 << 28))
    x2 = doubling_high_mult(x, x)
    dhm, d2 = doubling_high_mult, divide_by_power_of_two
    inner = d2(dhm(d2(dhm(x2, x2), 2) + dhm(x2, x), 715827883) + x2, 1)
    res = 1895147668 + dhm(1895147668, x + inner)
    for k, c in enumerate([1672461947, 1302514674, 790015084, 290630308, 39332535, 720401, 242]):
        res = np.where((rem & (1 << (sh + k))) != 0, dhm(res, c), res)
    return np.where(val == 0, I32_MAX, res)


def one_over_one_plus_x(val):
    s = _i64(val) + I32_MAX
    half = np.where(s >= 0, (s + 1) // 2, -((-(s - 1)) // 2))        # (sum +/- 1) / 2 truncating
    dhm = doubling_high_mult
    x = 1515870810 + dhm(half, -1010580540)
    for _ in range(3):
        x = x + _mul_pow2(dhm(x, (1 << 29) - dhm(half, x)), 2)
    return _mul_pow2(x, 1)


def clz32(v):
    v = int(v) & 0xFFFFFFFF
    return 32 - v.bit_length()


def softmax_s8(x, mult, shift, diff_min):
    """arm_softmax_s8 over the last axis."""
    x = _i64(x)
    rows = x.reshape(-1, x.shape[-1])
    out = np.empty_like(rows)
    ACC = 12
    for r, row in enumerate(rows):
        diff = row - row.max()
        ok = diff >= diff_min
        e = exp_on_negative_values(doubling_high_mult(wrap32(diff << shift), mult))
        s = int(np.sum(np.where(ok, divide_by_power_of_two(e, ACC), 0)))
        s = int(wrap32(s))
        head = clz32(s)
        scale = one_over_one_plus_x(wrap32(((s << head) if s > 0 else 0) - (1 << 31)))
        bits = ACC - head + 23
        if bits > 31:
            out[r] = -128
            continue
        res = divide_by_power_of_two(doubling_high_mult(scale, e), bits) - 128
        out[r] = np.where(ok, np.clip(res, -128, 127), -128)
    return out.reshape(x.shape)


# ------------------------------------------------------------------ data movement
def pad_s8(x, pre, post, value):
    """arm_pad_s8: pre/post are (n, h, w, c) pad counts."""
    return np.pad(_i64(x), list(zip(pre, post)), constant_values=value)


def transpose_s8(x, perm):
    """arm_transpose_s8: output dim i = input dim perm[i]."""
    return np.transpose(_i64(x), perm)


def concatenation_s8(xs, axis):
    """arm_concatenation_s8_{w,z,y,x}: CMSIS axes x,y,z,w are innermost-first, i.e. NumPy axes 3,2,1,0 of
    an NHWC-ordered (w,z,y,x) array."""
    return np.concatenate([_i64(x) for x in xs], axis=axis)


def reshape_s8(x, shape):
    return _i64(x).reshape(shape)


# ------------------------------------------------------------------ helpers for building layers
def quantize_multiplier(real):
    """TFLite QuantizeMultiplier: real = M * 2^(shift - 31), M in [2^30, 2^31)."""
    if real == 0:
        return 0, 0
    m, e = np.frexp(real)
    q = int(np.floor(abs(m) * (1 << 31) + 0.5)) * (1 if m >= 0 else -1)     # std::round: half away from zero
    if q == (1 << 31):
        q //= 2
        e += 1
    if e < -31:
        return 0, 0
    return q, int(e)
