"""Lower an int8 TFLite graph to TinyML-FPGA-BENCH kernel instances.

Every integer parameter (per-channel multipliers/shifts, offsets, activation ranges, paddings, softmax constants)
is derived exactly as TensorFlow Lite Micro's Prepare() functions do, and every node carries a golden function
(golden/tfb) so the lowered graph can be executed in NumPy and compared tensor by tensor with the TFLite
reference interpreter (see check.py).
"""
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "golden"))
from tfb import cmsis as G  # noqa: E402
from tfb import tflm as TM  # noqa: E402

from .reader import ACTNAME, S  # noqa: E402

IDENTITY_OPS = {"RESHAPE", "SQUEEZE", "EXPAND_DIMS"}
SHAPE_OPS = {"SHAPE", "STRIDED_SLICE", "PACK", "CONCATENATION", "GATHER", "SLICE", "CAST", "FILL", "ADD", "MUL",
             "SUB", "BROADCAST_ARGS", "REDUCE_PROD"}
FLOAT_UNARY = {"ELU", "EXP", "LOG", "SIN", "COS", "SQRT", "RSQRT", "SQUARE", "ABS", "NEG", "TANH", "LOGISTIC",
               "RELU", "RELU6", "RELU_N1_TO_1", "LEAKY_RELU", "HARD_SWISH", "GELU", "FLOOR", "CEIL", "ROUND",
               "SIGN", "ADD", "SUB", "MUL", "DIV", "MAXIMUM", "MINIMUM", "POW", "SQUARED_DIFFERENCE"}
LUT_OPS = {"LOGISTIC", "TANH", "ELU", "HARD_SWISH", "LEAKY_RELU", "ABS", "NEG", "RSQRT", "RELU", "RELU6",
           "RELU_N1_TO_1", "RELU_0_TO_1", "QUANTIZE"}


class LoweringError(Exception):
    pass


class Node:
    """One kernel instance. kernel: RTL name without the tfb_ prefix; inputs: tensor ids (1 or 2);
    out: tensor id; generics: integer generics; mems: generic -> (values, bits); fn: golden function."""

    def __init__(self, name, kernel, inputs, out, generics, mems=None, fn=None, op=None, lanes=1, join=None):
        self.name, self.kernel, self.inputs, self.out = name, kernel, inputs, out
        self.generics, self.mems, self.fn, self.op = generics, mems or {}, fn, op
        self.lanes = lanes          # input lanes of the kernel (2 = fed by a join in zip mode)
        self.join = join            # None, "zip" or "cat"

    def __repr__(self):
        return f"{self.name}:{self.kernel}{self.inputs}->{self.out}"


# ------------------------------------------------------------------ TFLite Prepare() arithmetic
def quantize_multiplier(real):
    return G.quantize_multiplier(float(real))


def round_away(x):
    return int(math.floor(abs(x) + 0.5)) * (1 if x >= 0 else -1)


def act_range(fa, scale, zp):
    """CalculateActivationRangeQuantized for int8."""
    qmin, qmax = -128, 127
    q = lambda f: zp + round_away(f / float(scale))  # noqa: E731
    name = ACTNAME.get(fa, "NONE")
    if name == "NONE":
        return qmin, qmax
    if name == "RELU":
        return max(qmin, q(0.0)), qmax
    if name == "RELU6":
        return max(qmin, q(0.0)), min(qmax, q(6.0))
    if name == "RELU_N1_TO_1":
        return max(qmin, q(-1.0)), min(qmax, q(1.0))
    raise LoweringError(f"fused activation {name} not supported")


def padding(in_, k, s, d, pad_type):
    """ComputePaddingHeightWidth: (pad_before, out)."""
    eff = (k - 1) * d + 1
    out = (in_ + s - 1) // s if pad_type == S.Padding.SAME else (in_ - eff + s) // s
    total = max(0, (out - 1) * s + eff - in_)
    return total // 2, out


def nhwc(shape):
    shape = tuple(shape)
    if len(shape) > 4:
        raise LoweringError(f"rank {len(shape)} tensors not supported")
    return (1,) * (4 - len(shape)) + shape


def per_channel_q(in_t, w_t, out_t, n):
    ws = w_t.scale.astype(np.float64)
    if ws.size == 1:
        ws = np.full(n, ws[0])
    ms = [quantize_multiplier(float(in_t.s) * w / float(out_t.s)) for w in ws]
    return np.array([m for m, _ in ms]), np.array([s for _, s in ms])


# ------------------------------------------------------------------ lowering
class Lowerer:
    def __init__(self, graph, lut_eval=None, linebuf=False):
        self.g = graph
        self.linebuf = linebuf      # convolutions keep only KH_eff input rows instead of the whole frame
        self.T = graph.tensors
        self.alias = {}             # tensor id -> tensor id it is identical to (reshape etc.)
        self.nodes = []
        self.lut_eval = lut_eval    # callable(op) -> 256-entry int8 table from the TFLite reference kernel

    def src(self, t):
        while t in self.alias:
            t = self.alias[t]
        return t

    def act_inputs(self, op):
        return [self.src(i) for i in op.inputs if i >= 0 and self.T[i].data is None
                and self.T[i].dtype not in (np.int32, np.int64)]

    def float_chain(self, op):
        """DEQUANTIZE(int8) -> elementwise float ops (other operands constant) -> QUANTIZE(int8): returns the
        op list if `op` starts such a chain, else None. The chain is an int8 -> int8 function (one LUT)."""
        T = self.T
        if op.name != "DEQUANTIZE" or T[op.inputs[0]].dtype is not np.int8:
            return None
        chain, cur = [op], op
        while True:
            cons = self.g.consumers(cur.outputs[0])
            if len(cons) != 1 or cur.outputs[0] in self.g.outputs:
                return None
            nxt = cons[0]
            if nxt.name == "QUANTIZE" and T[nxt.outputs[0]].dtype is np.int8:
                return chain + [nxt]
            dyn = [i for i in nxt.inputs if i >= 0 and T[i].data is None]
            if nxt.name not in FLOAT_UNARY or len(dyn) != 1 or T[nxt.outputs[0]].shape != T[cur.outputs[0]].shape:
                return None
            for i in nxt.inputs:                 # constant operands must be scalars (pure elementwise map)
                if i >= 0 and T[i].data is not None and T[i].data.size != 1:
                    return None
            chain.append(nxt)
            cur = nxt

    def run(self):
        skip = set()
        for op in self.g.ops:
            if op.idx in skip:
                continue
            chain = self.float_chain(op)
            if chain is not None:
                skip.update(o.idx for o in chain)
                self.op_lut(chain)
                continue
            fn = getattr(self, "op_" + op.name.lower(), None)
            if all(self.T[o].dtype in (np.int32, np.int64) for o in op.outputs) and op.name in SHAPE_OPS:
                continue                       # shape arithmetic: static shapes are known at compile time
            if op.name in IDENTITY_OPS:
                self.alias[op.outputs[0]] = self.act_inputs(op)[0]
                continue
            if op.name in LUT_OPS:
                fn = self.op_lut
            if fn is None:
                raise LoweringError(f"op {op.idx} {op.name} has no hardware kernel yet (see LAYERS.md)")
            fn(op)
        return self.nodes

    def add(self, op, kernel, inputs, generics, mems=None, fn=None, lanes=1, join=None):
        n = Node(f"n{len(self.nodes)}_{kernel}", kernel, inputs, op.outputs[0], generics, mems, fn, op, lanes, join)
        self.nodes.append(n)
        return n

    def check_int8(self, *ts):
        for t in ts:
            if self.T[t].dtype is not np.int8:
                raise LoweringError(f"tensor {self.T[t]} is not int8 (only int8 activations supported)")

    # ---- convolutions / fully connected (one engine: tfb_conv2d)
    def _conv(self, op, x, w_t, b_t, out_t, KH, KW, CO, groups, stride, dil, pad_type, fa, wrom, fn_kind, cm=1):
        _, H, W, CI = nhwc(self.T[x].shape)
        py, OH = padding(H, KH, stride[0], dil[0], pad_type)
        px, OW = padding(W, KW, stride[1], dil[1], pad_type)
        o = self.T[out_t]
        assert nhwc(o.shape)[1:] == (OH, OW, CO), (o.shape, OH, OW, CO)
        m, s = per_channel_q(self.T[x], w_t, o, CO)
        bias = b_t.data.astype(np.int64) if b_t is not None else np.zeros(CO, np.int64)
        lo, hi = act_range(fa, o.s, o.z)
        io, oo = -self.T[x].z, o.z
        gen = dict(H=H, W=W, CI=CI, CO=CO, KH=KH, KW=KW, SY=stride[0], SX=stride[1], PY=py, PX=px,
                   DY=dil[0], DX=dil[1], GROUPS=groups, OH=OH, OW=OW, IN_OFF=io, FILT_OFF=0, OUT_OFF=oo,
                   ACT_MIN=lo, ACT_MAX=hi)
        if self.linebuf and (KH - 1) * dil[0] + 1 < H:
            gen["LINEBUF"] = 1
        mems = {"W_FILE": (np.ravel(wrom), 8), "B_FILE": (bias, 32), "M_FILE": (m, 32), "S_FILE": (s, 32)}
        wd = w_t.data

        def fn(xv):
            xv = xv.reshape(1, H, W, CI)
            if fn_kind == "dw":
                return G.depthwise_conv_s8(xv, wd, bias, io, oo, m, s, cm, stride, (py, px), dil, (lo, hi), (OH, OW))
            return G.conv_s8(xv, wd, bias, io, oo, m, s, stride, (py, px), dil, (lo, hi), (OH, OW))
        self.add(op, "conv2d", [x], gen, mems, fn)

    def op_conv_2d(self, op):
        x = self.act_inputs(op)[0]
        w_t = self.T[op.inputs[1]]
        b_t = self.T[op.inputs[2]] if len(op.inputs) > 2 and op.inputs[2] >= 0 else None
        self.check_int8(x, op.outputs[0])
        CO, KH, KW, CG = w_t.shape
        groups = nhwc(self.T[x].shape)[3] // CG
        o = op.opt
        self._conv(op, x, w_t, b_t, op.outputs[0], KH, KW, CO, groups, (o.strideH, o.strideW),
                   (o.dilationHFactor, o.dilationWFactor), o.padding, o.fusedActivationFunction, w_t.data, "conv")

    def op_depthwise_conv_2d(self, op):
        x = self.act_inputs(op)[0]
        w_t = self.T[op.inputs[1]]
        b_t = self.T[op.inputs[2]] if len(op.inputs) > 2 and op.inputs[2] >= 0 else None
        self.check_int8(x, op.outputs[0])
        _, KH, KW, CO = w_t.shape
        CI = nhwc(self.T[x].shape)[3]
        o = op.opt
        wrom = w_t.data[0].transpose(2, 0, 1)[..., None]           # [CO][KH][KW][1]
        self._conv(op, x, w_t, b_t, op.outputs[0], KH, KW, CO, CI, (o.strideH, o.strideW),
                   (o.dilationHFactor, o.dilationWFactor), o.padding, o.fusedActivationFunction, wrom, "dw",
                   cm=CO // CI)

    def op_fully_connected(self, op):
        x = self.act_inputs(op)[0]
        w_t = self.T[op.inputs[1]]
        b_t = self.T[op.inputs[2]] if len(op.inputs) > 2 and op.inputs[2] >= 0 else None
        self.check_int8(x, op.outputs[0])
        CO, K = w_t.shape
        if int(np.prod(self.T[x].shape)) != K:
            raise LoweringError(f"FULLY_CONNECTED op {op.idx}: batch > 1 not supported")
        out = self.T[op.outputs[0]]
        m, s = per_channel_q(self.T[x], w_t, out, CO)
        bias = b_t.data.astype(np.int64) if b_t is not None else np.zeros(CO, np.int64)
        lo, hi = act_range(op.opt.fusedActivationFunction, out.s, out.z)
        io, fo, oo = -self.T[x].z, -int(w_t.zp[0]) if w_t.zp is not None else 0, out.z
        gen = dict(H=1, W=1, CI=K, CO=CO, KH=1, KW=1, SY=1, SX=1, PY=0, PX=0, DY=1, DX=1, GROUPS=1, OH=1, OW=1,
                   IN_OFF=io, FILT_OFF=fo, OUT_OFF=oo, ACT_MIN=lo, ACT_MAX=hi)
        mems = {"W_FILE": (np.ravel(w_t.data), 8), "B_FILE": (bias, 32), "M_FILE": (m, 32), "S_FILE": (s, 32)}
        wd = w_t.data
        self.add(op, "conv2d", [x], gen, mems,
                 lambda xv: G.fully_connected_s8(xv.reshape(1, -1), wd, bias, io, fo, oo, m, s, (lo, hi)))

    def op_transpose_conv(self, op):
        x = self.src(op.inputs[2])
        w_t = self.T[op.inputs[1]]
        b_t = self.T[op.inputs[3]] if len(op.inputs) > 3 and op.inputs[3] >= 0 else None
        out = self.T[op.outputs[0]]
        self.check_int8(x, op.outputs[0])
        CO, KH, KW, CI = w_t.shape
        _, H, W, _ = nhwc(self.T[x].shape)
        _, OH, OW, _ = nhwc(out.shape)
        o = op.opt
        py, _ = padding(OH, KH, o.strideH, 1, o.padding)
        px, _ = padding(OW, KW, o.strideW, 1, o.padding)
        m, s = per_channel_q(self.T[x], w_t, out, CO)
        bias = b_t.data.astype(np.int64) if b_t is not None else np.zeros(CO, np.int64)
        fa = getattr(o, "fusedActivationFunction", 0)
        lo, hi = act_range(fa, out.s, out.z)
        io, oo = -self.T[x].z, out.z
        gen = dict(H=H, W=W, CI=CI, CO=CO, KH=KH, KW=KW, SY=o.strideH, SX=o.strideW, PY=py, PX=px, OH=OH, OW=OW,
                   IN_OFF=io, OUT_OFF=oo, ACT_MIN=lo, ACT_MAX=hi)
        mems = {"W_FILE": (np.ravel(w_t.data), 8), "B_FILE": (bias, 32), "M_FILE": (m, 32), "S_FILE": (s, 32)}
        wd = w_t.data
        self.add(op, "tconv2d", [x], gen, mems, lambda xv: G.transpose_conv_s8(
            xv.reshape(1, H, W, CI), wd, bias, io, oo, m, s, (OH, OW), (o.strideH, o.strideW), (py, px), (lo, hi)))

    # ---- pooling
    def _pool(self, op, mode):
        x = self.act_inputs(op)[0]
        out = self.T[op.outputs[0]]
        self.check_int8(x, op.outputs[0])
        _, H, W, C = nhwc(self.T[x].shape)
        o = op.opt
        py, OH = padding(H, o.filterHeight, o.strideH, 1, o.padding)
        px, OW = padding(W, o.filterWidth, o.strideW, 1, o.padding)
        lo, hi = act_range(o.fusedActivationFunction, out.s, out.z)
        gen = dict(MODE=mode, H=H, W=W, C=C, KH=o.filterHeight, KW=o.filterWidth, SY=o.strideH, SX=o.strideW,
                   PY=py, PX=px, OH=OH, OW=OW, ACT_MIN=lo, ACT_MAX=hi)
        f = G.avgpool_s8 if mode else G.max_pool_s8
        self.add(op, "pool2d", [x], gen, None, lambda xv: f(
            xv.reshape(1, H, W, C), (o.filterHeight, o.filterWidth), (o.strideH, o.strideW), (py, px), (OH, OW),
            (lo, hi)))

    def op_max_pool_2d(self, op):
        self._pool(op, 0)

    def op_average_pool_2d(self, op):
        self._pool(op, 1)

    # ---- elementwise binary (two activation inputs of the same shape)
    def _binary_inputs(self, op):
        ins = [self.src(i) for i in op.inputs]
        if any(self.T[i].data is not None for i in op.inputs):
            raise LoweringError(f"op {op.idx} {op.name}: constant operands not supported yet")
        if self.T[op.inputs[0]].shape != self.T[op.inputs[1]].shape:
            raise LoweringError(f"op {op.idx} {op.name}: broadcasting not supported yet")
        self.check_int8(*ins, op.outputs[0])
        return ins

    def op_add(self, op):
        a, b = self._binary_inputs(op)
        ta, tb, to = self.T[op.inputs[0]], self.T[op.inputs[1]], self.T[op.outputs[0]]
        ls = 20
        twice = 2 * float(max(ta.s, tb.s))
        am, ash = quantize_multiplier(float(ta.s) / twice)
        bm, bsh = quantize_multiplier(float(tb.s) / twice)
        om, osh = quantize_multiplier(twice / ((1 << ls) * float(to.s)))
        lo, hi = act_range(op.opt.fusedActivationFunction, to.s, to.z)
        gen = dict(A_OFF=-ta.z, A_MULT=am, A_SHIFT=ash, B_OFF=-tb.z, B_MULT=bm, B_SHIFT=bsh, LEFT_SHIFT=ls,
                   OUT_OFF=to.z, OUT_MULT=om, OUT_SHIFT=osh, ACT_MIN=lo, ACT_MAX=hi)
        self.add(op, "add", [a, b], gen, None, lambda xa, xb: G.elementwise_add_s8(
            xa, xb, -ta.z, am, ash, -tb.z, bm, bsh, ls, to.z, om, osh, (lo, hi)), lanes=2, join="zip")

    def op_mul(self, op):
        a, b = self._binary_inputs(op)
        ta, tb, to = self.T[op.inputs[0]], self.T[op.inputs[1]], self.T[op.outputs[0]]
        om, osh = quantize_multiplier(float(ta.s) * float(tb.s) / float(to.s))
        lo, hi = act_range(op.opt.fusedActivationFunction, to.s, to.z)
        gen = dict(A_OFF=-ta.z, B_OFF=-tb.z, OUT_OFF=to.z, OUT_MULT=om, OUT_SHIFT=osh, ACT_MIN=lo, ACT_MAX=hi)
        self.add(op, "mul", [a, b], gen, None, lambda xa, xb: G.elementwise_mul_s8(
            xa, xb, -ta.z, -tb.z, to.z, om, osh, (lo, hi)), lanes=2, join="zip")

    def _minmax(self, op, mode):
        a, b = self._binary_inputs(op)
        ta, tb, to = self.T[op.inputs[0]], self.T[op.inputs[1]], self.T[op.outputs[0]]
        if not (ta.s == tb.s == to.s and ta.z == tb.z == to.z):
            raise LoweringError(f"op {op.idx} {op.name}: inputs/output with different quantisation")
        f = G.maximum_s8 if mode == 0 else G.minimum_s8
        self.add(op, "minmax", [a, b], dict(MODE=mode), None, lambda xa, xb: f(xa, xb), lanes=2, join="zip")

    def op_maximum(self, op):
        self._minmax(op, 0)

    def op_minimum(self, op):
        self._minmax(op, 1)

    # ---- softmax
    def op_softmax(self, op):
        x = self.act_inputs(op)[0]
        self.check_int8(x, op.outputs[0])
        tin = self.T[x]
        beta = float(op.opt.beta)
        real = min(beta * float(tin.s) * (1 << (31 - 5)), (1 << 31) - 1.0)
        mult, shift = quantize_multiplier(real)
        diff_min = -int(math.floor(((1 << 5) - 1) * (1 << (31 - 5)) / (1 << shift)))
        row = tin.shape[-1]
        self.add(op, "softmax", [x], dict(ROW=row, MULT=mult, SHIFT=shift, DIFF_MIN=diff_min), None,
                 lambda xv: G.softmax_s8(xv.reshape(-1, row), mult, shift, diff_min))

    # ---- data movement
    def op_pad(self, op):
        x = self.act_inputs(op)[0]
        self.check_int8(x, op.outputs[0])
        pads = self.T[op.inputs[1]].data.reshape(-1, 2)
        pads = np.concatenate([np.zeros((4 - len(pads), 2), np.int64), pads])
        val = int(self.T[op.inputs[2]].data.ravel()[0]) if op.name == "PADV2" and len(op.inputs) > 2 \
            else self.T[op.outputs[0]].z
        D = nhwc(self.T[x].shape)
        gen = dict(D0=D[0], D1=D[1], D2=D[2], D3=D[3], PRE0=int(pads[0, 0]), PRE1=int(pads[1, 0]),
                   PRE2=int(pads[2, 0]), PRE3=int(pads[3, 0]), POST0=int(pads[0, 1]), POST1=int(pads[1, 1]),
                   POST2=int(pads[2, 1]), POST3=int(pads[3, 1]), PAD_VAL=val)
        self.add(op, "pad", [x], gen, None,
                 lambda xv: G.pad_s8(xv.reshape(D), pads[:, 0], pads[:, 1], val))

    op_padv2 = op_pad

    def op_transpose(self, op):
        x = self.act_inputs(op)[0]
        perm = [int(p) for p in self.T[op.inputs[1]].data.ravel()]
        k = 4 - len(perm)
        perm = list(range(k)) + [p + k for p in perm]
        D = nhwc(self.T[x].shape)
        gen = dict(D0=D[0], D1=D[1], D2=D[2], D3=D[3], P0=perm[0], P1=perm[1], P2=perm[2], P3=perm[3])
        self.add(op, "transpose", [x], gen, None, lambda xv: G.transpose_s8(xv.reshape(D), perm))

    def op_concatenation(self, op):
        ins = [self.src(i) for i in op.inputs]
        if len(ins) != 2:
            raise LoweringError(f"op {op.idx} CONCATENATION with {len(ins)} inputs: only 2 supported yet")
        if any(self.T[i].data is not None for i in op.inputs):
            raise LoweringError(f"op {op.idx} CONCATENATION with a constant input not supported yet")
        ta, tb, to = self.T[op.inputs[0]], self.T[op.inputs[1]], self.T[op.outputs[0]]
        if not (ta.s == tb.s == to.s and ta.z == tb.z == to.z):
            raise LoweringError(f"op {op.idx} CONCATENATION with requantisation not supported yet")
        rank = len(ta.shape)
        axis = op.opt.axis % rank + (4 - rank)
        A, B = nhwc(ta.shape), nhwc(tb.shape)
        gen = dict(A0=A[0], A1=A[1], A2=A[2], A3=A[3], B_AX=B[axis], AXIS=axis)
        self.add(op, "concat", ins, gen, None,
                 lambda xa, xb: G.concatenation_s8([xa.reshape(A), xb.reshape(B)], axis), join="cat")

    # ---- reductions
    def op_mean(self, op):
        x = self.act_inputs(op)[0]
        self.check_int8(x, op.outputs[0])
        axes = sorted(int(a) % len(self.T[x].shape) for a in self.T[op.inputs[1]].data.ravel())
        D = nhwc(self.T[x].shape)
        axes4 = [a + 4 - len(self.T[x].shape) for a in axes]
        if axes4 != [1, 2]:
            raise LoweringError(f"op {op.idx} MEAN over axes {axes}: only spatial (global average) supported yet")
        ti, to = self.T[x], self.T[op.outputs[0]]
        m, s = quantize_multiplier(float(ti.s) / float(to.s))
        n = D[1] * D[2]
        m2, s2 = TM.mean_params(m, s, n)
        gen = dict(H=D[1], W=D[2], C=D[3], IN_ZP=ti.z, OUT_ZP=to.z, MULT=m2, SHIFT=s2)
        self.add(op, "mean", [x], gen, None,
                 lambda xv: TM.mean_s8(xv.reshape(D), (1, 2), ti.z, to.z, m, s, keep_dims=False))

    # ---- any int8 -> int8 unary op: lookup table from the TFLite reference kernel
    def op_lut(self, op):
        """op: one int8 unary op, or a DEQUANTIZE ... QUANTIZE chain (list)."""
        first, last = (op[0], op[-1]) if isinstance(op, list) else (op, op)
        x = self.act_inputs(first)[0]
        self.check_int8(x, last.outputs[0])
        if self.lut_eval is None:
            raise LoweringError("LUT ops need the reference runtime (lut_eval)")
        lut = np.asarray(self.lut_eval(op), dtype=np.int64)
        assert lut.shape == (256,)
        n = self.add(last, "lut", [x], {}, {"LUT_FILE": (lut, 8)}, lambda xv: lut[np.asarray(xv, np.int64) + 128])
        if isinstance(op, list):
            n.chain = "+".join(o.name for o in op)
