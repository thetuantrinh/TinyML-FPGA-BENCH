"""Vector generators for the CMSIS-NN compatible kernels (golden: golden/tfb/cmsis.py). Used by gen_vectors.py."""
import numpy as np
from tfb import cmsis as G

GEN = {}


def gen(name):
    def deco(f):
        GEN[name] = f
        return f
    return deco


def rand_q(rng, n):
    ms = [G.quantize_multiplier(float(r)) for r in np.exp(rng.uniform(np.log(2e-4), np.log(0.05), n))]
    return np.array([m for m, _ in ms]), np.array([s for _, s in ms])


def q_for(rng, n, taps, in_off=0, filt_off=0, target=45.0):
    """Per-channel (mult, shift) giving outputs with std ~ target for random int8 data and `taps` products."""
    rms = np.sqrt(taps) * np.sqrt(74.0 ** 2 + in_off ** 2) * np.sqrt(74.0 ** 2 + filt_off ** 2)
    real = target / rms * np.exp(rng.uniform(-0.5, 0.5, n))
    ms = [G.quantize_multiplier(float(r)) for r in real]
    return np.array([m for m, _ in ms]), np.array([s for _, s in ms])


def calib(rng, acc, per_tensor=False, target=45.0):
    """Bias that centres each channel's accumulator (as TFLite folds zero-point terms into the bias) and
    (mult, shift) giving an output std ~ target. acc: (samples, channels) accumulators without bias."""
    mu, sd = acc.mean(0), acc.std(0) + 1.0
    b = np.round(-mu + rng.normal(0, 0.3, acc.shape[1]) * sd).astype(np.int64)
    if per_tensor:
        sd = np.full_like(sd, sd.mean())
    real = target / sd * (1 if per_tensor else np.exp(rng.uniform(-0.3, 0.3, acc.shape[1])))
    ms = [G.quantize_multiplier(float(r)) for r in real]
    return b, np.array([m for m, _ in ms]), np.array([s for _, s in ms])


def q_mems(t, w, b, m, s):
    t.mem("weights.mem", np.ravel(w), 8)
    t.mem("bias.mem", b, 32)
    t.mem("mult.mem", m, 32)
    t.mem("shift.mem", s, 32)


@gen("conv2d")
def gen_conv2d(rng, Test):
    # (name, H, W, CI, CO, KH, KW, stride, pad, dil, groups, mode)  mode: conv | dw | fc
    cases = [("conv3x3", 6, 5, 3, 4, 3, 3, (1, 1), (1, 1), (1, 1), 1, "conv"),
             ("conv_s2_dil", 7, 8, 2, 3, 2, 3, (2, 2), (1, 0), (2, 1), 1, "conv"),
             ("conv1d", 1, 20, 4, 5, 1, 5, (1, 2), (0, 2), (1, 1), 1, "conv"),
             ("pw1x1", 4, 4, 8, 6, 1, 1, (1, 1), (0, 0), (1, 1), 1, "conv"),
             ("grouped", 5, 5, 4, 6, 3, 3, (1, 1), (1, 1), (1, 1), 2, "conv"),
             ("dw_cm2", 6, 6, 3, 6, 3, 3, (2, 1), (1, 1), (1, 1), 3, "dw"),
             ("fc", 1, 1, 40, 7, 1, 1, (1, 1), (0, 0), (1, 1), 1, "fc")]
    # line-buffer mode (LINEBUF=1): same arithmetic, only KH_eff input rows buffered; includes rows that no output
    # needs (drained at the end of the frame), stride > kernel height, dilation, depthwise and 1x1
    lb = [("lb_conv3x3", 6, 5, 3, 4, 3, 3, (1, 1), (1, 1), (1, 1), 1, "conv"),
          ("lb_s2_dil", 7, 8, 2, 3, 2, 3, (2, 2), (1, 0), (2, 1), 1, "conv"),
          ("lb_drain", 7, 4, 2, 3, 2, 2, (2, 1), (0, 0), (1, 1), 1, "conv"),
          ("lb_stride_gt_k", 9, 3, 2, 2, 1, 1, (3, 1), (0, 0), (1, 1), 1, "conv"),
          ("lb_pw1x1", 4, 4, 8, 6, 1, 1, (1, 1), (0, 0), (1, 1), 1, "conv"),
          ("lb_dw_cm2", 6, 6, 3, 6, 3, 3, (2, 1), (1, 1), (1, 1), 3, "dw"),
          ("lb_kws_first", 12, 6, 1, 4, 10, 4, (2, 2), (4, 1), (1, 1), 1, "conv")]
    cases = cases + lb
    for k, (nm, H, W, CI, CO, KH, KW, st, pd, dl, gr, mode) in enumerate(cases):
        OH = (H + 2 * pd[0] - dl[0] * (KH - 1) - 1) // st[0] + 1
        OW = (W + 2 * pd[1] - dl[1] * (KW - 1) - 1) // st[1] + 1
        io, oo = int(rng.integers(-127, 129)), int(rng.integers(-40, 41))
        fo = int(rng.integers(-20, 21)) if mode == "fc" else 0
        lo, hi = (oo, 127) if k % 3 == 1 else (-128, 127)          # some cases with a fused ReLU
        if mode == "dw":
            wdw = rng.integers(-127, 128, (1, KH, KW, CO))
            wrom = wdw[0].transpose(2, 0, 1)[..., None]             # [CO][KH][KW][1]
        else:
            wrom = rng.integers(-127, 128, (CO, KH, KW, CI // gr))
        xs = [rng.integers(-128, 128, (1, H, W, CI)) for _ in range(2)]
        z = np.zeros(CO, np.int64)

        def run(x, b, m, s, acc=False):
            if mode == "dw":
                return G.depthwise_conv_s8(x, wdw, b, io, oo, m, s, CO // CI, st, pd, dl, (lo, hi), return_acc=acc)
            if mode == "fc":
                return G.fully_connected_s8(x.reshape(1, -1), wrom.reshape(CO, -1), b, io, fo, oo, m, s, (lo, hi),
                                            return_acc=acc)
            return G.conv_s8(x, wrom, b, io, oo, m, s, st, pd, dl, (lo, hi), return_acc=acc)
        b, m, s = calib(rng, np.concatenate([run(x, z, z, z, True).reshape(-1, CO) for x in xs]), mode == "fc")
        t = Test(f"conv2d_{k}", H=H, W=W, CI=CI, CO=CO, KH=KH, KW=KW, SY=st[0], SX=st[1], PY=pd[0], PX=pd[1],
                 DY=dl[0], DX=dl[1], GROUPS=gr, OH=OH, OW=OW, IN_OFF=io, FILT_OFF=fo, OUT_OFF=oo,
                 ACT_MIN=lo, ACT_MAX=hi, **({"LINEBUF": 1} if nm.startswith("lb_") else {}))
        t.note = nm
        q_mems(t, wrom, b, m, s)
        for x in xs:
            y = run(x, b, m, s)
            t.inp += [[v] for v in x.ravel()]
            t.exp += [[v] for v in y.ravel()]
        t.write()
