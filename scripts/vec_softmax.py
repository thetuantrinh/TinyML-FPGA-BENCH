"""Vector generator of the int8 softmax kernel (golden: golden/tfb/cmsis.py softmax_s8 = arm_softmax_s8)."""
import numpy as np
from vec_cmsis import gen, G


def softmax_params(beta_scale):
    """TFLite PreprocessSoftmaxScaling + CalculateInputRadius (5 integer bits), as in scripts/xcheck_cmsis.py."""
    m, sh = G.quantize_multiplier(min(beta_scale * (1 << (31 - 5)), (1 << 31) - 1))
    sh = max(sh, 0)
    radius = int(((1 << 5) - 1) * (1 << (31 - 5)) / (1 << sh)) if sh < 31 else 0
    return int(m), int(sh), -radius


def rows_for(rng, n, nrows):
    """Mixed row distributions: uniform, narrow/wide normal, all equal, extremes, one peak over a floor."""
    out = []
    for r in range(nrows):
        kind = r % 6
        if kind == 0:
            row = rng.integers(-128, 128, n)
        elif kind == 1:
            row = np.clip(np.round(rng.normal(rng.integers(-100, 100), rng.uniform(1, 6), n)), -128, 127)
        elif kind == 2:
            row = np.full(n, int(rng.integers(-128, 128)))
        elif kind == 3:
            row = rng.choice([-128, 127, -127, 126, 0], n)
        elif kind == 4:
            row = np.clip(np.round(rng.normal(0, 40, n)), -128, 127)
        else:
            row = rng.integers(-128, -100, n)
            row[rng.integers(0, n)] = int(rng.integers(-20, 128))
        out.append(np.asarray(row, dtype=np.int64))
    return out


@gen("softmax")
def gen_softmax(rng, Test):
    # (ROW, beta * input_scale, rows)
    cases = [(10, 0.1, 24),          # moderate
             (1, 0.05, 8),           # single element: always 127
             (2, 0.3, 16),
             (12, 1.5, 20),          # sharp: most diffs below DIFF_MIN
             (35, 0.004, 12),        # flat
             (10, 0.02, 18),
             (12, 6.0, 18),          # very sharp, large shift
             (35, 0.25, 12),
             (7, 0.0005, 12),        # almost uniform
             (520, 0.001, 2)]        # sum of exps >= 2^28: bits_over_unit > 31, every output -128
    for k, (n, bs, nrows) in enumerate(cases):
        m, sh, dm = softmax_params(bs)
        t = Test(f"softmax_{k}", ROW=n, MULT=m, SHIFT=sh, DIFF_MIN=dm)
        t.note = f"row={n} beta*scale={bs}"
        rows = rows_for(rng, n, nrows)
        if n == 520:
            rows = [np.full(n, 5), np.r_[np.full(n - 1, 100), [101]]]
        ys = []
        for row in rows:
            y = G.softmax_s8(row, m, sh, dm)
            t.inp += [[v] for v in row]
            t.exp += [[v] for v in y]
            ys.append(y)
        ys = np.concatenate(ys)
        if n >= 2 and n != 520:
            assert len(np.unique(ys)) >= 4, (k, np.unique(ys))
        t.write()
