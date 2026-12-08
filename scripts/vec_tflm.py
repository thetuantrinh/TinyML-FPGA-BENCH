"""Vector generators for TFLM kernels beyond CMSIS-NN (golden: golden/tfb/tflm.py)."""
import numpy as np
from vec_cmsis import gen, G
from tfb import tflm as TM


@gen("mean")
def gen_mean(rng, Test):
    for k, (H, W, C, si, so) in enumerate([(4, 4, 3, 0.05, 0.02), (8, 8, 4, 0.1, 0.1), (1, 5, 2, 0.02, 0.03),
                                            (7, 3, 1, 0.5, 0.01), (2, 2, 16, 0.01, 0.2)]):
        izp, ozp = int(rng.integers(-128, 128)), int(rng.integers(-50, 50))
        m, s = G.quantize_multiplier(si / so)
        m2, s2 = TM.mean_params(m, s, H * W)
        t = Test(f"mean_{k}", H=H, W=W, C=C, IN_ZP=izp, OUT_ZP=ozp, MULT=m2, SHIFT=s2)
        for f in range(3):
            x = rng.integers(-128, 128, (1, H, W, C)) if f < 2 else np.full((1, H, W, C), 127 if k % 2 else -128)
            y = TM.mean_s8(x, (1, 2), izp, ozp, m, s, keep_dims=False)
            t.inp += [[v] for v in x.ravel()]
            t.exp += [[v] for v in y.ravel()]
        t.write()
