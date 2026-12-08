"""On-device learning: exponential-moving-average prototype classifier (multiplier- and divider-free NCM).

State: one prototype P[c] (D values, fixed point with F fractional bits, P_BITS wide) and a valid flag per class.
    learn(x, c): if not valid[c]: P[c] = x << F; valid[c] = 1
                 else:            P[c] += ((x << F) - P[c]) >>> K        (arithmetic shift = floor)
    infer(x):    dist[c] = sum_i |(x_i << F) - P[c][i]| over valid classes;
                 class = first argmin (lowest index on ties); no valid class -> class 0, dist = all ones.
"""
import numpy as np


class EmaPrototypeClassifier:
    def __init__(self, n_classes, dim, k=3, f=4, p_bits=16, d_bits=24):
        self.C, self.D, self.K, self.F, self.PB, self.DB = n_classes, dim, k, f, p_bits, d_bits
        self.P = np.zeros((n_classes, dim), np.int64)
        self.valid = np.zeros(n_classes, bool)

    def learn(self, x, c):
        xf = np.asarray(x, np.int64) << self.F
        if not self.valid[c]:
            self.P[c] = xf
            self.valid[c] = True
        else:
            self.P[c] = self.P[c] + ((xf - self.P[c]) >> self.K)
        assert np.abs(self.P[c]).max() < (1 << (self.PB - 1))
        return c, 0

    def infer(self, x):
        xf = np.asarray(x, np.int64) << self.F
        best, bd = 0, (1 << self.DB) - 1
        for c in range(self.C):
            if not self.valid[c]:
                continue
            d = int(np.abs(xf - self.P[c]).sum())
            assert d < (1 << self.DB) - 1
            if d < bd:
                best, bd = c, d
        return best, bd
