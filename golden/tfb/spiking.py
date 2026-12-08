"""Spiking kernels: delta encoder and LIF layer (shift leak, reset by subtraction).

delta_encoder: per channel c, reference r_c = x[0][c] at the frame start;
    d = x[t][c] - r_c; up = d >= TH; dn = d <= -TH; r_c += TH*(up - dn).
    Output bit 2c = up, bit 2c+1 = dn.
lif_layer: per neuron, V = V - (V >>> K) + I; s = V >= TH; V -= TH where s. V = 0 at the frame start.
"""
import numpy as np


def delta_encoder(x, th):
    """x (W, NC) int -> spikes (W, 2*NC) {0,1}."""
    x = np.asarray(x, np.int64)
    W, NC = x.shape
    ref = x[0].copy()
    s = np.zeros((W, 2 * NC), np.int64)
    for t in range(W):
        d = x[t] - ref
        up, dn = (d >= th).astype(np.int64), (d <= -th).astype(np.int64)
        ref += th * (up - dn)
        s[t, 0::2], s[t, 1::2] = up, dn
    return s


def lif_layer(I, k, th, v_bits=16):
    """I (W, H) int currents -> spikes (W, H), membrane trace (W, H). Asserts the v_bits range."""
    I = np.asarray(I, np.int64)
    W, H = I.shape
    V = np.zeros(H, np.int64)
    S, Vt = np.zeros((W, H), np.int64), np.zeros((W, H), np.int64)
    for t in range(W):
        V = V - (V >> k) + I[t]
        assert np.abs(V).max(initial=0) < (1 << (v_bits - 1)), "membrane overflow"
        s = (V >= th).astype(np.int64)
        V = V - th * s
        S[t], Vt[t] = s, V
    return S, Vt
