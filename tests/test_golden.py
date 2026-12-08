"""Unit tests for the integer golden models in golden/tfb/."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "golden") not in sys.path:
    sys.path.insert(0, str(ROOT / "golden"))

import tfb  # noqa: E402
from tfb import cmsis as C  # noqa: E402
from tfb import tflm as TM  # noqa: E402


class TestGoldenQuantAndDense(unittest.TestCase):
    def test_requant_shift_zero_and_clamp(self) -> None:
        acc = np.array([-(1 << 31), -200, -1, 0, 1, 200, (1 << 31) - 1], dtype=np.int64)
        y = tfb.requant(acc, M=1, S=0, zp=0, lo=-128, hi=127)
        np.testing.assert_array_equal(y, np.array([-128, -128, -1, 0, 1, 127, 127]))

    def test_requant_rounding_half_up(self) -> None:
        # (acc * 1 + 2^(S-1)) >> S for S=1 -> (acc + 1) >> 1
        acc = np.array([-3, -2, -1, 0, 1, 2, 3], dtype=np.int64)
        y = tfb.requant(acc, M=1, S=1, zp=0, lo=-128, hi=127)
        np.testing.assert_array_equal(y, np.array([-1, -1, 0, 0, 1, 1, 2]))

    def test_dense_saturation_and_relu(self) -> None:
        x = np.array([-128, -128, -128], dtype=np.int64)
        W = np.array([[-128, -128, -128], [127, 127, 127]], dtype=np.int64)
        b = np.array([0, 0], dtype=np.int64)
        y, acc = tfb.dense(x, W, b, M=1, S=10, zp=0, lo=0, hi=127)
        self.assertEqual(acc[0], 3 * 128 * 128)
        self.assertGreater(y[0], 0)
        self.assertEqual(y[1], 0)


class TestGoldenSpikingAndLearning(unittest.TestCase):
    def test_delta_encoder_constant_and_steps(self) -> None:
        x = np.array([[10, -5], [10, -5], [18, -13], [10, -5]], dtype=np.int64)
        s = tfb.delta_encoder(x, th=8)
        # t=0: ref=x[0], no spikes; t=1: no spikes; t=2: ch0 up (+8), ch1 dn (-8); t=3: ch0 dn, ch1 up
        expected = np.array([
            [0, 0, 0, 0],
            [0, 0, 0, 0],
            [1, 0, 0, 1],
            [0, 1, 1, 0],
        ])
        np.testing.assert_array_equal(s, expected)

    def test_lif_layer_spike_and_reset_by_subtraction(self) -> None:
        currents = np.array([[10], [10], [10]], dtype=np.int64)
        spikes, v_trace = tfb.lif_layer(currents, k=2, th=15, v_bits=16)
        # t=0: V=10 (<15), s=0
        # t=1: V=10 - (10>>2) + 10 = 18 (>=15), s=1, V=3
        # t=2: V=3 - (3>>2) + 10 = 13 (<15), s=0
        np.testing.assert_array_equal(spikes.ravel(), np.array([0, 1, 0]))
        np.testing.assert_array_equal(v_trace.ravel(), np.array([10, 3, 13]))

    def test_ncm_learn_and_infer_consistency(self) -> None:
        clf = tfb.EmaPrototypeClassifier(n_classes=3, dim=4, k=2, f=4)
        # Before any learning: class 0, max distance
        cls0, dist0 = clf.infer(np.array([10, 20, 30, 40]))
        self.assertEqual(cls0, 0)
        self.assertEqual(dist0, (1 << 24) - 1)

        p0 = np.array([50, 50, 50, 50])
        p1 = np.array([-50, -50, -50, -50])
        clf.learn(p0, 0)
        clf.learn(p1, 1)
        c_pred, d_pred = clf.infer(np.array([48, 52, 49, 51]))
        self.assertEqual(c_pred, 0)
        self.assertLess(d_pred, 1000)
        c_pred2, _ = clf.infer(np.array([-49, -51, -50, -50]))
        self.assertEqual(c_pred2, 1)


class TestGoldenCmsisAndTflm(unittest.TestCase):
    def test_srdhm_min_min_saturation(self) -> None:
        self.assertEqual(int(C.doubling_high_mult(C.I32_MIN, C.I32_MIN)), C.I32_MAX)

    def test_quantize_multiplier_roundtrip(self) -> None:
        for val in (1e-4, 0.01, 0.25, 0.5, 0.99, 1.0, 2.5):
            m, s = C.quantize_multiplier(val)
            approx = m * (2.0 ** (s - 31))
            self.assertAlmostEqual(approx, val, delta=val * 1e-6)

    def test_depthwise_matches_grouped_conv(self) -> None:
        rng = np.random.default_rng(42)
        x = rng.integers(-128, 128, (1, 5, 5, 3))
        w_dw = rng.integers(-127, 128, (1, 3, 3, 6))
        w_grp = w_dw[0].transpose(2, 0, 1)[..., None]
        b = rng.integers(-1000, 1000, 6)
        m = np.full(6, 1 << 30, dtype=np.int64)
        s = np.full(6, -10, dtype=np.int64)
        y_dw = C.depthwise_conv_s8(x, w_dw, b, 12, -5, m, s, ch_mult=2, stride=(1, 1), pad=(1, 1))
        y_conv = C.conv_s8(x, w_grp, b, 12, -5, m, s, stride=(1, 1), pad=(1, 1))
        np.testing.assert_array_equal(y_dw, y_conv)

    def test_softmax_monotonicity(self) -> None:
        x = np.array([[-50, -10, 0, 20, 60]], dtype=np.int64)
        m, sh = C.quantize_multiplier(0.05 * (1 << 26))
        y = C.softmax_s8(x, m, max(sh, 0), -128)
        self.assertEqual(y.shape, x.shape)
        self.assertTrue(np.all(np.diff(y[0]) >= 0))
        self.assertEqual(int(np.argmax(y[0])), 4)

    def test_tflm_mean_constant_tensor(self) -> None:
        x = np.full((1, 4, 4, 3), 25, dtype=np.int64)
        m, s = C.quantize_multiplier(1.0)
        y = TM.mean_s8(x, (1, 2), in_zp=5, out_zp=5, m=m, s=s, keep_dims=False)
        np.testing.assert_array_equal(y, np.full((1, 3), 25))


if __name__ == "__main__":
    unittest.main()
