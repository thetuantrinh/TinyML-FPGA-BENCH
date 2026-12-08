"""TFLite int8 reference harness (needs TensorFlow, see compiler/requirements.txt).

Builds a single-op (or small) int8 TFLite model from a TensorFlow function, runs it with the TFLite *reference*
kernels (OpResolverType.BUILTIN_REF, the kernels TFLite Micro ports) and exposes the quantisation parameters, so the
NumPy golden models in golden/tfb/ can be checked bit for bit against TFLite reference kernels.

    m = RefModel(lambda x: tf.nn.tanh(x), [(1, 64)], ranges=[(-4, 4)])
    print(m.ops())                       # e.g. ['TANH']
    y = m.run(x_int8)                    # int8 in -> int8 out
    m.in_q[0], m.out_q[0]                # (scale, zero_point)
"""
import numpy as np
import tensorflow as tf


class RefModel:
    def __init__(self, fn, shapes, ranges=None, n_rep=256, seed=0, dtypes=None, int8_io=True):
        """fn: function of float tensors; shapes: input shapes; ranges: (lo, hi) per input for calibration
        (the converter derives the input scales from them). dtypes: per-input tf dtype (default float32;
        int32 inputs, e.g. indices, are passed through unquantised)."""
        dtypes = dtypes or [tf.float32] * len(shapes)
        ranges = ranges or [(-1.0, 1.0)] * len(shapes)
        rng = np.random.default_rng(seed)

        class M(tf.Module):
            @tf.function(input_signature=[tf.TensorSpec(s, d) for s, d in zip(shapes, dtypes)])
            def f(self, *a):
                return fn(*a)

        mod = M()
        conv = tf.lite.TFLiteConverter.from_concrete_functions([mod.f.get_concrete_function()], mod)
        conv.optimizations = [tf.lite.Optimize.DEFAULT]

        def rep():
            for k in range(n_rep):
                out = []
                for s, d, (lo, hi) in zip(shapes, dtypes, ranges):
                    if d == tf.float32:
                        v = rng.uniform(lo, hi, s).astype(np.float32)
                        if k == 0:                       # make sure the calibrated range spans lo..hi
                            v.flat[0], v.flat[-1] = lo, hi
                    else:
                        v = rng.integers(int(lo), int(hi) + 1, s).astype(d.as_numpy_dtype)
                    out.append(v)
                yield out

        conv.representative_dataset = rep
        conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
        if int8_io:
            conv.inference_input_type = tf.int8
            conv.inference_output_type = tf.int8
        self.flatbuffer = conv.convert()
        self.interp = tf.lite.Interpreter(model_content=self.flatbuffer,
                                          experimental_op_resolver_type=tf.lite.experimental.OpResolverType.BUILTIN_REF)
        self.interp.allocate_tensors()
        self.inputs = self.interp.get_input_details()
        self.outputs = self.interp.get_output_details()
        # the signature may reorder inputs: sort by the name index the converter assigns (args_0, args_1, ...)
        self.inputs = sorted(self.inputs, key=lambda d: d["name"])
        self.in_q = [d["quantization"] for d in self.inputs]
        self.out_q = [d["quantization"] for d in self.outputs]

    def ops(self):
        return [o["op_name"] for o in self.interp._get_ops_details()]

    def tensors(self):
        """All tensors with name, shape, dtype, quantisation (scales, zero points) and constant data if any."""
        res = []
        for d in self.interp.get_tensor_details():
            try:
                data = self.interp.get_tensor(d["index"])
            except ValueError:
                data = None
            res.append(dict(name=d["name"], index=d["index"], shape=tuple(d["shape"]), dtype=d["dtype"],
                            q=d["quantization_parameters"], data=data))
        return res

    def run(self, *xs):
        for d, x in zip(self.inputs, xs):
            self.interp.set_tensor(d["index"], np.asarray(x, dtype=d["dtype"]).reshape(d["shape"]))
        self.interp.invoke()
        outs = [self.interp.get_tensor(d["index"]).copy() for d in self.outputs]
        return outs[0] if len(outs) == 1 else outs
