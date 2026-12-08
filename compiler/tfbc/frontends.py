"""Model frontends: bring any supported model file to a fully int8 TFLite flatbuffer.

    .tflite                     used as is if already int8 (float .tflite cannot be re-quantised: give the source)
    .keras, .h5, SavedModel dir tf.keras / TFLiteConverter with post-training int8 quantisation
    .onnx                       onnx2tf -> SavedModel -> int8 TFLite
    .pt, .pth (PyTorch)         TorchScript or pickled nn.Module (or state_dict + --model-class) -> ONNX -> ...

Calibration data (`calib`): NumPy array (N, ...) of representative inputs in the source framework's layout
(NCHW for PyTorch/ONNX image models, NHWC for Keras). Without it, uniform random data in `input_range` is used,
which gives a functional but poorly scaled model: always pass real data for accuracy.
"""
import importlib
import os
import subprocess
import sys
import tempfile

import numpy as np


class FrontendError(Exception):
    pass


def _rep_dataset(calib, shape, input_range, n=200, transpose=None):
    rng = np.random.default_rng(0)

    def gen():
        if calib is not None:
            for x in calib[:n]:
                x = np.asarray(x, np.float32)[None]
                if transpose is not None:
                    x = np.transpose(x, transpose)
                yield [x]
        else:
            lo, hi = input_range
            for _ in range(n):
                yield [rng.uniform(lo, hi, shape).astype(np.float32)]
    return gen


def _convert(converter, rep):
    import tensorflow as tf
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.representative_dataset = rep
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    converter.inference_input_type = tf.int8
    converter.inference_output_type = tf.int8
    return converter.convert()


def from_tflite(path, **_):
    buf = open(path, "rb").read()
    import tensorflow as tf
    it = tf.lite.Interpreter(model_content=buf)
    dts = {d["dtype"] for d in it.get_tensor_details() if d["dtype"] in (np.float32,)}
    ops = {o["op_name"] for o in it._get_ops_details()}
    if np.float32 in dts and not ({"QUANTIZE", "DEQUANTIZE"} & ops):
        raise FrontendError("float .tflite: re-quantisation needs the source model (.keras/.h5/.onnx/.pt)")
    return buf


def from_keras(path, calib=None, input_range=(-1.0, 1.0), **_):
    import tensorflow as tf
    if os.path.isdir(path):
        conv = tf.lite.TFLiteConverter.from_saved_model(path)
        shape = None
    else:
        K = tf.keras
        try:
            model = K.models.load_model(path, compile=False)
        except (TypeError, ValueError):
            import tf_keras as K                 # legacy Keras 2 files (e.g. MLPerf Tiny .h5) that Keras 3 rejects
            model = K.models.load_model(path, compile=False)
        shape = [1] + list(model.inputs[0].shape[1:])
        # fixed batch of 1: avoids dynamic-shape arithmetic (SHAPE/STRIDED_SLICE/PACK) around Flatten/Reshape
        inp = K.Input(shape[1:], batch_size=1)
        conv = tf.lite.TFLiteConverter.from_keras_model(K.Model(inp, model(inp)))
    if shape is None and calib is None:
        raise FrontendError("SavedModel without --calib: pass calibration data to fix the input shape")
    return _convert(conv, _rep_dataset(calib, shape, input_range))


def from_onnx(path, calib=None, input_range=(-1.0, 1.0), **_):
    """onnx2tf converts NCHW ONNX graphs to NHWC TensorFlow; calibration data is transposed accordingly."""
    try:
        import onnx
    except ImportError as e:
        raise FrontendError("pip install onnx onnx2tf onnx_graphsurgeon sng4onnx psutil") from e
    m = onnx.load(path)
    dims = [d.dim_value or 1 for d in m.graph.input[0].type.tensor_type.shape.dim]
    out = tempfile.mkdtemp(prefix="tfbc_onnx_")
    # classic TF backend: emits a SavedModel and handles grouped/depthwise convs
    r = subprocess.run([sys.executable, "-m", "onnx2tf", "-i", path, "-o", out, "-osd", "-tb", "tf_converter", "-n"],
                       capture_output=True, text=True)
    if r.returncode != 0 or not os.path.exists(os.path.join(out, "saved_model.pb")):
        r = subprocess.run([sys.executable, "-m", "onnx2tf", "-i", path, "-o", out, "-osd", "-fdosm", "-n"],
                           capture_output=True, text=True)
    if r.returncode != 0:
        raise FrontendError("onnx2tf failed:\n" + r.stdout[-2000:] + r.stderr[-2000:])
    import tensorflow as tf
    conv = tf.lite.TFLiteConverter.from_saved_model(out)
    nhwc = [dims[0]] + dims[2:] + [dims[1]] if len(dims) == 4 else dims
    tr = (0, 2, 3, 1) if len(dims) == 4 else None
    return _convert(conv, _rep_dataset(calib, nhwc, input_range, transpose=tr))


def from_torch(path, calib=None, input_range=(-1.0, 1.0), input_shape=None, model_class=None, **_):
    """TorchScript (.pt from torch.jit.save), a pickled nn.Module (torch.save(model)) or a state_dict with
    model_class='module.py:ClassName' (constructed without arguments). input_shape: e.g. (1, 3, 32, 32)."""
    try:
        import torch
    except ImportError as e:
        raise FrontendError("pip install torch (CPU build) to read .pt/.pth") from e
    user_cls = None
    if model_class is not None:                  # load the user's class (also needed to unpickle a module
        fpath, cls = model_class.split(":")      # saved from a script, which refers to __main__.<Class>)
        spec = importlib.util.spec_from_file_location("tfbc_user_model", fpath)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        user_cls = getattr(mod, cls)
        setattr(sys.modules["__main__"], cls, user_cls)
    try:
        model = torch.jit.load(path, map_location="cpu")
    except Exception:
        # NOTE: unpickling runs code from the file: only load models you trust.
        try:
            obj = torch.load(path, map_location="cpu", weights_only=False)
        except AttributeError as e:
            raise FrontendError(f"{e}: pass --model-class file.py:ClassName with the model's class") from e
        if isinstance(obj, torch.nn.Module):
            model = obj
        else:
            if user_cls is None:
                raise FrontendError("this file holds a state_dict: pass --model-class file.py:ClassName")
            model = user_cls()
            model.load_state_dict(obj.get("state_dict", obj) if isinstance(obj, dict) else obj)
    model.eval()
    if input_shape is None:
        if calib is None:
            raise FrontendError("PyTorch models need --input-shape (e.g. 1,3,32,32) or --calib data")
        input_shape = (1,) + tuple(np.asarray(calib).shape[1:])
    onnx_path = os.path.join(tempfile.mkdtemp(prefix="tfbc_torch_"), "model.onnx")
    torch.onnx.export(model, torch.zeros(input_shape), onnx_path, opset_version=17, dynamo=False,
                      input_names=["input"], output_names=["output"])
    return from_onnx(onnx_path, calib=calib, input_range=input_range)


def load_model(path, **kw):
    """Return (int8 TFLite flatbuffer, frontend name)."""
    p = path.rstrip("/")
    ext = os.path.splitext(p)[1].lower()
    if ext == ".tflite":
        return from_tflite(p, **kw), "tflite"
    if ext in (".keras", ".h5", ".hdf5") or os.path.isdir(p):
        return from_keras(p, **kw), "keras"
    if ext == ".onnx":
        return from_onnx(p, **kw), "onnx"
    if ext in (".pt", ".pth", ".ptl"):
        return from_torch(p, **kw), "torch"
    raise FrontendError(f"unknown model format '{ext}' (supported: .tflite .keras .h5 SavedModel .onnx .pt .pth)")
