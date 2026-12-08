"""Reference evaluation with TensorFlow Lite Micro (the MCU runtime; pip package tflite-micro) and the
tensor-by-tensor check of the lowered graph. Using TFLM (not desktop TFLite) makes the FPGA design bit-exact with
what the same int8 model computes on a microcontroller (desktop TFLite differs for some ops, e.g. int8 MEAN)."""
import numpy as np
from tflite_micro.python.tflite_micro import runtime as R


def interpreter(buf, preserve=False):
    cfg = R.InterpreterConfig.kPreserveAllTensors if preserve else R.InterpreterConfig.kAllocationRecording
    return R.Interpreter.from_bytes(bytes(buf), intrepreter_config=cfg)


def lut_evaluator(graph):
    """op -> 256-entry table: the TFLM kernel of that single op evaluated on all int8 inputs."""
    def ev(op):
        it = interpreter(graph.single_op_model(op))
        d = it.get_input_details(0)
        shape = tuple(int(v) for v in d["shape"])
        n = int(np.prod(shape))
        vals = np.arange(-128, 128, dtype=np.int64)
        table = np.zeros(256, np.int64)
        for start in range(0, 256, n):          # fill the op's input tensor with consecutive int8 values
            chunk = vals[start:start + n]
            it.set_input(np.resize(chunk, n).astype(np.int8).reshape(shape), 0)
            it.invoke()
            y = np.asarray(it.get_output(0)).ravel()
            table[start:start + len(chunk)] = y[:len(chunk)]
        return table
    return ev


def run_reference(buf, xs, n_tensors=None):
    """Run the whole int8 model on int8 inputs; returns outputs and, per input, every tensor's value."""
    it = interpreter(buf, preserve=True)
    shape = tuple(int(v) for v in it.get_input_details(0)["shape"])
    outs, inters = [], []
    for x in xs:
        it.set_input(np.asarray(x, np.int8).reshape(shape), 0)
        it.invoke()
        outs.append(np.asarray(it.get_output(0)).copy())
        tens = {}
        for i in range(n_tensors or 0):
            try:
                t = it.GetTensor(i, 0)
                tens[i] = np.asarray(t["tensor_data"]).copy()
            except Exception:
                pass
        inters.append(tens)
    return outs, inters


def run_golden(nodes, src, in_t, x):
    """Execute the lowered graph with the golden NumPy kernels."""
    vals = {in_t: np.asarray(x, np.int64)}
    for n in nodes:
        vals[n.out] = np.asarray(n.fn(*[vals[src(t)] for t in n.inputs]), np.int64)
    return vals


def check(graph, nodes, src, xs):
    """Compare every node output of the golden execution with TFLM. Returns a list of mismatches."""
    in_t = src(graph.inputs[0])
    outs, inters = run_reference(graph.flatbuffer, xs, len(graph.tensors))
    bad = []
    out_t = src(graph.outputs[0])
    for x, ref, y in zip(xs, inters, outs):
        vals = run_golden(nodes, src, in_t, x)
        if not np.array_equal(vals[out_t].ravel(), np.asarray(y, np.int64).ravel()):
            bad.append(("OUTPUT", "model output", "mismatch"))
        for n in nodes:
            r = ref.get(n.out)
            if r is None or r.size != vals[n.out].size:
                continue
            g, r = vals[n.out].ravel(), r.ravel().astype(np.int64)
            if not np.array_equal(g, r):
                bad.append((n.name, n.op.name, int(np.abs(g - r).max())))
    return bad
