"""Read an int8 TFLite flatbuffer into a small graph IR (tensors + operators with builtin options)."""
import numpy as np
from tensorflow.lite.python import schema_py_generated as S
from tensorflow.lite.tools import flatbuffer_utils as fbu

OPNAME = {v: k for k, v in vars(S.BuiltinOperator).items() if not k.startswith("_")}
ACTNAME = {v: k for k, v in vars(S.ActivationFunctionType).items() if not k.startswith("_")}
NPTYPE = {S.TensorType.FLOAT32: np.float32, S.TensorType.INT32: np.int32, S.TensorType.UINT8: np.uint8,
          S.TensorType.INT64: np.int64, S.TensorType.INT8: np.int8, S.TensorType.INT16: np.int16,
          S.TensorType.BOOL: np.bool_}


class Tensor:
    def __init__(self, idx, t, buffers):
        self.idx = idx
        self.name = t.name.decode() if isinstance(t.name, bytes) else str(t.name)
        self.shape = tuple(int(d) for d in (t.shape if t.shape is not None else []))
        self.dtype = NPTYPE.get(t.type, None)
        q = t.quantization
        self.scale = np.asarray(q.scale, dtype=np.float32) if q is not None and q.scale is not None else None
        self.zp = np.asarray(q.zeroPoint, dtype=np.int64) if q is not None and q.zeroPoint is not None else None
        self.qdim = q.quantizedDimension if q is not None else 0
        buf = buffers[t.buffer].data if t.buffer < len(buffers) else None
        self.data = None
        if buf is not None and len(buf) and self.dtype is not None:
            self.data = np.frombuffer(np.asarray(buf, dtype=np.uint8).tobytes(), dtype=self.dtype).reshape(self.shape)

    @property
    def s(self):          # per-tensor scale (float32 as stored)
        return np.float32(self.scale[0])

    @property
    def z(self):
        return int(self.zp[0])

    def __repr__(self):
        return f"T{self.idx}({self.name}, {self.shape}, {getattr(self.dtype, '__name__', None)})"


class Op:
    def __init__(self, idx, o, opcodes):
        oc = opcodes[o.opcodeIndex]
        code = max(oc.builtinCode, oc.deprecatedBuiltinCode)
        self.idx = idx
        self.name = OPNAME.get(code, f"OP{code}")
        if self.name == "CUSTOM":
            self.name = "CUSTOM:" + (oc.customCode.decode() if oc.customCode else "?")
        self.inputs = [int(i) for i in o.inputs]
        self.outputs = [int(i) for i in o.outputs]
        self.opt = o.builtinOptions

    def __repr__(self):
        return f"{self.name}{self.inputs}->{self.outputs}"


class Graph:
    def __init__(self, flatbuffer: bytes):
        self.flatbuffer = flatbuffer
        self.model = fbu.convert_bytearray_to_object(bytearray(flatbuffer))
        if len(self.model.subgraphs) != 1:
            raise NotImplementedError("models with several subgraphs (If/While) are not supported yet")
        sg = self.model.subgraphs[0]
        self.tensors = [Tensor(i, t, self.model.buffers) for i, t in enumerate(sg.tensors)]
        self.ops = [Op(i, o, self.model.operatorCodes) for i, o in enumerate(sg.operators)]
        self.inputs = [int(i) for i in sg.inputs]
        self.outputs = [int(i) for i in sg.outputs]

    def consumers(self, t):
        return [op for op in self.ops if t in op.inputs]

    def producer(self, t):
        for op in self.ops:
            if t in op.outputs:
                return op
        return None

    def single_op_model(self, op):
        """Flatbuffer of a model that contains only `op` (or a list of chained ops), same tensors, buffers and
        quantisation; its non-constant inputs are the model inputs. Used to evaluate reference kernels."""
        import copy
        ops = op if isinstance(op, list) else [op]
        m = copy.deepcopy(self.model)
        sg = m.subgraphs[0]
        sg.operators = [sg.operators[o.idx] for o in ops]
        produced = {t for o in ops for t in o.outputs}
        sg.inputs = [i for o in ops for i in o.inputs
                     if i >= 0 and self.tensors[i].data is None and i not in produced]
        sg.outputs = list(ops[-1].outputs)
        m.signatureDefs = []
        return bytes(fbu.convert_object_to_bytearray(m))

    def summary(self):
        lines = []
        for op in self.ops:
            ins = ", ".join(f"{self.tensors[i].shape}" for i in op.inputs if i >= 0 and self.tensors[i].data is None)
            lines.append(f"  {op.idx:3d} {op.name:24s} in {ins:30s} out {self.tensors[op.outputs[0]].shape}")
        return "\n".join(lines)
