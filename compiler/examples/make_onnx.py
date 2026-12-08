"""ONNX test model (NCHW): Conv-Relu-MaxPool-Conv-Sigmoid-GlobalAveragePool-Flatten-Gemm. Usage: make_onnx.py OUT.onnx"""
import sys
import numpy as np
import onnx
from onnx import helper as h, TensorProto as TP, numpy_helper as nh

r = np.random.default_rng(0)
W1 = nh.from_array(r.normal(0, .3, (8, 3, 3, 3)).astype(np.float32), "W1")
B1 = nh.from_array(r.normal(0, .1, 8).astype(np.float32), "B1")
W2 = nh.from_array(r.normal(0, .3, (16, 8, 3, 3)).astype(np.float32), "W2")
B2 = nh.from_array(r.normal(0, .1, 16).astype(np.float32), "B2")
W3 = nh.from_array(r.normal(0, .3, (10, 16)).astype(np.float32), "W3")
B3 = nh.from_array(r.normal(0, .1, 10).astype(np.float32), "B3")
nodes = [h.make_node("Conv", ["x", "W1", "B1"], ["c1"], pads=[1, 1, 1, 1]),
         h.make_node("Relu", ["c1"], ["r1"]),
         h.make_node("MaxPool", ["r1"], ["p1"], kernel_shape=[2, 2], strides=[2, 2]),
         h.make_node("Conv", ["p1", "W2", "B2"], ["c2"], pads=[1, 1, 1, 1], strides=[2, 2]),
         h.make_node("Sigmoid", ["c2"], ["s2"]),
         h.make_node("GlobalAveragePool", ["s2"], ["g"]),
         h.make_node("Flatten", ["g"], ["f"]),
         h.make_node("Gemm", ["f", "W3", "B3"], ["y"], transB=1)]
g = h.make_graph(nodes, "tfbc_onnx", [h.make_tensor_value_info("x", TP.FLOAT, [1, 3, 16, 16])],
                 [h.make_tensor_value_info("y", TP.FLOAT, [1, 10])], [W1, B1, W2, B2, W3, B3])
m = h.make_model(g, opset_imports=[h.make_opsetid("", 13)])
m.ir_version = 8
onnx.checker.check_model(m)
onnx.save(m, sys.argv[1])
np.save(sys.argv[1].replace(".onnx", "_calib.npy"), r.normal(0, 1, (64, 3, 16, 16)).astype(np.float32))
print("saved", sys.argv[1])
