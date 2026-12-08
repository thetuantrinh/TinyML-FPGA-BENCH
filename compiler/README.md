# tfbc: model → VHDL / Verilog compiler for TinyML-FPGA-BENCH

Compiles a trained network into a streaming FPGA design built from the TinyML-FPGA-BENCH kernels. The result is
bit-exact with **TensorFlow Lite Micro** running the same int8 model on a microcontroller.

```bash
compiler/tfbc.sh model.keras --out build/mynet --name mynet --calib calib.npy
cd build/mynet && bash run_sim.sh          # GHDL (+ Icarus if installed) vs. the TFLM reference
```

| Input format | Path |
|---|---|
| `.tflite` (int8) | used as is |
| `.keras`, `.h5`, SavedModel directory | Keras / TF → int8 post-training quantisation (TFLiteConverter) |
| `.onnx` | onnx2tf (NCHW → NHWC) → SavedModel → int8 |
| `.pt` (TorchScript), `.pth` (pickled `nn.Module`) | → ONNX → … |
| `.pth` state_dict | `--model-class file.py:ClassName` (built without arguments) → ONNX → … |

`--calib` is a `.npy` array (N, …) of representative inputs in the source layout (NCHW for PyTorch/ONNX). Without
it, random data in `--input-range` calibrates the quantiser: the design is still bit-exact with its int8 model,
but the model is poorly scaled. PyTorch needs `--input-shape 1,C,H,W` if no `--calib` is given.
Loading a pickled `.pth` executes code from the file: only use models you trust.

## What happens

1. **Frontend** (`frontends.py`): any format → fully int8 TFLite (batch 1, int8 input/output).
2. **Reader** (`reader.py`): flatbuffer → tensors, quantisation, ops, builtin options.
3. **Lowering** (`lower.py`): each op → kernel instance. Integers are derived exactly as TFLM `Prepare()`:
   per-channel multipliers/shifts, offsets, fused-activation ranges, SAME/VALID padding, Add/Mul/Softmax/Mean
   constants. Any int8 unary op, and any `DEQUANTIZE → float elementwise ops → QUANTIZE` chain the converter left
   in float, becomes one exact 256-entry table (`tfb_lut`), evaluated with the TFLM kernels.
4. **Check** (`check.py`): the lowered graph runs on the golden NumPy kernels and **every intermediate tensor** is
   compared with the TFLM runtime (`tflite-micro` package). Compilation stops on any difference.
5. **HDL** (`hdlgen.py`): top level in VHDL-2008 and Verilog-2005: streams with valid/ready; `tfb_fork` where a
   tensor has several readers; `tfb_join` (zip / cat) in front of two-input ops (stores both inputs, so branches
   of any latency rejoin without deadlock). Weights and constants go to `mem/*.mem`.
6. **Testbench**: `tb/`, `vectors/` (TFLM outputs), `run_sim.sh`, and `report.md` (op → kernel, generics, ROM).

## Supported ops (int8)

CONV_2D, DEPTHWISE_CONV_2D, FULLY_CONNECTED, TRANSPOSE_CONV, MAX_POOL_2D, AVERAGE_POOL_2D, MEAN (spatial),
ADD, MUL, MAXIMUM, MINIMUM (same shape), CONCATENATION (2 inputs), SOFTMAX, PAD, PADV2, TRANSPOSE,
RESHAPE / SQUEEZE / EXPAND_DIMS (no hardware), all unary activations via LUT (LOGISTIC, TANH, ELU, HARD_SWISH,
LEAKY_RELU, RELU, RELU6, ABS, NEG, RSQRT, QUANTIZE, GELU/EXP/LOG/... chains), fused ReLU/ReLU6/ReLU-N1-1.
Unsupported ops stop compilation with the op name; `../LAYERS.md` tracks the remaining TFLM ops.

Limits (v1): one input and one output; batch 1; no broadcasting; constant operands of Add/Mul not yet supported.
By default each kernel buffers a whole frame; `--linebuf` makes convolutions keep only `(KH-1)*DY+1` input rows
(same outputs, much less memory, layers overlap row by row). Pooling still buffers its whole input.

## Regression

`bash compiler/run_examples.sh` builds example models in every format, compiles,
simulates (with and without handshake stalls) and prints PASS/FAIL per model.
