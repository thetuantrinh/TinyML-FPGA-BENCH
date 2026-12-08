# Layer coverage of TinyML-FPGA-BENCH

Reference set: **all 118 operators registered by TensorFlow Lite Micro** (`micro_mutable_op_resolver.h`, tflite-micro
commit 8efacb0, 2026-11-24), the standard runtime for TinyML on MCUs. Layers of other frameworks (PyTorch, ONNX) reach
MCUs through TFLite conversion, where they are lowered to these ops, e.g. LayerNorm = Mean, Sub, Mul, Rsqrt;
GRU/LSTM cells = FullyConnected, Logistic, Tanh, Mul, Add; attention = BatchMatMul, Softmax; GELU = Tanh/Logistic
chains; BatchNorm is folded into the preceding conv. Covering this op set therefore covers TinyML models in general.

Bit-exactness target: the TFLite Micro runtime (`tflite-micro` pip package), checked tensor by tensor by the
compiler (`compiler/`); for the CMSIS-NN subset also the CMSIS-NN C library itself (`scripts/xcheck_cmsis.py`).

Status: ✅ done (VHDL verified, Verilog written) · 🔨 planned in hardware · 🖥 host/controller, no datapath needed ·
➖ not applicable to an int8 datapath (float-only in TFLM).

## A. Convolution, linear, pooling
| Op | Hardware | Status |
|---|---|---|
| Conv2D, DepthwiseConv2D, FullyConnected | `tfb_conv2d` | ✅ |
| TransposeConv | `tfb_tconv2d` | ✅ |
| BatchMatMul | `tfb_bmm` | ✅ |
| AveragePool2D, MaxPool2D | `tfb_pool2d` | ✅ |
| L2Pool2D | (float only) | ➖ |
| EmbeddingLookup | `tfb_gather` (table rows from ROM) | 🔨 |
| Svdf | `tfb_svdf` | 🔨 |
| UnidirectionalSequenceLSTM | `tfb_lstm` | 🔨 |

## B. Activations and unary elementwise (int8 → int8)
Any int8 → int8 unary op is exactly a 256-entry table, so one `tfb_lut` kernel (table from the golden model) covers:

| Op | Hardware | Status |
|---|---|---|
| Relu, Relu6 | `tfb_clamp` | ✅ |
| Logistic (sigmoid), Tanh, Elu, HardSwish, LeakyRelu, Abs, Neg, Rsqrt, Quantize (int8→int8 requant), and any DEQUANTIZE→float-elementwise→QUANTIZE chain | `tfb_lut` (table evaluated with TFLM by the compiler) | ✅ |
| Exp, Log, Sin, Cos, Sqrt, Square, Floor, Ceil, Round | (float only in TFLM; LUT works if a quantized form is defined) | ➖ |
| Dequantize (int8 → float) | host side | 🖥 |

## C. Binary / n-ary elementwise (with broadcasting)
| Op | Hardware | Status |
|---|---|---|
| Add, Mul, Maximum, Minimum | `tfb_add`, `tfb_mul`, `tfb_minmax` | ✅ (same shape) |
| Sub, SquaredDifference, Div, Prelu, AddN | `tfb_sub`, `tfb_sqdiff`, `tfb_div`, `tfb_prelu`, `tfb_addn` | 🔨 |
| Equal, NotEqual, Greater, GreaterEqual, Less, LessEqual | `tfb_compare` (bool out) | 🔨 |
| LogicalAnd, LogicalOr, LogicalNot, SelectV2 | `tfb_logic`, `tfb_select` | 🔨 |
| Broadcasting of every binary op | `tfb_broadcast` address generator in front of a same-shape kernel | 🔨 |
| FloorDiv, FloorMod | (float only) | ➖ |

## D. Reductions and normalisation
| Op | Hardware | Status |
|---|---|---|
| Softmax | `tfb_softmax` | ✅ |
| LogSoftmax | `tfb_log_softmax` | 🔨 |
| Mean over H,W (global average pooling) | `tfb_mean` | ✅ |
| Mean (other axes), Sum, ReduceMax, ReduceMin | `tfb_reduce` | 🔨 |
| ArgMax, ArgMin | `tfb_argminmax` | 🔨 |
| L2Normalization | `tfb_l2norm` | 🔨 |
| CumSum | `tfb_cumsum` | 🔨 |

## E. Data movement and shape
| Op | Hardware | Status |
|---|---|---|
| Pad, PadV2, Transpose, Concatenation | `tfb_pad`, `tfb_transpose`, `tfb_concat` | ✅ |
| Reshape, Squeeze, ExpandDims | none (stream order unchanged) | ✅ |
| MirrorPad | `tfb_pad` mode | 🔨 |
| Slice, StridedSlice, Split, SplitV, Unpack | `tfb_slice` (strided window address generator) | 🔨 |
| Pack | `tfb_concat` on a new axis | 🔨 |
| Gather, GatherNd | `tfb_gather` | 🔨 |
| ReverseV2 | `tfb_transpose` variant (negative strides) | 🔨 |
| DepthToSpace, SpaceToDepth, BatchToSpaceNd, SpaceToBatchNd | `tfb_transpose` family (permuted address generator) | 🔨 |
| ResizeNearestNeighbor, ResizeBilinear | `tfb_resize` | 🔨 |
| Fill, ZerosLike, BroadcastTo, DynamicUpdateSlice, Cast (int8↔int16/int32/bool) | small stream kernels | 🔨 |
| Shape, BroadcastArgs | compile-time / host | 🖥 |

## F. Control flow, state, special
| Op | Hardware | Status |
|---|---|---|
| If, While, CallOnce | controller / scheduler | 🖥 |
| VarHandle, ReadVariable, AssignVariable | state RAM in the scheduler | 🖥 |
| CircularBuffer | `tfb_circbuf` (streaming windows for KWS) | 🔨 |
| Decode (compressed weights: LUT, Huffman, pruning) | weight-ROM decoders | 🔨 later |
| DetectionPostprocess | (float only) | ➖ |
| EthosU, Custom, BasicClassifier | vendor / custom | ➖ |

## G. Signal library (audio front end, int16)
Window, Rfft, Irfft, FftAutoScale, Framer, OverlapAdd, Energy, FilterBank, FilterBankLog, FilterBankSquareRoot,
FilterBankSpectralSubtraction, PCAN, Stacker, Delay: 🔨 later phase (front end for keyword spotting).

## Precision variants
int8 is the main target. int16 activations (Conv, FC, Softmax, Logistic, Tanh, LSTM...) and int4 weights
(Conv, DepthwiseConv, FC) follow as generic width variants of the same kernels.
