# Kernel Catalog

All **21 kernels** in TinyML-FPGA-BENCH are implemented in both **VHDL-2008** (`rtl/vhdl/tfb_<name>.vhd`) and **Verilog-2005** (`rtl/verilog/tfb_<name>.v`) with identical ports, generics/parameters, and bit-exact Python golden models in `golden/tfb/`.

## 1. Quantization, Spiking & On-Device Learning Kernels (5)

| Kernel | RTL Files | Golden Model | Function & Key Generics | Memory / Notes |
|---|---|---|---|---|
| `tfb_requant` | `tfb_requant.{vhd,v}` | `tfb.quant.requant` | `y = clamp(ZP + round((acc * M) >> S), LO, HI)` (int32 → int8) | Combinational/1-stage streaming |
| `tfb_dense` | `tfb_dense.{vhd,v}` | `tfb.dense.dense` | Sequential int8 FC layer + int32 bias + FPGA requant (`N_IN`, `N_OUT`, `M`, `S`, `ZP`, `LO`, `HI`) | 1 MAC/cycle; `W_FILE`/`B_FILE` (+ `*_INIT`) |
| `tfb_delta_encoder` | `tfb_delta_encoder.{vhd,v}` | `tfb.spiking.delta_encoder` | Send-on-delta spike encoder emitting 2 bits/channel (up/down) (`NC`, `W`, `TH`) | Multiplier-free; per-channel reference regs |
| `tfb_lif_layer` | `tfb_lif_layer.{vhd,v}` | `tfb.spiking.lif_layer` | `H` leaky integrate-and-fire neurons, shift leak `V - (V >>> K) + I`, reset by subtraction (`H`, `W`, `K`, `TH`, `I_BITS`, `V_BITS`) | Multiplier-free |
| `tfb_ncm` | `tfb_ncm.{vhd,v}` | `tfb.learning.EmaPrototypeClassifier` | **On-device learning**: EMA nearest-class-mean prototype classifier with L1 distance (`C`, `D`, `K`, `F`, `P_BITS`, `D_BITS`) | Multiplier- and divider-free; online `learn`/`infer` beats |

## 2. CMSIS-NN Compatible INT8 Kernels (12)

Every operator in this group is cross-checked bit for bit against the compiled ARM **CMSIS-NN** pure-C library (`scripts/xcheck_cmsis.py`).

| Kernel | CMSIS-NN Entry Point(s) | Golden Model | Key Features |
|---|---|---|---|
| `tfb_conv2d` | `arm_convolve_wrapper_s8`, `arm_depthwise_conv_wrapper_s8`, `arm_fully_connected_s8`, `arm_fully_connected_per_channel_s8` | `tfb.cmsis.conv_s8`, `depthwise_conv_s8`, `fully_connected_s8` | Unified 1 MAC/cycle engine covering 2D, 1D, 1×1, dilated, grouped, depthwise, and FC; optional circular row buffer (`LINEBUF=1`); 2-stage pipelined requant |
| `tfb_tconv2d` | `arm_transpose_conv_s8` | `tfb.cmsis.transpose_conv_s8` | Strided transposed 2D convolution with per-channel requantisation |
| `tfb_bmm` | `arm_batch_matmul_s8` | `tfb.cmsis.batch_matmul_s8` | Batched int8 matrix multiplication (`B`, `R`, `C`, `K`) |
| `tfb_pool2d` | `arm_max_pool_s8`, `arm_avgpool_s8` | `tfb.cmsis.max_pool_s8`, `avgpool_s8` | Max (`MODE=0`) and average (`MODE=1`, C-division half-away-from-zero rounding) 2D pooling |
| `tfb_add` | `arm_elementwise_add_s8` | `tfb.cmsis.elementwise_add_s8` | 2-lane rescaled int8 elementwise addition with fused clamp |
| `tfb_mul` | `arm_elementwise_mul_s8` | `tfb.cmsis.elementwise_mul_s8` | 2-lane rescaled int8 elementwise multiplication with fused clamp |
| `tfb_minmax` | `arm_maximum_s8`, `arm_minimum_s8` | `tfb.cmsis.maximum_s8`, `minimum_s8` | 2-lane int8 elementwise maximum (`MODE=0`) or minimum (`MODE=1`) |
| `tfb_clamp` | `arm_relu_q7`, `arm_relu6_s8` | `tfb.cmsis.relu_q7`, `relu6_s8` | Streaming int8 clamp `[LO, HI]` |
| `tfb_softmax` | `arm_softmax_s8` | `tfb.cmsis.softmax_s8` | Low-area sequential softmax sharing one pipelined 32×32 `srdhm` unit; only `ROW`-byte RAM |
| `tfb_pad` | `arm_pad_s8` | `tfb.cmsis.pad_s8` | 4D constant-value NHWC padding (`PRE0..3`, `POST0..3`, `PAD_VAL`) |
| `tfb_transpose` | `arm_transpose_s8` | `tfb.cmsis.transpose_s8` | General 4D NHWC tensor permutation (`P0..P3`) |
| `tfb_concat` | `arm_concatenation_s8_{x,y,z,w}` | `tfb.cmsis.concatenation_s8` | 2-input 4D concatenation along any axis (`AXIS=0..3`) |

## 3. TFLite Micro & Compiler Support Kernels (4)

| Kernel | Purpose | Golden / Reference | Notes |
|---|---|---|---|
| `tfb_mean` | TFLM int8 spatial global average (`MEAN` over H, W) | `tfb.tflm.mean_s8` | Exact TFLM `QuantizedMeanOrSum` int32 double-rounding semantics |
| `tfb_lut` | Arbitrary int8 → int8 unary operator | Exact 256-entry table evaluated via TFLM | Covers `LOGISTIC`, `TANH`, `ELU`, `HARD_SWISH`, `LEAKY_RELU`, `ABS`, `NEG`, `RSQRT`, `QUANTIZE`, and fused float chains (`GELU`, etc.); 1 elem/cycle |
| `tfb_fork` | 1-to-2 stream fan-out (`WIDTH`) | Identity replication | Independent per-output completion flags; zero storage, zero latency |
| `tfb_join` | 2-to-1 stream merge (`NA`, `NB`, `MODE`) | Zip (`MODE=0`) / Cat (`MODE=1`) | Concurrent dual-RAM buffering prevents deadlock on asymmetric DAG branches (e.g. ResNet shortcuts) |

## 4. Verification Coverage

Every kernel above has:
- VHDL-2008 and Verilog-2005 file-driven testbenches (`tb/vhdl/tb_<k>.vhd`, `tb/verilog/tb_<k>.v`).
- Deterministic golden vector generators (`scripts/gen_vectors.py`, `scripts/vec_*.py`) producing **108 vector sets** across all 21 kernels.
- Automated verification with `STALL=1` (pseudo-random stalls on both handshakes), `STALL=0`, and `ghdl --synth` synthesizability checks via `python -m benchmarks sim` and `python -m benchmarks synth`.
