#!/usr/bin/env bash
# Regression: build the example models in every supported format, compile them with tfbc and simulate the
# generated designs against TFLite Micro. Usage: bash compiler/run_examples.sh
set -u
HERE=$(cd "$(dirname "$0")" && pwd); B=$HERE/../build; E=$B/examples
PY=${TFBC_PYTHON:-python3}
export TF_CPP_MIN_LOG_LEVEL=2
"$PY" "$HERE/examples/make_examples.py" "$E" > /dev/null 2>&1
"$PY" "$HERE/examples/make_onnx.py" "$E/small.onnx" > /dev/null 2>&1
"$PY" -c "import torch" 2>/dev/null && "$PY" "$HERE/examples/make_torch.py" "$E" > /dev/null 2>&1
run() {  # name model [extra args]
  local n=$1 m=$2; shift 2
  [ -e "$m" ] || { echo "SKIP $n (no $m)"; return; }
  rm -rf "$B/tfbc/$n"
  if "$HERE/tfbc.sh" "$m" --out "$B/tfbc/$n" --name "$n" "$@" > "$B/tfbc_$n.log" 2>&1; then
    (cd "$B/tfbc/$n" && echo "$(bash run_sim.sh | head -1)  |  $(STALL=0 bash run_sim.sh | head -1)")
  else echo "FAIL compile $n: $(grep -m1 'error' "$B/tfbc_$n.log")"; fi
}
run cnn        "$E/cnn.keras"      --calib "$E/cnn_calib.npy"
run cnn_h5     "$E/cnn.h5"         --calib "$E/cnn_calib.npy"
run resnet     "$E/resnet.keras"   --calib "$E/resnet_calib.npy"
run branches   "$E/branches.keras" --calib "$E/branches_calib.npy"
run mlp        "$E/mlp.h5"         --calib "$E/mlp_calib.npy"
run onnx_small "$E/small.onnx"     --calib "$E/small_calib.npy"
run tflite_cnn "$B/tfbc/cnn/model_int8.tflite"
run torch_ts   "$E/tiny_ts.pt"      --calib "$E/tiny_calib.npy"
run torch_mod  "$E/tiny_module.pth" --calib "$E/tiny_calib.npy" --model-class "$HERE/examples/make_torch.py:TinyNet"
run torch_sd   "$E/tiny_state.pth"  --calib "$E/tiny_calib.npy" --model-class "$HERE/examples/make_torch.py:TinyNet"
