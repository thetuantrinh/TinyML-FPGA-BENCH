#!/usr/bin/env bash
# Download the MLPerf Tiny reference models (Apache-2.0, https://github.com/mlcommons/tiny) used by the compiler
# tests and RESULTS.md, from a pinned commit, and verify their SHA-256.
set -euo pipefail
cd "$(dirname "$0")"
COMMIT=4addd0fa08d216e20637637874e084895f289da4
BASE=https://raw.githubusercontent.com/mlcommons/tiny/$COMMIT/benchmark/training
while read -r sum path; do
  f=$(basename "$path")
  [ -f "$f" ] || curl -fsSL -o "$f" "$BASE/$path"
  echo "$sum  $f" | sha256sum -c --quiet - || { echo "checksum mismatch: $f" >&2; exit 1; }
done <<'LIST'
87cf24194ef93d1d9b11a591d805526b98008e351655d29883c825c9c106ba24 anomaly_detection/trained_models/ad01_int8.tflite
651a62de1b7facd68d1269373992a2d09ffd28e6a816935d4834fcc558bde512 anomaly_detection/trained_models/ad01.h5
aeea436800704fce17b17292e4412630ad856e9d777c044c64ef748a880bd0ae keyword_spotting/trained_models/kws_ref_model.tflite
3c002613d1b2475eb51dd78dfb85a546c8ae658dee71cf6ade43b022fe205415 image_classification/trained_models/pretrainedResnet_quant.tflite
5f938a8eea605438cc7360aa13c987bc6d7bd0c8d931b2917361ae7ae4eeda2f image_classification/trained_models/pretrainedResnet.h5
3af8550895ba7d5c584277102b5075c52dcfa63ba9d2b2240f37c4e6abd5dd2b streaming_wakeword/trained_models/str_ww_ref_model.tflite
b0f267a8ba0bcb911c1098229c32fac21996e4191c9c60d1fda80adaa70a8add streaming_wakeword/trained_models/str_ww_ref_model.h5
597a384c8c2c8a1276f04702f25013b7838f2f814f1ca7c174d295b73e3d6b7b visual_wake_words/trained_models/vww_96_int8.tflite
af9111d50e6e85b2f2123345e0316ef1c384865ebf6b06340ddac7e66017450f visual_wake_words/trained_models/vww_96.h5
LIST
echo "MLPerf Tiny models OK"
