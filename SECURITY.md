# Security Policy

## Supported Versions

Security fixes are applied to the `main` branch and the latest tagged release.

## Known Security Considerations

- **PyTorch `.pth` Loading (`compiler/tfbc/frontends.py`)**: Loading pickled PyTorch module files (`torch.load(..., weights_only=False)`) or user-supplied `--model-class` Python modules executes code from those files. **Never compile untrusted `.pth` or `--model-class` files.** Prefer `.tflite`, `.onnx`, or TorchScript (`.pt`) models from verified sources with pinned SHA-256 digests.
- **Third-Party Model Fetching (`models/mlperf_tiny/fetch.sh`)**: Downloads reference models from a pinned upstream commit and verifies every file's SHA-256 hash before use.

## Reporting a Vulnerability

If you discover a security vulnerability in the compiler, host tooling, or CI scripts, please report it privately via GitHub Security Advisories on the repository rather than opening a public issue. We aim to acknowledge reports within 72 hours.
