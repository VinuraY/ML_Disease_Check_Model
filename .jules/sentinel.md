## 2025-02-14 - Fix Insecure Deserialization in PyTorch Model Loading
**Vulnerability:** Insecure deserialization via `torch.load()` without `weights_only=True` in `evaluate.py`.
**Learning:** `torch.load()` uses `pickle` by default, which allows arbitrary code execution (RCE) if a malicious `.pth` or `.pt` file is loaded.
**Prevention:** Always set `weights_only=True` when calling `torch.load()` to ensure only tensors are loaded, preventing arbitrary code execution.
