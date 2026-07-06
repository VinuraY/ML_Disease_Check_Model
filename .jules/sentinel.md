## 2024-05-18 - Insecure Deserialization in PyTorch
**Vulnerability:** PyTorch's `torch.load()` was used without `weights_only=True` to load model weights.
**Learning:** By default, `torch.load()` uses Python's `pickle` module, which is known to be vulnerable to insecure deserialization. Loading untrusted weights can lead to Arbitrary Code Execution (RCE).
**Prevention:** Always set `weights_only=True` when calling `torch.load()` to load model weights. This restricts the deserialization to only allow basic data types and PyTorch tensors, preventing the execution of arbitrary code embedded in malicious weight files.
