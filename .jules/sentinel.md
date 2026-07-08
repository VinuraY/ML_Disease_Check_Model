## 2024-05-24 - Insecure Deserialization in PyTorch Model Loading
**Vulnerability:** The project loads PyTorch model weights (`.pth` files) using `torch.load()` without explicitly setting `weights_only=True` (e.g., in `evaluate.py`).
**Learning:** PyTorch's default `torch.load` behavior uses Python's `pickle` module, which is vulnerable to arbitrary code execution (RCE) if an attacker provides a maliciously crafted model file.
**Prevention:** Always load PyTorch models securely by explicitly passing `weights_only=True` to `torch.load()`. This restricts the loader to only deserialize standard PyTorch tensors and basic types, preventing execution of arbitrary classes.
