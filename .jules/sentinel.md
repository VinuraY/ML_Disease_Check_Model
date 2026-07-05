## 2024-07-05 - [Insecure Deserialization in PyTorch torch.load]
**Vulnerability:** Found insecure use of `torch.load` in `evaluate.py` without `weights_only=True`.
**Learning:** `torch.load` uses Python's `pickle` module by default, which is known to be vulnerable to arbitrary code execution (RCE) attacks if loading untrusted files. Malicious actors could distribute backdoored model weights that execute harmful code when loaded.
**Prevention:** Always use `torch.load(path, weights_only=True)` when loading model weights in PyTorch >= 1.13.0, ensuring only valid tensor data is loaded.