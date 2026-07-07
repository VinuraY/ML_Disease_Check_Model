## 2024-05-15 - [Insecure Deserialization via torch.load]
**Vulnerability:** Found `torch.load()` being called without `weights_only=True` in `evaluate.py`.
**Learning:** PyTorch uses Python's pickle module by default in `torch.load()`, which allows arbitrary code execution (RCE) if an attacker can supply a malicious weights file. This project requires securing model loading by setting `weights_only=True`.
**Prevention:** Always pass `weights_only=True` to `torch.load()` whenever loading model weights to restrict deserialization to tensors and known safe types only.
