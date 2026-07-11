## 2024-05-24 - PyTorch Insecure Deserialization Vulnerability
**Vulnerability:** Found `torch.load()` usage without `weights_only=True` in `evaluate.py`. PyTorch uses Python's built-in `pickle` module by default to serialize models, which is known to be vulnerable to arbitrary code execution if untrusted files are loaded.
**Learning:** Any application accepting or loading pre-trained PyTorch `.pt`/`.pth` files is at risk of RCE if those files originate from untrusted sources. The default behavior of `torch.load` must be treated as unsafe unless explicitly configured otherwise.
**Prevention:** Always enforce `weights_only=True` when calling `torch.load()` to prevent the execution of arbitrary code during the deserialization process.
