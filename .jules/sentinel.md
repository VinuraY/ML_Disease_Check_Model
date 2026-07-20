## 2026-07-14 - PyTorch Insecure Deserialization via torch.load

**Vulnerability:** The project loads PyTorch model weights using `torch.load(path)` without the `weights_only=True` parameter. PyTorch uses Python's `pickle` module by default under the hood, which is vulnerable to arbitrary code execution (RCE) if an attacker can supply a malicious `.pth` or `.pt` weights file.

**Learning:** It is common to see PyTorch examples without `weights_only=True`, especially in older tutorials. In an architecture that could accept models or weights dynamically or from untrusted sources, this is a critical remote code execution vector.

**Prevention:** Always load model weights using `torch.load(..., weights_only=True)` to restrict the unpickler to only loading data tensors and dictionaries, thereby preventing the execution of arbitrary python functions.
## 2024-07-14 - Fix Path Traversal in Dataset Loader
**Vulnerability:**
The `LettuceMultiLabelDataset` dynamically constructed image file paths using `os.path.join(self.img_dir, row['image_path'])` without validating if the resolved path escaped the base directory. This is a path traversal vulnerability that could allow reading arbitrary files using malicious absolute paths or `../` sequences in the dataset annotations.

**Learning:**
Never trust dataset inputs for file loading. Always resolve the final absolute path and ensure it strictly resides within the intended base directory to prevent unauthorized file access.

**Prevention:**
Use `os.path.abspath` to resolve the base and target paths, and use `os.path.commonpath([base_dir, resolved_path]) == base_dir` to ensure the target remains within the base bounds before accessing it.
## 2026-07-20 - Unhandled Fetch Errors in Client
**Vulnerability:**
The `getPrediction` function in `src/client.js` performed a `fetch` request without checking `response.ok` or wrapping the call in a `try-catch` block. This could lead to unhandled promise rejections or application crashes when attempting to parse HTML error pages (like 404 or 500) as JSON.

**Learning:**
JavaScript's `fetch` API does not throw an error on HTTP error statuses (like 404 or 500). It only rejects on network failure. Always manually check `response.ok` to handle HTTP-level errors safely and avoid unexpected application states.

**Prevention:**
Wrap all network requests in `try-catch` blocks, explicitly check `if (!response.ok)`, and securely handle or log the error without exposing sensitive internal state.
