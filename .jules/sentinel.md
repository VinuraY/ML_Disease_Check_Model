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

## 2024-07-25 - Insecure JavaScript Fetch Implementation
**Vulnerability:** The JavaScript client `src/client.js` used the `fetch` API without a `try-catch` block and without checking if `response.ok` was true. This could lead to unhandled promise rejections and potential exposure of sensitive information or internal application state (stack traces) when network errors or non-200 HTTP responses occur.
**Learning:** Client-side network requests must be resilient against both network-level failures (e.g., DNS resolution, connection refused) and application-level errors (e.g., HTTP 4xx/5xx). Failing to handle these securely can leak context or crash the client.
**Prevention:** As a security convention for JavaScript API clients, all network requests (e.g., `fetch`) must be wrapped in `try-catch` blocks and explicitly check `response.ok` to handle HTTP errors safely. Errors should be caught, logged securely, and return a generic error message to the consumer.
