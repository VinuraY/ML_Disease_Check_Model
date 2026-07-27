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
## 2026-07-27 - Unhandled Exceptions and Missing HTTP Error Checks in JS API Client
**Vulnerability:**
The `src/client.js` `fetch` request was not wrapped in a `try-catch` block, and there was no check for `response.ok`. This can lead to unhandled promise rejections on network failures, potentially crashing the application or exposing sensitive stack traces to users. Additionally, attempting to parse an error HTML response as JSON would cause unexpected runtime errors.

**Learning:**
Even simple API clients must defensively handle all modes of failure (network errors, non-200 HTTP statuses). Failing to do so violates the "Fail securely" principle, where errors should be gracefully caught and logged internally without leaking details.

**Prevention:**
Always wrap network requests (like `fetch` or `axios`) in `try-catch` blocks. After a response is received, explicitly verify `response.ok` (or equivalent status codes) before proceeding to read or parse the payload. When an error is caught, return a generic error message (e.g., `{ error: 'An error occurred' }`) while securely logging the actual exception details internally.
