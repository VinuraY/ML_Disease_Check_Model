## 2026-07-14 - PyTorch Insecure Deserialization via torch.load

**Vulnerability:** The project loads PyTorch model weights using `torch.load(path)` without the `weights_only=True` parameter. PyTorch uses Python's `pickle` module by default under the hood, which is vulnerable to arbitrary code execution (RCE) if an attacker can supply a malicious `.pth` or `.pt` weights file.

**Learning:** It is common to see PyTorch examples without `weights_only=True`, especially in older tutorials. In an architecture that could accept models or weights dynamically or from untrusted sources, this is a critical remote code execution vector.

**Prevention:** Always load model weights using `torch.load(..., weights_only=True)` to restrict the unpickler to only loading data tensors and dictionaries, thereby preventing the execution of arbitrary python functions.
## 2024-05-24 - Missing Error Handling in API Client

**Vulnerability:**
The `getPrediction` function in `src/client.js` was missing a `try-catch` block around the `fetch` call and did not check `response.ok` before parsing the JSON. This could cause the application to crash or silently fail when the API server is unavailable, returns an error status code, or returns invalid JSON. Unhandled exceptions from asynchronous operations can lead to unhandled promise rejections, which in some environments terminate the Node.js process. Furthermore, ignoring HTTP error statuses can result in parsing error responses as successful data, causing logical bugs downstream.

**Learning:**
Always wrap network requests in `try-catch` blocks and explicitly verify the success of the HTTP response using `response.ok` (or by checking the status code). Fetch does not reject the promise on HTTP error statuses (like 404 or 500); it only rejects on network failure. Therefore, checking `response.ok` is crucial to differentiate between successful responses and server errors before attempting to consume the response body.

**Prevention:**
Enforce strict error handling for all external API calls. Ensure that responses are validated (e.g., checking `response.ok`) before parsing the body. Use a consistent error-handling strategy (like logging the error and re-throwing, or returning a standardized error object) to ensure callers are aware of failures.
