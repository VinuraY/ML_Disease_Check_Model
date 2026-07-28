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
## 2024-07-25 - Fix Privilege Escalation in Dockerfile
**Vulnerability:**
The Dockerfile lacked a non-root user and was running the application as the root user. If an attacker exploits a vulnerability in the application (like arbitrary code execution), they would have root access within the container, which increases the likelihood of breaking out of the container or causing widespread damage.

**Learning:**
Always follow the principle of least privilege. In the context of Docker containers, running applications as root should be avoided whenever possible to mitigate the impact of potential vulnerabilities.

**Prevention:**
Always create a dedicated non-root user in the Dockerfile using `groupadd` and `useradd`. Change ownership of necessary directories and files using `chown`. Finally, use the `USER` directive to switch to the non-root user before executing the application.
