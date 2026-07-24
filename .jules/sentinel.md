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
## 2024-07-24 - Fix Dockerfile Root Execution

**Vulnerability:**
The Dockerfile was configured to run the application as the default `root` user. This violates the Principle of Least Privilege and can lead to privilege escalation vulnerabilities. If an attacker manages to execute arbitrary code within the container, they would have root access, making it easier to break out of the container or cause more significant damage.

**Learning:**
By default, Docker containers run as root unless specified otherwise. It is a critical security practice to always create and switch to a non-root user in production Dockerfiles.

**Prevention:**
Always include commands in the Dockerfile to create a non-root user (e.g., `appuser`), change the ownership of the application directory to this user, and use the `USER` directive to switch contexts before the `CMD` instruction.
