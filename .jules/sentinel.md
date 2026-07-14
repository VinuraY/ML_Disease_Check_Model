## 2026-07-14 - PyTorch Insecure Deserialization via torch.load

**Vulnerability:** The project loads PyTorch model weights using `torch.load(path)` without the `weights_only=True` parameter. PyTorch uses Python's `pickle` module by default under the hood, which is vulnerable to arbitrary code execution (RCE) if an attacker can supply a malicious `.pth` or `.pt` weights file.

**Learning:** It is common to see PyTorch examples without `weights_only=True`, especially in older tutorials. In an architecture that could accept models or weights dynamically or from untrusted sources, this is a critical remote code execution vector.

**Prevention:** Always load model weights using `torch.load(..., weights_only=True)` to restrict the unpickler to only loading data tensors and dictionaries, thereby preventing the execution of arbitrary python functions.
## 2024-05-24 - [Fix Docker Container Running as Root]
**Vulnerability:** Running Docker containers as the root user allows potential attackers who compromise the container to gain elevated privileges on the host system or execute arbitrary commands within the container with full administrative rights.
**Learning:** Docker images, particularly base images, often run as the root user by default. This poses a significant security risk. Always create a dedicated non-root user within the Dockerfile and switch to it using the 'USER' directive before specifying the entrypoint or command. Additionally, ensure the application directories have proper ownership.
**Prevention:** Incorporate a step in the Dockerfile build process to create a non-root user (e.g., `RUN useradd -m appuser`), change ownership of the application directory to that user (e.g., `RUN chown -R appuser:appuser /app`), and switch to the non-root user (e.g., `USER appuser`) prior to the `CMD` or `ENTRYPOINT` instruction.
