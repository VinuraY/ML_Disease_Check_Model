## 2024-05-24 - Batching Inference in PyTorch Pipeline
**Learning:** Evaluating items sequentially with single-item forward passes in the PyTorch/Ultralytics pipeline incurs severe performance overhead.
**Action:** Always utilize batched processing (e.g., `torch.stack()`) for primary diagnosis inference. However, keep in mind that Grad-CAM explainability via `self.explainer.generate_overlay()` expects individual tensor crops with shape `(1, C, H, W)` and must be processed sequentially per-leaf.
