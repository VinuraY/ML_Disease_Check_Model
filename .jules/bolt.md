## 2024-05-24 - Batch Processing Architecture Bottleneck
**Learning:** In the two-stage inference pipeline, single-item forward passes for Stage 2 (Diagnosis) incur severe overhead. However, Grad-CAM generation via `self.explainer.generate_overlay()` requires individual tensor crops of shape `(1, C, H, W)` and sequential processing.
**Action:** When optimizing model inference loops in this architecture, separate the primary forward pass (which should be batched via `torch.cat()` or `torch.stack()`) from explainability/post-processing tasks (which must be iterated sequentially per-leaf).
