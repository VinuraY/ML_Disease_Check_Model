## 2024-05-24 - Avoid Sequential Inference in PyTorch Pipelines
**Learning:** Single-item forward passes in PyTorch loops incur severe overhead in this architecture. Running a forward pass sequentially on each leaf in an image results in significant inference latency.
**Action:** Use batched inference (`torch.stack()`) across all valid crops to do a single forward pass, then iterate over the batched results for leaf-level reporting and explainability overlays.
