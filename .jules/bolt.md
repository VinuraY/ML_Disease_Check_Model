## 2024-07-12 - Sequential PyTorch inference overhead
**Learning:** Evaluating items sequentially in the PyTorch/Ultralytics inference pipeline (single-item forward passes) incurs severe overhead compared to batched processing.
**Action:** Always utilize batched processing (e.g., `torch.stack()` or `torch.cat()`) for inference loops where possible, even if explainability mechanisms require sequential processing later.
