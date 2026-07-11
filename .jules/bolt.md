## 2024-05-18 - Batch Inference
**Learning:** Single-item forward passes during PyTorch inference incur severe overhead. The pipeline previously processed each leaf sequentially in a loop.
**Action:** Always process items in batches (e.g., using `torch.stack()` or `torch.cat()`) for neural network inference where possible, as it significantly reduces inference time per item. In this case, `Grad-CAM` requires sequential processing but the primary diagnosis prediction can be batched for all detected leaves in an image.
