## 2024-05-24 - [Batched PyTorch Inference]
**Learning:** Sequential forward passes (N single-item executions) inside inference loops cause massive CPU/GPU overhead.
**Action:** When running predictions on a dynamic number of detected items (e.g., bounding boxes/segmentation crops), collect the preprocessed items, use `torch.stack()` to form a single batch, and evaluate the batch. Unpack the predictions afterward for further sequential processing (like Grad-CAM, which requires `(1, C, H, W)` tensors).
