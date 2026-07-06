## 2024-05-24 - Batched Inference Optimization
**Learning:** Single-item forward passes in PyTorch models (ConvNeXt-V2 here) incur severe overhead. The `pipeline/main.py` loop processed leaves sequentially, acting as a major performance bottleneck for multi-leaf frames.
**Action:** Always batch tensors using `torch.stack()` or `torch.cat()` before passing them to PyTorch/Ultralytics models during inference loops, rather than evaluating items one by one.
