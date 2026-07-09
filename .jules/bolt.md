## 2024-05-18 - Avoid Single-Item Forward Pass Overhead in PyTorch
**Learning:** Performing inference sequentially item-by-item in PyTorch incurs severe overhead. Grad-CAM, on the other hand, strictly expects individual `(1, C, H, W)` tensors to compute overlays over individual images sequentially.
**Action:** When implementing PyTorch inference pipelines, accumulate individual tensors and stack/concatenate them to process inference using a single `torch.no_grad()` pass. After prediction, zip results with original individual tensors to resume necessary sequential operations like Grad-CAM.
