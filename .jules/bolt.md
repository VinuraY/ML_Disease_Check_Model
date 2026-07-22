## 2024-07-14 - Batching PyTorch Inference Loop
**Learning:** In the `pipeline/main.py` inference loop, sequentially passing single leaf crops to the `PerLeafDiagnoser` model caused severe performance overhead. We should always leverage PyTorch's native batching when multiple items need to be processed.
**Action:** Always check loop structures where a PyTorch model evaluates multiple instances. If possible, accumulate inputs into a tensor batch via `torch.stack()` or `torch.cat()` and pass them as a single tensor to the model for faster execution.

## 2026-07-14 - Prevent repeated dictionary creation in inference loop

**Learning:** Re-creating a static dictionary (like `class_thresholds` with multiple keys and float values) inside a high-frequency method like an inference loop causes unnecessary allocations and wastes cycles.

**Action:** Moved the static `class_thresholds` dictionary to a class attribute (`CLASS_THRESHOLDS`) on the `LettucePipeline` class in `pipeline/main.py`. This significantly reduces overhead, making the method execution faster.

## 2024-05-29 - O(N * H * W) Memory Allocation in Loop Optimization
**Learning:** In `models/segmentation.py`, allocating a full-frame zero array `np.zeros((H, W))` for each leaf bounding box (N leaves) just to generate a binary mask and crop it causes severe O(N * H * W) memory overhead.
**Action:** When converting polygons to binary masks for specific crops, allocate mask arrays exactly to crop dimensions `np.zeros((crop_H, crop_W))` and shift polygon coordinates to crop-relative space by subtracting `x1` and `y1`.
