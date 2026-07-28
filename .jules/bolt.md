## 2024-07-14 - Batching PyTorch Inference Loop
**Learning:** In the `pipeline/main.py` inference loop, sequentially passing single leaf crops to the `PerLeafDiagnoser` model caused severe performance overhead. We should always leverage PyTorch's native batching when multiple items need to be processed.
**Action:** Always check loop structures where a PyTorch model evaluates multiple instances. If possible, accumulate inputs into a tensor batch via `torch.stack()` or `torch.cat()` and pass them as a single tensor to the model for faster execution.

## 2026-07-14 - Prevent repeated dictionary creation in inference loop

**Learning:** Re-creating a static dictionary (like `class_thresholds` with multiple keys and float values) inside a high-frequency method like an inference loop causes unnecessary allocations and wastes cycles.

**Action:** Moved the static `class_thresholds` dictionary to a class attribute (`CLASS_THRESHOLDS`) on the `LettucePipeline` class in `pipeline/main.py`. This significantly reduces overhead, making the method execution faster.

## 2024-08-16 - O(N * H * W) memory overhead in instance segmentation masks

**Learning:** In `models/segmentation.py` (`LeafSegmenter`), generating binary masks by creating full-frame zero arrays for every detected instance (e.g., `np.zeros((H, W))`) before cropping them introduces severe O(N * H * W) memory allocation and processing overhead, making it drastically slower for images with many instances.

**Action:** Always allocate mask arrays precisely to the target crop dimensions (e.g., `np.zeros((crop_h, crop_w))`) and shift the original polygon coordinates into crop-relative space (by subtracting `x1`, `y1`) before applying drawing functions like `cv2.fillPoly`.
