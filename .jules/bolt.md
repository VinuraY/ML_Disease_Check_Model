## 2024-07-14 - Batching PyTorch Inference Loop
**Learning:** In the `pipeline/main.py` inference loop, sequentially passing single leaf crops to the `PerLeafDiagnoser` model caused severe performance overhead. We should always leverage PyTorch's native batching when multiple items need to be processed.
**Action:** Always check loop structures where a PyTorch model evaluates multiple instances. If possible, accumulate inputs into a tensor batch via `torch.stack()` or `torch.cat()` and pass them as a single tensor to the model for faster execution.

## 2026-07-14 - Prevent repeated dictionary creation in inference loop

**Learning:** Re-creating a static dictionary (like `class_thresholds` with multiple keys and float values) inside a high-frequency method like an inference loop causes unnecessary allocations and wastes cycles.

**Action:** Moved the static `class_thresholds` dictionary to a class attribute (`CLASS_THRESHOLDS`) on the `LettucePipeline` class in `pipeline/main.py`. This significantly reduces overhead, making the method execution faster.
## 2024-07-25 - Avoid O(N * H * W) memory overhead in segmentation mask generation

**Learning:** When generating binary masks from polygon coordinates (like from YOLO-seg results) for individual detected objects (N objects in an image of size H x W), allocating a full-frame `np.zeros((H, W))` array for each object causes severe memory overhead and wastes CPU cycles, particularly as N scales.
**Action:** Always allocate mask arrays precisely to the crop dimensions `(y2 - y1, x2 - x1)` and shift the polygon coordinates into the crop-relative space (e.g., by subtracting the bounding box's top-left coordinates `x1`, `y1` from the polygon points).
