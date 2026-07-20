## 2024-07-14 - Batching PyTorch Inference Loop
**Learning:** In the `pipeline/main.py` inference loop, sequentially passing single leaf crops to the `PerLeafDiagnoser` model caused severe performance overhead. We should always leverage PyTorch's native batching when multiple items need to be processed.
**Action:** Always check loop structures where a PyTorch model evaluates multiple instances. If possible, accumulate inputs into a tensor batch via `torch.stack()` or `torch.cat()` and pass them as a single tensor to the model for faster execution.

## 2026-07-14 - Prevent repeated dictionary creation in inference loop

**Learning:** Re-creating a static dictionary (like `class_thresholds` with multiple keys and float values) inside a high-frequency method like an inference loop causes unnecessary allocations and wastes cycles.

**Action:** Moved the static `class_thresholds` dictionary to a class attribute (`CLASS_THRESHOLDS`) on the `LettucePipeline` class in `pipeline/main.py`. This significantly reduces overhead, making the method execution faster.

## 2024-07-20 - Optimize segmentation mask memory allocation
**Learning:** Allocating a full-frame zero array for each leaf's mask in the segmentation pipeline created an O(N * H * W) memory overhead, especially for high-resolution images. This caused significant memory allocations and reduced processing speed for each detected bounding box.
**Action:** When extracting sub-regions (like masks inside bounding boxes) from a large image, allocate arrays specific to the crop dimensions instead of the full image. Shift spatial coordinates (e.g., polygon points) to be crop-relative to perform operations directly on the smaller array.
