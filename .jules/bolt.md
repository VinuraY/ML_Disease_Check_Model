## 2024-07-14 - Batching PyTorch Inference Loop
**Learning:** In the `pipeline/main.py` inference loop, sequentially passing single leaf crops to the `PerLeafDiagnoser` model caused severe performance overhead. We should always leverage PyTorch's native batching when multiple items need to be processed.
**Action:** Always check loop structures where a PyTorch model evaluates multiple instances. If possible, accumulate inputs into a tensor batch via `torch.stack()` or `torch.cat()` and pass them as a single tensor to the model for faster execution.

## 2026-07-14 - Prevent repeated dictionary creation in inference loop

**Learning:** Re-creating a static dictionary (like `class_thresholds` with multiple keys and float values) inside a high-frequency method like an inference loop causes unnecessary allocations and wastes cycles.

**Action:** Moved the static `class_thresholds` dictionary to a class attribute (`CLASS_THRESHOLDS`) on the `LettucePipeline` class in `pipeline/main.py`. This significantly reduces overhead, making the method execution faster.

## 2024-07-28 - Optimizing Mask Generation Memory Footprint
**Learning:** In `LeafSegmenter.process_image()`, repeatedly allocating a full-frame zero array `(H, W)` for every detected leaf bounding box to create binary masks causes severe `O(N * H * W)` memory overhead.
**Action:** When creating binary masks for specific localized regions (crops), allocate the array directly to the crop dimensions `(y2-y1, x2-x1)` and shift the polygon coordinates (`mask_xy`) to the crop-relative space before filling. This avoids large, redundant memory allocations and improves segmentation pipeline performance.
