## 2024-07-14 - Batching PyTorch Inference Loop
**Learning:** In the `pipeline/main.py` inference loop, sequentially passing single leaf crops to the `PerLeafDiagnoser` model caused severe performance overhead. We should always leverage PyTorch's native batching when multiple items need to be processed.
**Action:** Always check loop structures where a PyTorch model evaluates multiple instances. If possible, accumulate inputs into a tensor batch via `torch.stack()` or `torch.cat()` and pass them as a single tensor to the model for faster execution.

## 2026-07-14 - Prevent repeated dictionary creation in inference loop

**Learning:** Re-creating a static dictionary (like `class_thresholds` with multiple keys and float values) inside a high-frequency method like an inference loop causes unnecessary allocations and wastes cycles.

**Action:** Moved the static `class_thresholds` dictionary to a class attribute (`CLASS_THRESHOLDS`) on the `LettucePipeline` class in `pipeline/main.py`. This significantly reduces overhead, making the method execution faster.
## 2024-07-26 - Optimize Mask Memory Allocation in LeafSegmenter
**Learning:** Allocating a full-frame zero array for every detected leaf just to draw a mask and slice it out results in significant O(N * H * W) memory and time overhead, especially for high-resolution images with many leaves.
**Action:** Always allocate mask arrays directly to the cropped bounding box dimensions (`crop_h`, `crop_w`) and shift polygon coordinates to the crop-relative space to save memory and CPU cycles during segmentation post-processing.
