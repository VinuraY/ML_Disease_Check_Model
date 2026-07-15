## 2024-07-14 - Batching PyTorch Inference Loop
**Learning:** In the `pipeline/main.py` inference loop, sequentially passing single leaf crops to the `PerLeafDiagnoser` model caused severe performance overhead. We should always leverage PyTorch's native batching when multiple items need to be processed.
**Action:** Always check loop structures where a PyTorch model evaluates multiple instances. If possible, accumulate inputs into a tensor batch via `torch.stack()` or `torch.cat()` and pass them as a single tensor to the model for faster execution.

## 2026-07-14 - Prevent repeated dictionary creation in inference loop

**Learning:** Re-creating a static dictionary (like `class_thresholds` with multiple keys and float values) inside a high-frequency method like an inference loop causes unnecessary allocations and wastes cycles.

**Action:** Moved the static `class_thresholds` dictionary to a class attribute (`CLASS_THRESHOLDS`) on the `LettucePipeline` class in `pipeline/main.py`. This significantly reduces overhead, making the method execution faster.
## 2024-07-15 - Optimize Full-Frame Mask Generation in LeafSegmenter
**Learning:** Found a major performance bottleneck where `LeafSegmenter.process_image` generated binary masks by allocating full-frame `(H, W)` zero arrays for every single bounding box (e.g. 2160x3840 arrays allocated per leaf crop in 4K resolution) and then copying a small slice, leading to severe memory overhead and O(N) allocation scaling.
**Action:** Always allocate mask arrays sized precisely to the crop dimensions `(crop_h, crop_w)` and shift polygon coordinates (`pts[:, 0] -= x1`, `pts[:, 1] -= y1`) to crop-relative space before running `cv2.fillPoly`.
