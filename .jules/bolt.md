## 2024-07-14 - Batching PyTorch Inference Loop
**Learning:** In the `pipeline/main.py` inference loop, sequentially passing single leaf crops to the `PerLeafDiagnoser` model caused severe performance overhead. We should always leverage PyTorch's native batching when multiple items need to be processed.
**Action:** Always check loop structures where a PyTorch model evaluates multiple instances. If possible, accumulate inputs into a tensor batch via `torch.stack()` or `torch.cat()` and pass them as a single tensor to the model for faster execution.

## 2026-07-14 - Prevent repeated dictionary creation in inference loop

**Learning:** Re-creating a static dictionary (like `class_thresholds` with multiple keys and float values) inside a high-frequency method like an inference loop causes unnecessary allocations and wastes cycles.

**Action:** Moved the static `class_thresholds` dictionary to a class attribute (`CLASS_THRESHOLDS`) on the `LettucePipeline` class in `pipeline/main.py`. This significantly reduces overhead, making the method execution faster.

## 2024-07-17 - O(H*W) Memory Overhead in YOLO Segmentation Mask Generation
**Learning:** The YOLO segmentation model initially allocated a full-frame zero array (HxW) for each detected bounding box to generate polygon masks before cropping. This created an O(N * H * W) memory allocation and processing bottleneck, slowing down the leaf isolation step significantly when many leaves were present.
**Action:** When generating crop-specific masks from polygon coordinates, allocate the mask array precisely to the crop dimensions (y2-y1, x2-x1) and shift the polygon coordinates to crop-relative space (pts - [x1, y1]) before drawing the polygon.
