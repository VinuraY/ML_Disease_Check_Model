## 2024-07-14 - Batching PyTorch Inference Loop
**Learning:** In the `pipeline/main.py` inference loop, sequentially passing single leaf crops to the `PerLeafDiagnoser` model caused severe performance overhead. We should always leverage PyTorch's native batching when multiple items need to be processed.
**Action:** Always check loop structures where a PyTorch model evaluates multiple instances. If possible, accumulate inputs into a tensor batch via `torch.stack()` or `torch.cat()` and pass them as a single tensor to the model for faster execution.

## 2026-07-14 - Prevent repeated dictionary creation in inference loop

**Learning:** Re-creating a static dictionary (like `class_thresholds` with multiple keys and float values) inside a high-frequency method like an inference loop causes unnecessary allocations and wastes cycles.

**Action:** Moved the static `class_thresholds` dictionary to a class attribute (`CLASS_THRESHOLDS`) on the `LettucePipeline` class in `pipeline/main.py`. This significantly reduces overhead, making the method execution faster.

## 2024-07-15 - Optimizing OpenCV Polygon Mask Generation
**Learning:** In instance segmentation post-processing, constructing a binary mask by creating a full-image size zero array `np.zeros((H, W))` for *every* bounding box before copying out the crop causes enormous O(N * H * W) memory overhead and slows down inference severely when leaf counts are high.
**Action:** When filling polygons using `cv2.fillPoly` for bounding box masks, always initialize a zero array exactly matched to the crop dimensions `np.zeros((y2 - y1, x2 - x1))` and shift the polygon coordinates to local crop-relative space (`pts[:, 0] -= x1`) prior to drawing.
