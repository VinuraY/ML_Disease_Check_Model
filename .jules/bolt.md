## 2024-07-14 - Batching PyTorch Inference Loop
**Learning:** In the `pipeline/main.py` inference loop, sequentially passing single leaf crops to the `PerLeafDiagnoser` model caused severe performance overhead. We should always leverage PyTorch's native batching when multiple items need to be processed.
**Action:** Always check loop structures where a PyTorch model evaluates multiple instances. If possible, accumulate inputs into a tensor batch via `torch.stack()` or `torch.cat()` and pass them as a single tensor to the model for faster execution.
## 2024-07-14 - CLAHE Initialization Overhead

**Learning:** Repeatedly creating `cv2.createCLAHE` objects during batched image preprocessing loop operations incurs significant processing overhead. Even for single-item processing loops, caching the instantiated CV2 object leads to modest performance gains and less garbage collection overhead.

**Action:** In `LettucePipeline`, moved `self.clahe = cv2.createCLAHE(...)` to the `__init__` constructor instead of creating it inline for every single leaf crop inside the `_preprocess_image` inference loop.
