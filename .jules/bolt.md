## 2024-05-18 - Model Batching Overhead
**Learning:** PyTorch models natively support batched inference, but the overhead of setting up tensors sequentially in a loop inside inference pipelines can cause significant delays.
**Action:** When a loop iterates to process individual items using a PyTorch model (or similar batched-capable ML library), always look for opportunities to stack items (`torch.stack()`) and run a single batched inference call.
