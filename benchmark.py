import time
import numpy as np
import torch
from pipeline.main import LettucePipeline

class MockSegmenter:
    def process_image(self, img):
        # return 16 dummy leaves
        return [{'crop': np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8), 'box': [0, 0, 100, 100]} for _ in range(16)]

pipeline = LettucePipeline()
pipeline.segmenter.process_image = MockSegmenter().process_image
# Turn off explainer for the benchmark to isolate diagnosis time (or we can just mock it)
pipeline.explainer = None

dummy_img = np.zeros((480, 640, 3), dtype=np.uint8)

# Warmup
pipeline.run_inference(dummy_img)

start = time.time()
for _ in range(10):
    pipeline.run_inference(dummy_img)
end = time.time()

print(f"Time taken for 10 iterations (16 leaves each): {end - start:.2f}s")
