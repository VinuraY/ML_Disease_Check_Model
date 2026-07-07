import cv2
import numpy as np
from pipeline.main import LettucePipeline

# Initialize the pipeline
pipeline = LettucePipeline(device='cpu')

# Create a dummy image that actually has something that might look like leaves to the segmenter
dummy_img = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)

# Add some green patches to simulate leaves
cv2.rectangle(dummy_img, (100, 100), (200, 200), (0, 255, 0), -1)
cv2.rectangle(dummy_img, (300, 300), (400, 400), (0, 255, 0), -1)

try:
    report = pipeline.run_inference(dummy_img)
    print(f"Pipeline initialized and ran frame with {report['num_leaves_detected']} leaves successfully.")
except Exception as e:
    print(f"Pipeline test failed: {e}")
