import numpy as np
from pipeline.main import LettucePipeline

# Mock YOLO model for segmenter
class MockSegmenter:
    def process_image(self, img):
        # return two dummy leaves
        return [
            {'crop': np.zeros((100, 100, 3), dtype=np.uint8), 'box': [0, 0, 100, 100]},
            {'crop': np.zeros((100, 100, 3), dtype=np.uint8), 'box': [100, 100, 200, 200]},
        ]

pipeline = LettucePipeline()
pipeline.segmenter.process_image = MockSegmenter().process_image

dummy_img = np.zeros((480, 640, 3), dtype=np.uint8)
report = pipeline.run_inference(dummy_img)
print("Detected leaves:", report['num_leaves_detected'])
print("Report leaves:", len(report['leaf_reports']))
