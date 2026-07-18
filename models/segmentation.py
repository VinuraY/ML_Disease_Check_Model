import cv2
import numpy as np
try:
    from ultralytics import YOLO
except ImportError:
    YOLO = None

class LeafSegmenter:
    """
    Stage 1: Leaf Detection & Segmentation using YOLO-seg.
    Locates and isolates each individual leaf in the frame as a separate crop/mask.
    """
    def __init__(self, model_path='yolov8n-seg.pt', confidence_threshold=0.5, device=None):
        """
        Initializes the YOLO segmentation model.
        (yolov8n-seg.pt used as default fallback, can be updated to yolov11-seg weights)
        """
        if YOLO is None:
            raise ImportError("Please install ultralytics to use LeafSegmenter (pip install ultralytics)")
        self.model = YOLO(model_path)
        if device is not None:
            self.model.to(device)
        self.confidence_threshold = confidence_threshold

    def process_image(self, image):
        """
        Runs the segmentation model on the input image.

        Args:
            image (np.ndarray): The input image (H, W, 3) in BGR format (OpenCV standard).

        Returns:
            list of dict: A list of detected leaves, each containing:
                - 'crop': The cropped image of the leaf (np.ndarray)
                - 'mask': The binary mask of the leaf in the crop (np.ndarray)
                - 'box': Bounding box coordinates [x1, y1, x2, y2]
        """
        results = self.model(image, conf=self.confidence_threshold, verbose=False)

        leaf_regions = []

        for result in results:
            if result.masks is None or result.boxes is None:
                continue

            boxes = result.boxes.xyxy.cpu().numpy()

            orig_img = result.orig_img
            H, W = orig_img.shape[:2]

            # Ultralytics can return masks in different formats; we use the xy coordinates
            # to recreate the mask exactly on the original image dimensions.
            for i, (box, mask_xy) in enumerate(zip(boxes, result.masks.xy)):
                x1, y1, x2, y2 = map(int, box[:4])

                # Clamp coordinates
                x1 = max(0, x1)
                y1 = max(0, y1)
                x2 = min(W, x2)
                y2 = min(H, y2)

                if x2 <= x1 or y2 <= y1:
                    continue

                crop_H = y2 - y1
                crop_W = x2 - x1

                # Create a binary mask for this specific instance directly in crop dimensions
                # to avoid O(N * H * W) memory allocation overhead.
                mask_crop = np.zeros((crop_H, crop_W), dtype=np.uint8)
                if len(mask_xy) > 0:
                    pts = np.array(mask_xy, dtype=np.int32)
                    # Shift coordinates to crop-relative space
                    pts[:, 0] -= x1
                    pts[:, 1] -= y1
                    cv2.fillPoly(mask_crop, [pts], 1)

                crop = orig_img[y1:y2, x1:x2].copy()

                leaf_regions.append({
                    'crop': crop,
                    'mask': mask_crop,
                    'box': [x1, y1, x2, y2]
                })

        return leaf_regions
