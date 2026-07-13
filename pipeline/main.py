import cv2
import torch
import numpy as np
from models.segmentation import LeafSegmenter
from models.classification import PerLeafDiagnoser, TARGET_CLASSES
from utils.remediation import get_remediation
from utils.explainability import Explainer
from torchvision import transforms

class LettucePipeline:
    """
    Ties together Stage 1 (Segmentation), Stage 2 (Classification),
    OOD detection, Grad-CAM, and the Remediation Engine.
    """
    def __init__(self, device='cpu'):
        self.device = device

        # Stage 1
        self.segmenter = LeafSegmenter(model_path='yolov8n-seg.pt', device=self.device)

        # Stage 2
        self.diagnoser = PerLeafDiagnoser().to(self.device)
        self.diagnoser.eval()

        # We need to map TARGET_CLASSES string to index for Grad-CAM
        self.class_to_idx = {cls: idx for idx, cls in enumerate(TARGET_CLASSES)}

        # Explainability
        # Accessing the last convolutional layer of ConvNeXt-V2 base from timm
        # Structure depends on the specific timm model. Usually it's stages[-1]
        try:
            target_layer = self.diagnoser.backbone.stages[-1].blocks[-1]
            self.explainer = Explainer(model=self.diagnoser, target_layer=target_layer)
        except Exception as e:
            print(f"Warning: Could not automatically hook Grad-CAM to model backbone: {e}")
            self.explainer = None

        # Preprocessing transforms for classification
        self.transform = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])

    def _preprocess_image(self, image_bgr):
        """
        Applies CLAHE contrast correction and converts to RGB.
        """
        lab = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
        cl = clahe.apply(l)
        limg = cv2.merge((cl,a,b))
        rgb_img = cv2.cvtColor(limg, cv2.COLOR_LAB2RGB)
        return rgb_img

    def run_inference(self, image_bgr, sensor_data=None):
        """
        Runs the full pipeline on a single frame.

        Args:
            image_bgr (np.ndarray): The input image from the camera.
            sensor_data (dict): Optional dict containing environmental data (pH, EC, etc.)

        Returns:
            dict: Plant-level report aggregating per-leaf results.
        """
        if sensor_data is None:
            sensor_data = {}

        report = {
            "num_leaves_detected": 0,
            "leaf_reports": []
        }

        # Stage 1: Segmentation
        leaf_regions = self.segmenter.process_image(image_bgr)
        report["num_leaves_detected"] = len(leaf_regions)

        valid_leaves = []
        input_tensors = []

        for leaf in leaf_regions:
            crop_bgr = leaf['crop']
            # Only process if crop is valid
            if crop_bgr.size == 0:
                continue

            crop_rgb = self._preprocess_image(crop_bgr)

            # Prepare tensor for Stage 2
            input_tensor = self.transform(crop_rgb)
            valid_leaves.append(leaf)
            input_tensors.append(input_tensor)

        if valid_leaves:
            batched_input = torch.stack(input_tensors).to(self.device)

            # Stage 2: Diagnosis & OOD
            with torch.no_grad():
                # We specify different thresholds per class here based on expected distribution/severity
                class_thresholds = {
                    "Nitrogen Deficiency": 0.45,
                    "Phosphorus Deficiency": 0.45,
                    "Potassium Deficiency": 0.5,
                    "Calcium Deficiency": 0.4, # More critical for lettuce (tipburn proxy)
                    "Magnesium Deficiency": 0.5,
                    "Downy Mildew": 0.6,      # Higher threshold for diseases to avoid false positives
                    "Bacterial Leaf Spot": 0.6,
                    "Bottom Rot": 0.6,
                    "Gray Mold / Botrytis": 0.65,
                    "Powdery Mildew": 0.6,
                    "Lettuce Mosaic Virus": 0.7, # High consequence, needs high confidence
                    "Tipburn": 0.55,
                    "Bolting Stress": 0.6,
                    "Healthy": 0.7 # High bar to declare completely healthy
                }
                batch_results = self.diagnoser.predict(batched_input, class_thresholds=class_thresholds)

            for i, leaf in enumerate(valid_leaves):
                results = batch_results[i]
                crop_bgr = leaf['crop']
                # Recreate individual tensor for Grad-CAM
                input_tensor = input_tensors[i].unsqueeze(0).to(self.device)

                leaf_report = {
                    "box": leaf['box'],
                    "is_unknown": results["is_unknown"],
                    "energy_score": results["energy_score"],
                    "diagnoses": []
                }

                if results["is_unknown"]:
                    leaf_report["diagnoses"].append({
                        "condition": "Unknown / Unrecognized condition",
                        "action": "Unrecognized condition detected. Recommend manual inspection and image logging for retraining.",
                        "sensor_checks": []
                    })
                else:
                    for cond in results["conditions"]:
                        cond_name = cond['condition']
                        remediation = get_remediation(cond_name)

                        diag_info = {
                            "condition": cond_name,
                            "confidence": cond['confidence'],
                            "action": remediation['action'],
                            "sensor_checks": remediation['sensor_checks']
                        }

                        # Explainability (Grad-CAM)
                        if self.explainer:
                            class_idx = self.class_to_idx[cond_name]
                            # We need gradients for Grad-CAM, so we run a forward pass with grad enabled inside explainer
                            overlay = self.explainer.generate_overlay(input_tensor, crop_bgr, class_idx)
                            diag_info["gradcam_overlay"] = overlay # In a real system, might base64 encode or save to disk

                        leaf_report["diagnoses"].append(diag_info)

                report["leaf_reports"].append(leaf_report)

        # Optional: Cross-check vision output against sensor_data here
        # E.g., if Tipburn detected but humidity is 40% (which is fine), might lower confidence

        return report

if __name__ == "__main__":
    # Quick sanity test setup
    pipeline = LettucePipeline()
    dummy_img = np.zeros((480, 640, 3), dtype=np.uint8)
    # This will likely find 0 leaves, but tests the initialization
    try:
        report = pipeline.run_inference(dummy_img)
        print("Pipeline initialized and ran empty frame successfully.")
    except Exception as e:
        print(f"Pipeline test failed: {e}")
