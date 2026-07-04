import cv2
import numpy as np
import torch

try:
    from pytorch_grad_cam import GradCAM
    from pytorch_grad_cam.utils.image import show_cam_on_image
    from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
except ImportError:
    GradCAM = None

class Explainer:
    """
    Generates Grad-CAM overlays for detected conditions.
    """
    def __init__(self, model, target_layer):
        """
        Initializes the Grad-CAM explainer.

        Args:
            model (nn.Module): The classification model.
            target_layer (list/module): The target layer for Grad-CAM.
        """
        if GradCAM is None:
            raise ImportError("Please install grad-cam to use Explainer (pip install grad-cam)")

        self.model = model
        self.target_layer = target_layer
        self.cam = GradCAM(model=model, target_layers=[target_layer])

    def generate_overlay(self, image_tensor, orig_image_bgr, target_class_idx):
        """
        Generates a Grad-CAM overlay on the original image for a specific class.

        Args:
            image_tensor (torch.Tensor): Preprocessed image tensor (1, C, H, W).
            orig_image_bgr (np.ndarray): Original image in BGR format for visualization.
            target_class_idx (int): The index of the predicted class.

        Returns:
            np.ndarray: The image with Grad-CAM overlay applied.
        """
        targets = [ClassifierOutputTarget(target_class_idx)]

        # Generate CAM
        grayscale_cam = self.cam(input_tensor=image_tensor, targets=targets)
        grayscale_cam = grayscale_cam[0, :]

        # Normalize original image to [0, 1] for the overlay function
        img_normalized = orig_image_bgr.astype(np.float32) / 255.0

        # Convert BGR to RGB for correct colormap application
        img_rgb = cv2.cvtColor(img_normalized, cv2.COLOR_BGR2RGB)

        visualization = show_cam_on_image(img_rgb, grayscale_cam, use_rgb=True)

        # Convert back to BGR for OpenCV consistency
        visualization_bgr = cv2.cvtColor(visualization, cv2.COLOR_RGB2BGR)

        return visualization_bgr
