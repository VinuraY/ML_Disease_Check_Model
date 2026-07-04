import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    import timm
except ImportError:
    timm = None

# Target Classes as defined in the prompt
TARGET_CLASSES = [
    # Deficiencies
    "Nitrogen Deficiency",
    "Phosphorus Deficiency",
    "Potassium Deficiency",
    "Calcium Deficiency",
    "Magnesium Deficiency",

    # Diseases
    "Downy Mildew",
    "Bacterial Leaf Spot",
    "Bottom Rot",
    "Gray Mold / Botrytis",
    "Powdery Mildew",
    "Lettuce Mosaic Virus",

    # Physiological
    "Tipburn",
    "Bolting Stress",

    # Baseline
    "Healthy"
]

class MultiLabelFocalLoss(nn.Module):
    """
    Multi-label focal loss to handle class imbalance and small datasets.
    """
    def __init__(self, alpha=0.25, gamma=2.0, reduction='mean'):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, inputs, targets):
        bce_loss = F.binary_cross_entropy_with_logits(inputs, targets, reduction='none')
        pt = torch.exp(-bce_loss)
        focal_loss = self.alpha * (1 - pt) ** self.gamma * bce_loss

        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        else:
            return focal_loss

class PerLeafDiagnoser(nn.Module):
    """
    Stage 2: Per-Leaf Diagnosis using ConvNeXt-V2 / EfficientNetV2-L.
    Includes Energy-based OOD scoring for the 'Unknown' meta-class.
    """
    def __init__(self, model_name='convnextv2_base', num_classes=len(TARGET_CLASSES), pretrained=True):
        super().__init__()
        if timm is None:
            raise ImportError("Please install timm to use PerLeafDiagnoser (pip install timm)")

        self.num_classes = num_classes
        self.classes = TARGET_CLASSES

        # Backbone: ImageNet-pretrained, fine-tuned via transfer learning
        # By default timm returns the unpooled features if num_classes=0
        self.backbone = timm.create_model(model_name, pretrained=pretrained, num_classes=0, global_pool='avg')

        # Determine in_features dynamically by passing a dummy tensor
        dummy_input = torch.randn(1, 3, 224, 224)
        with torch.no_grad():
            dummy_out = self.backbone(dummy_input)
        in_features = dummy_out.shape[1]

        # Head: Multi-label sigmoid output layer (independent thresholds, no softmax)
        self.head = nn.Linear(in_features, num_classes)

        # OOD Energy thresholds (would typically be calibrated on a validation set)
        self.ood_energy_threshold = -15.0  # Dummy threshold, tune per deployment

    def forward(self, x):
        """
        Forward pass.
        Returns logits, which should be passed through sigmoid for probabilities.
        """
        features = self.backbone(x)
        logits = self.head(features)
        return logits, features

    def predict(self, x, class_thresholds=None):
        """
        Inference method to get predictions and check for Unknown conditions.

        Args:
            x (torch.Tensor): Image tensor (B, C, H, W)
            class_thresholds (dict or float): Minimum confidence thresholds per class.

        Returns:
            list of dicts containing ranked condition lists and OOD flags.
        """
        logits, _ = self.forward(x)
        probs = torch.sigmoid(logits)

        # Energy-based OOD scoring
        # Energy = -T * logsumexp(logits / T)
        # Assuming T=1 for simplicity in deployment
        energy_scores = -torch.logsumexp(logits, dim=1)

        batch_results = []
        for i in range(probs.size(0)):
            p = probs[i]
            energy = energy_scores[i].item()
            is_ood = energy > self.ood_energy_threshold

            conditions = []
            for j in range(self.num_classes):
                thresh = class_thresholds.get(self.classes[j], 0.5) if isinstance(class_thresholds, dict) else (class_thresholds or 0.5)
                if p[j].item() >= thresh:
                    conditions.append({
                        "condition": self.classes[j],
                        "confidence": p[j].item()
                    })

            # Sort by confidence
            conditions.sort(key=lambda x: x['confidence'], reverse=True)

            result = {
                "conditions": conditions,
                "is_unknown": is_ood,
                "energy_score": energy
            }
            batch_results.append(result)

        return batch_results
