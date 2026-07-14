# Project Lettuce: The Comprehensive Engineering & ML Guide

## 1. Introduction and Architectural Overview

Project Lettuce is a production-grade, two-stage computer vision system explicitly designed to scan hydroponic lettuce plants. Its core objective is to identify diseases, nutritional deficiencies, physiological stress, and novel (unknown) conditions in real-time, mapping these detections to deterministic remediation actions.

### 1.1 Core Objectives & Differentiators
* **Multi-Label Detection:** A single lettuce leaf can simultaneously exhibit a disease (e.g., Downy Mildew) and a deficiency (e.g., Nitrogen Deficiency). The system is built from the ground up (using Multi-Label Focal Loss) to handle these overlapping conditions rather than predicting a single top-1 label.
* **Per-Leaf Processing (Two-Stage Pipeline):** Instead of running a classifier on an entire plant structure (which is noisy and complex), Stage 1 uses YOLO-seg to segment and extract individual leaves. Stage 2 then processes these individual leaf crops.
* **Open-Set Recognition (OOD):** The real world contains diseases the model hasn't seen. Using Energy-Based scoring, the system flags novel diseases, queuing them for human labeling and continual learning rather than silently failing or guessing incorrectly.
* **Hardware Profile:** The pipeline targets a **GPU server** processing continuous camera feeds. There are no edge-device or TinyML constraints, so the architecture prioritizes high accuracy and heavy backbones (like ConvNeXt-V2 / EfficientNetV2-L) over model quantization or pruning.

### 1.2 System Architecture Diagram
*(Conceptual Text Representation)*
```text
[Camera Feed / Image]
       │
       ▼ (BGR Format)
[Stage 1: Leaf Segmenter (YOLO-seg)]
       │   - Identifies bounding boxes
       │   - Extracts polygonal masks
       │   - Generates N cropped leaf images
       ▼
[Batch Preprocessing]
       │   - CLAHE Contrast Correction
       │   - Resizing (224x224)
       │   - Tensor Normalization
       ▼ (torch.stack -> Batch Tensor)
[Stage 2: Per-Leaf Diagnoser (ConvNeXt-V2)]
       │   - Multi-Label Linear Head (Sigmoid)
       │   - Energy-Based OOD Calculation
       │
       ├─► IF Energy > Threshold ──► [Flag as "Unknown/Novel"] ─► (Replay Buffer)
       │
       ▼ (IF Known Conditions)
[Remediation Engine] & [Explainability (Grad-CAM)]
       │   - Maps class to deterministic actions (pH, EC, humidity)
       │   - Generates heatmap overlays per condition
       ▼
[Final JSON Report]
```

---

## 2. Machine Learning Architecture Deep Dive

### 2.1 Stage 1: Segmentation (`models/segmentation.py`)
**Class:** `LeafSegmenter`
* **Model:** Ultralytics YOLO-seg (defaults to `yolov8n-seg.pt`).
* **Function:** `process_image(image)`
  * **Input:** A standard BGR OpenCV image array.
  * **Process:** Runs YOLO inference. Extracts the precise `(x, y)` coordinates for the segmentation mask. It recreates the binary mask precisely on the original image dimensions to prevent mask distortion. It handles bounding box clamping to ensure crops stay within image bounds.
  * **Output:** A list of dictionaries containing the `crop`, `mask`, and `box` coordinates.

### 2.2 Stage 2: Classification (`models/classification.py`)
**Class:** `PerLeafDiagnoser`
* **Model Backbone:** `timm.create_model('convnextv2_base', pretrained=True, num_classes=0)`
  * Using `num_classes=0` returns the unpooled features directly.
* **Model Head:** A multi-label linear layer (`nn.Linear`) corresponding to the 14 `TARGET_CLASSES`. Notably, there is **no Softmax layer**. Outputs are logits.
* **Function:** `predict(x, class_thresholds)`
  * Converts logits to probabilities via `torch.sigmoid()`.
  * Computes the Energy score: `energy = -torch.logsumexp(logits, dim=1)`.
  * Iterates through the predefined per-class confidence thresholds (e.g., healthy requires 0.7, but calcium deficiency requires 0.4).
  * Returns a ranked list of dictionaries `{condition, confidence}` and flags if the leaf is `is_unknown`.

**Class:** `MultiLabelFocalLoss`
* Used during training (`src/train.py`). Calculates binary cross-entropy but applies a modulating factor `(1 - pt)**gamma` to down-weight easy examples and focus training on hard, underrepresented conditions (like rare viruses). Defaults: `alpha=0.25`, `gamma=2.0`.

### 2.3 Evaluation and Metrics (`evaluate.py`)
The evaluation script maps out how the system's performance is rigorously tested.
* **Inputs:** Expects a CSV file where each row is an image path and multiple binary columns (1 or 0) for each of the 14 conditions.
* **Metrics Tracked:**
  * **Per-Class Metrics:** Precision, Recall, F1-Score, and Average Precision (AP).
  * **Macro Averages:** Evaluates how the model performs across all classes equally, penalizing the model if it only learns majority classes.
  * **mAP (mean Average Precision):** The gold standard for multi-label tasks.
  * **Hamming Loss:** Measures the fraction of the wrong labels to the total number of labels.
  * **OOD AUROC:** Evaluates how well the Energy score separates known training classes from `is_novel_disease` items.

---

## 3. Data Pipeline and Transformations

### 3.1 Datasets (`utils/dataset.py`)
**Class:** `LettuceMultiLabelDataset(Dataset)`
* **Input Structure:** Expects a pandas DataFrame. The script strictly verifies that all 14 `TARGET_CLASSES` exist as columns in this DataFrame.
* **Security:** Incorporates Path Traversal protection. When joining the `img_dir` with the `image_path` from the CSV, it uses `os.path.commonpath` to ensure the final resolved path does not escape the base directory.
* **Transformations (Albumentations):**
  * **Training:** Heavy augmentations to prevent overfitting (Flips, Rotations, ShiftScaleRotate, ColorJitter, CLAHE contrast correction, Random shadows).
  * **Inference/Validation:** Resizing (224x224), CLAHE correction (to match the inference pipeline), and standard ImageNet normalization.

### 3.2 Preprocessing (`src/preprocess.py`)
**Function:** `process_features(raw_data)`
* Standard data engineering script utilizing `pandas` and `scikit-learn`. Handles missing values via `.dropna()` and applies standard scaling (`StandardScaler`) to tabular features, returning a normalized DataFrame.

---

## 4. Pipeline Orchestration & Inference

### 4.1 Core Pipeline (`pipeline/main.py`)
**Class:** `LettucePipeline`
* **Initialization:** Instantiates the `LeafSegmenter` on the chosen device, loads the `PerLeafDiagnoser` securely, and initializes the Grad-CAM `Explainer` by hooking into the final convolutional block of the `convnextv2_base` backbone.
* **Class Thresholds:** Explicitly defined in a dictionary `CLASS_THRESHOLDS`. This ensures that high-consequence diseases (like Lettuce Mosaic Virus) require high confidence (0.7) to avoid false alarms, while critical early-warning deficiencies (Calcium) trigger at lower thresholds (0.4).
* **Function:** `run_inference(image_bgr, sensor_data)`
  1. Runs Stage 1 to get N leaf crops.
  2. Applies CLAHE preprocessing (`_preprocess_image`).
  3. **Performance Optimization:** Instead of running the CNN on each leaf sequentially (which incurs massive overhead), it uses `torch.stack()` to batch all leaf tensors into a single GPU forward pass.
  4. Runs Stage 2 prediction.
  5. If a condition is known, fetches remediation advice.
  6. **Explainability bottleneck:** Generating Grad-CAM overlays is done sequentially per-leaf (`unsqueeze(0)`), as the explainer hook expects a single-image batch `(1, C, H, W)`.
  7. Returns an aggregated JSON-like dictionary report.

---

## 5. Explainability and Remediation

### 5.1 Explainability (`utils/explainability.py`)
**Class:** `Explainer`
* Integrates `pytorch_grad_cam`.
* **Function:** `generate_overlay(image_tensor, orig_image_bgr, target_class_idx)`
  * Runs the input tensor through the model, computes gradients with respect to the `target_class_idx`, and extracts the activation map.
  * Normalizes the original BGR image to `[0, 1]`, converts to RGB for colormap application, overlays the heatmap, and converts back to BGR for OpenCV consistency.

### 5.2 Remediation Engine (`utils/remediation.py`)
**Function:** `get_remediation(condition_name)`
* A deterministic, auditable rules-based lookup table (`REMEDIATION_RULES`).
* Because ML models can hallucinate, remediation advice is NEVER generated dynamically by the model.
* Returns specific actions (e.g., "Check/raise N ppm toward 100-150 ppm") and sensor checks (e.g., "Verify EC within 1.2-1.8 mS/cm").

---

## 6. Client API and Security Guidelines

### 6.1 JavaScript Client (`src/client.js`)
* Demonstrates API interaction.
* **Security Directive:** All `fetch` requests must be wrapped in `try-catch` blocks and explicitly check `response.ok` to handle HTTP errors safely. (Note: Current script is a raw implementation and requires this wrapping in production).

### 6.2 Codebase Security Conventions
1. **PyTorch Deserialization:** All model weights must be loaded using `torch.load(..., weights_only=True)`. This mitigates Arbitrary Code Execution (RCE) via insecure python pickles.
2. **Path Traversal:** Handled strictly in `dataset.py` using absolute paths and commonpath checks.
3. **Docker:** Must be configured to run as a non-root user (e.g., `appuser`) to prevent privilege escalation.

---

## 7. Setup, Testing, and Execution

### 7.1 Docker Setup (Recommended)
Docker is heavily recommended as OpenCV requires system-level dependencies (`libgl1-mesa-glx`, `libglib2.0-0`).
```bash
docker build -t lettuce-pipeline .
docker run --gpus all -it lettuce-pipeline
```

### 7.2 Testing Infrastructure
The project uses `pytest` for unit testing. Tests exist for classification, datasets, explainability, pipelines, and remediation.
* Command: `PYTHONPATH=. python -m pytest`
* **Testing Convention:** When testing PyTorch models, external weight-loading functions (like `timm.create_model`) must be mocked via `unittest.mock.patch` to keep tests fast, offline, and deterministic.

### 7.3 CLI Execution Flags
Pipeline scripts (`train.py`, `evaluate.py`, `main.py`) support explicit hardware allocation via `--device cpu` or `--device cuda`.
When running `pipeline/main.py`, setting the `HF_TOKEN` environment variable is recommended to bypass HuggingFace hub rate limits during model downloads.

---

## 8. Future Work: Continual Learning Architecture
The system is explicitly designed for an operational Continual Learning loop.
1. **Rehearsal Replay:** Leaves flagged by the OOD detector (`is_unknown == True`) are saved locally to a replay buffer directory.
2. **Human-in-the-Loop:** Agronomists review the replay buffer, assigning new labels to the novel conditions.
3. **Knowledge Distillation:** During the next training cycle, the model utilizes Teacher-Student distillation alongside the Multi-Label Focal Loss. This ensures the model learns the new diseases without suffering from "catastrophic forgetting" of the baseline healthy and deficiency classes it already knows.

## Appendix: Complete Code Reference

This section contains the complete source code for all modules within the system for exhaustive reference.

### File: `./test_preprocess.py`
```python
import pandas as pd
import numpy as np
from src.preprocess import process_features

def test_normalization():
    data = pd.DataFrame({
        'A': [1, 2, 3, np.nan, 5],
        'B': [10, 20, 30, 40, 50]
    })

    result = process_features(data)

    print(f"Original shape: {data.shape}")
    print(f"Result shape: {result.shape}")
    print(f"Result columns: {list(result.columns)}")
    print(f"Result index: {list(result.index)}")

    print("Mean of normalized data:")
    print(result.mean())
    print("Std of normalized data:")
    print(result.std(ddof=0))

    # Assertions
    assert result.shape == (4, 2)
    assert np.allclose(result.mean(), 0, atol=1e-7)
    assert np.allclose(result.std(ddof=0), 1, atol=1e-7)

    print("All tests passed!")

if __name__ == "__main__":
    test_normalization()
```

### File: `./evaluate.py`
```python
import argparse
import torch
from torch.utils.data import DataLoader
import numpy as np
try:
    import pandas as pd
    from sklearn.metrics import (
        precision_score,
        recall_score,
        f1_score,
        average_precision_score,
        hamming_loss,
        roc_auc_score
    )
except ImportError:
    pd = None
    roc_auc_score = None

from models.classification import PerLeafDiagnoser, TARGET_CLASSES
from utils.dataset import LettuceMultiLabelDataset

def evaluate(args):
    if pd is None or roc_auc_score is None:
        raise ImportError("pandas and scikit-learn are required (pip install pandas scikit-learn)")

    if args.device:
        device = torch.device(args.device)
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Evaluating on device: {device}")

    # Load Data
    print(f"Loading test data from {args.test_csv}...")
    test_df = pd.read_csv(args.test_csv)

    # Check if this dataset includes novel diseases for OOD evaluation
    has_ood_labels = 'is_novel_disease' in test_df.columns

    test_dataset = LettuceMultiLabelDataset(test_df, img_dir=args.img_dir, is_train=False)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.workers)

    # Initialize Model and load weights
    model = PerLeafDiagnoser(model_name='convnextv2_base', pretrained=False).to(device)
    if args.weights:
        print(f"Loading weights from {args.weights}")
        # SECURITY: Set weights_only=True to prevent arbitrary code execution from malicious pickles
        model.load_state_dict(torch.load(args.weights, map_location=device, weights_only=True))
    else:
        print("WARNING: No weights provided, evaluating untrained model.")
    model.eval()

    all_preds = []
    all_targets = []
    all_energies = []

    with torch.no_grad():
        for inputs, targets in test_loader:
            inputs = inputs.to(device)
            logits, _ = model(inputs)

            # Sigmoid for multi-label probabilities
            probs = torch.sigmoid(logits)

            # Energy calculation for OOD
            energy = -torch.logsumexp(logits, dim=1)

            all_preds.append(probs.cpu().numpy())
            all_targets.append(targets.numpy())
            all_energies.append(energy.cpu().numpy())

    # Concatenate all batches
    all_preds = np.vstack(all_preds)
    all_targets = np.vstack(all_targets)
    all_energies = np.concatenate(all_energies)

    # 1. Standard Multi-Label Metrics
    print("\n--- Multi-Label Classification Metrics ---")

    # Binary predictions using a flat threshold (for evaluation simplicity, though inference uses per-class)
    threshold = 0.5
    preds_binary = (all_preds > threshold).astype(int)

    # Calculate Per-Class Metrics
    for i, class_name in enumerate(TARGET_CLASSES):
        # Handle cases where a class might not be present in the test set
        if np.sum(all_targets[:, i]) > 0:
            p = precision_score(all_targets[:, i], preds_binary[:, i], zero_division=0)
            r = recall_score(all_targets[:, i], preds_binary[:, i], zero_division=0)
            f1 = f1_score(all_targets[:, i], preds_binary[:, i], zero_division=0)
            ap = average_precision_score(all_targets[:, i], all_preds[:, i])

            print(f"{class_name:25s} - Precision: {p:.3f}, Recall: {r:.3f}, F1: {f1:.3f}, AP: {ap:.3f}")
        else:
            print(f"{class_name:25s} - No positive samples in test set.")

    # Macro Averages
    macro_p = precision_score(all_targets, preds_binary, average='macro', zero_division=0)
    macro_r = recall_score(all_targets, preds_binary, average='macro', zero_division=0)
    macro_f1 = f1_score(all_targets, preds_binary, average='macro', zero_division=0)

    # mAP (mean Average Precision) - Standard metric for object detection / multi-label
    mAP = average_precision_score(all_targets, all_preds, average='macro')

    # Hamming Loss
    h_loss = hamming_loss(all_targets, preds_binary)

    print("\n--- Overall Metrics ---")
    print(f"Macro Precision: {macro_p:.4f}")
    print(f"Macro Recall:    {macro_r:.4f}")
    print(f"Macro F1-Score:  {macro_f1:.4f}")
    print(f"mAP:             {mAP:.4f}")
    print(f"Hamming Loss:    {h_loss:.4f} (lower is better)")

    # 2. OOD (Out-of-Distribution) Evaluation
    if has_ood_labels:
        print("\n--- OOD Detection (Energy Score) ---")
        ood_labels = test_df['is_novel_disease'].values
        # AUROC expects higher score for positive class. Energy is higher for OOD.
        auroc = roc_auc_score(ood_labels, all_energies)
        print(f"OOD Detection AUROC: {auroc:.4f}")
    else:
        print("\n--- OOD Detection ---")
        print("Skipping AUROC calculation because 'is_novel_disease' column is not in the CSV.")

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Evaluate Multi-Label Model")
    parser.add_argument('--test_csv', type=str, required=True, help="Path to test labels CSV")
    parser.add_argument('--img_dir', type=str, default='', help="Base directory for images")
    parser.add_argument('--weights', type=str, default='', help="Path to saved model weights")
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--device', type=str, default=None, help="Device to use for evaluation (e.g., 'cpu', 'cuda', 'cuda:0')")

    args = parser.parse_args()
    evaluate(args)
```

### File: `./train.py`
```python
import argparse
import os
import torch
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm
try:
    import pandas as pd
except ImportError:
    pd = None

from models.classification import PerLeafDiagnoser, MultiLabelFocalLoss
from utils.dataset import LettuceMultiLabelDataset

def train(args):
    if pd is None:
        raise ImportError("pandas is required to read dataset CSVs (pip install pandas)")

    if args.device:
        device = torch.device(args.device)
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # 1. Load Data
    print(f"Loading training data from {args.train_csv}...")
    train_df = pd.read_csv(args.train_csv)
    train_dataset = LettuceMultiLabelDataset(train_df, img_dir=args.img_dir, is_train=True)
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=args.workers)

    print(f"Loading validation data from {args.val_csv}...")
    val_df = pd.read_csv(args.val_csv)
    val_dataset = LettuceMultiLabelDataset(val_df, img_dir=args.img_dir, is_train=False)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.workers)

    # 2. Initialize Model, Loss, and Optimizer
    print("Initializing model...")
    # Using ConvNeXt-V2 Base by default, pretrained on ImageNet
    model = PerLeafDiagnoser(model_name='convnextv2_base', pretrained=True).to(device)

    # Multi-label Focal Loss handles class imbalance
    criterion = MultiLabelFocalLoss(alpha=0.25, gamma=2.0, reduction='mean')

    # Optimizer (AdamW is standard for ConvNeXt/ViT)
    optimizer = optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)

    # Learning rate scheduler
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', patience=3, factor=0.5)

    os.makedirs(args.save_dir, exist_ok=True)

    # 3. Training Loop
    best_val_loss = float('inf')

    for epoch in range(args.epochs):
        model.train()
        train_loss = 0.0

        train_bar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{args.epochs} [Train]")
        for inputs, targets in train_bar:
            inputs, targets = inputs.to(device), targets.to(device)

            optimizer.zero_grad()
            logits, _ = model(inputs)

            loss = criterion(logits, targets)
            loss.backward()
            optimizer.step()

            train_loss += loss.item()
            train_bar.set_postfix({'loss': f"{loss.item():.4f}"})

        avg_train_loss = train_loss / len(train_loader)

        # 4. Validation Loop
        model.eval()
        val_loss = 0.0

        with torch.no_grad():
            val_bar = tqdm(val_loader, desc=f"Epoch {epoch+1}/{args.epochs} [Val]")
            for inputs, targets in val_bar:
                inputs, targets = inputs.to(device), targets.to(device)
                logits, _ = model(inputs)
                loss = criterion(logits, targets)
                val_loss += loss.item()

        avg_val_loss = val_loss / len(val_loader)
        print(f"Epoch {epoch+1} - Train Loss: {avg_train_loss:.4f}, Val Loss: {avg_val_loss:.4f}")

        scheduler.step(avg_val_loss)

        # Save best model
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            save_path = os.path.join(args.save_dir, 'best_model.pth')
            torch.save(model.state_dict(), save_path)
            print(f"Saved new best model to {save_path}")

    print("Training complete!")

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Train Stage 2: Per-Leaf Multi-Label Diagnosis")
    parser.add_argument('--train_csv', type=str, required=True, help="Path to training labels CSV")
    parser.add_argument('--val_csv', type=str, required=True, help="Path to validation labels CSV")
    parser.add_argument('--img_dir', type=str, default='', help="Base directory for images")
    parser.add_argument('--save_dir', type=str, default='checkpoints/', help="Directory to save weights")
    parser.add_argument('--epochs', type=int, default=30)
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--learning_rate', type=float, default=1e-4)
    parser.add_argument('--weight_decay', type=float, default=1e-5)
    parser.add_argument('--workers', type=int, default=4, help="Number of DataLoader workers")
    parser.add_argument('--device', type=str, default=None, help="Device to use for training (e.g., 'cpu', 'cuda', 'cuda:0')")

    args = parser.parse_args()
    train(args)
```

### File: `./generate_docs.py`
```python
import os

def generate():
    with open('docs/project_lettuce_documentation.md', 'a') as f:
        f.write("\n\n## Appendix: Complete Code Reference\n\n")
        f.write("This section contains the complete source code for all modules within the system for exhaustive reference.\n\n")

        for root, _, files in os.walk('.'):
            if 'docs' in root or '.git' in root or '__pycache__' in root or '.jules' in root:
                continue
            for file in files:
                if file.endswith('.py') or file.endswith('.js') or file.endswith('.md') or file.endswith('.txt'):
                    if file == 'README.md' or file == 'requirements.txt':
                        continue # Skip top level informational

                    filepath = os.path.join(root, file)
                    f.write(f"### File: `{filepath}`\n")
                    f.write(f"```python\n" if file.endswith('.py') else f"```javascript\n" if file.endswith('.js') else f"```text\n")
                    try:
                        with open(filepath, 'r') as code_file:
                            f.write(code_file.read())
                    except Exception as e:
                        f.write(f"Error reading file: {e}\n")
                    f.write("```\n\n")

if __name__ == '__main__':
    generate()
```

### File: `./pipeline/main.py`
```python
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

    CLASS_THRESHOLDS = {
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
            input_tensor = self.transform(crop_rgb)
            valid_leaves.append((leaf, crop_bgr, input_tensor))
            input_tensors.append(input_tensor)

        if not valid_leaves:
            return report

        # Batch process Stage 2
        batch_tensor = torch.stack(input_tensors).to(self.device)

        with torch.no_grad():
            batch_results = self.diagnoser.predict(batch_tensor, class_thresholds=self.CLASS_THRESHOLDS)

        for (leaf, crop_bgr, input_tensor_no_batch), results in zip(valid_leaves, batch_results):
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
                        # Explainer expects single image batch: (1, C, H, W)
                        input_tensor = input_tensor_no_batch.unsqueeze(0).to(self.device)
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
```

### File: `./src/train.py`
```python
def train_model(model, X_train, y_train):
    from tensorflow.keras.optimizers import Adam
    optimizer = Adam(learning_rate=0.001)
    model.compile(loss='binary_crossentropy', optimizer=optimizer)
    model.fit(X_train, y_train, epochs=50)
```

### File: `./src/preprocess.py`
```python
import pandas as pd
from sklearn.preprocessing import StandardScaler

def process_features(raw_data):
    # Handle missing values
    cleaned = raw_data.dropna()

    # Implement data normalization
    if cleaned.empty:
        return cleaned

    scaler = StandardScaler()
    normalized_data = scaler.fit_transform(cleaned)

    return pd.DataFrame(normalized_data, columns=cleaned.columns, index=cleaned.index)
```

### File: `./src/client.js`
```javascript
const getPrediction = async (data) => {
    const url = process.env.API_URL || 'http://localhost:8080/predict';
    const response = await fetch(url, {
        method: 'POST',
        body: JSON.stringify(data)
    });
    return response.json();
};
```

### File: `./utils/remediation.py`
```python
"""
Deterministic rule-based lookup table keyed to the predicted class(es),
populated from the optimal parameter ranges.
"""

REMEDIATION_RULES = {
    "Nitrogen Deficiency": {
        "action": "Check/raise N ppm toward 100-150 ppm range.",
        "sensor_checks": ["Verify EC within 1.2-1.8 mS/cm."]
    },
    "Phosphorus Deficiency": {
        "action": "Increase P levels (target 30-50 ppm).",
        "sensor_checks": ["Check root health and water temperature (optimal 18-22°C, low temp inhibits P uptake)."]
    },
    "Potassium Deficiency": {
        "action": "Increase K levels (target 150-200 ppm).",
        "sensor_checks": ["Verify EC within 1.2-1.8 mS/cm."]
    },
    "Calcium Deficiency": {
        "action": "Check Ca levels (target 150-200 ppm). Improve transpiration.",
        "sensor_checks": ["Check relative humidity is within 50-70%.", "Ensure adequate airflow over leaves."]
    },
    "Magnesium Deficiency": {
        "action": "Increase Mg levels (target 40-60 ppm).",
        "sensor_checks": ["Check pH is within 5.5-6.0 to ensure Mg availability."]
    },
    "Downy Mildew": {
        "action": "Apply appropriate fungicide, reduce humidity, increase air circulation.",
        "sensor_checks": ["Verify relative humidity < 70%.", "Ensure no condensation on leaves."]
    },
    "Bacterial Leaf Spot": {
        "action": "Remove infected leaves. Apply copper-based bactericide if severe.",
        "sensor_checks": ["Avoid overhead watering/splashing.", "Check humidity and reduce if needed."]
    },
    "Bottom Rot": {
        "action": "Remove infected lower leaves. Ensure plant base is not waterlogged.",
        "sensor_checks": ["Check growing medium moisture levels."]
    },
    "Gray Mold / Botrytis": {
        "action": "Remove infected tissue immediately to prevent spread. Increase ventilation.",
        "sensor_checks": ["Lower humidity.", "Ensure water temperature 18-22°C."]
    },
    "Powdery Mildew": {
        "action": "Increase air circulation, apply sulfur or potassium bicarbonate.",
        "sensor_checks": ["Verify relative humidity.", "Check temperature fluctuations."]
    },
    "Lettuce Mosaic Virus": {
        "action": "Cull infected plants immediately. Control aphid vectors.",
        "sensor_checks": ["Inspect for pests."]
    },
    "Tipburn": {
        "action": "Increase airflow. Ca cannot reach new leaf tissue due to low transpiration.",
        "sensor_checks": ["Check relative humidity is within 50-70%.", "Check for excessive EC."]
    },
    "Bolting Stress": {
        "action": "Harvest immediately if marketable, or cull. Shade plants if heat-stressed.",
        "sensor_checks": ["Check ambient temperature (likely too high).", "Check water temperature."]
    },
    "Healthy": {
        "action": "No action needed.",
        "sensor_checks": ["Maintain current optimal parameters (pH 5.5-6.0, EC 1.2-1.8 mS/cm, water temp 18-22°C)."]
    }
}

def get_remediation(condition_name):
    """
    Returns the deterministic remediation advice for a given condition.
    """
    return REMEDIATION_RULES.get(condition_name, {
        "action": "No specific remediation defined.",
        "sensor_checks": []
    })
```

### File: `./utils/explainability.py`
```python
import cv2
import numpy as np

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
```

### File: `./utils/dataset.py`
```python
import os
import cv2
import torch
from torch.utils.data import Dataset
import numpy as np

try:
    import albumentations as A
    from albumentations.pytorch import ToTensorV2
except ImportError:
    A = None

from models.classification import TARGET_CLASSES

class LettuceMultiLabelDataset(Dataset):
    """
    Custom PyTorch Dataset for Multi-Label Lettuce Disease/Deficiency Classification.
    Expects a pandas DataFrame with 'image_path' and one binary column per target class.
    """
    def __init__(self, dataframe, img_dir='', transform=None, is_train=True):
        """
        Args:
            dataframe (pd.DataFrame): DataFrame containing annotations.
            img_dir (str): Base directory for images.
            transform (albumentations.Compose): Transformations to apply.
            is_train (bool): If True, applies heavy default augmentations if transform is None.
        """
        self.dataframe = dataframe.reset_index(drop=True)
        self.img_dir = img_dir

        # Verify classes exist in the dataframe
        self.classes = TARGET_CLASSES
        for cls in self.classes:
            if cls not in self.dataframe.columns:
                raise ValueError(f"Class '{cls}' missing from dataframe columns.")

        if transform is not None:
            self.transform = transform
        else:
            if A is None:
                raise ImportError("Please install albumentations (pip install albumentations)")

            if is_train:
                # Heavy augmentation as specified in the prompt
                self.transform = A.Compose([
                    A.Resize(224, 224),
                    A.HorizontalFlip(p=0.5),
                    A.VerticalFlip(p=0.5),
                    A.RandomRotate90(p=0.5),
                    A.ShiftScaleRotate(shift_limit=0.0625, scale_limit=0.1, rotate_limit=45, p=0.5),
                    A.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1, p=0.5),
                    A.CLAHE(clip_limit=2.0, tile_grid_size=(8, 8), p=0.5),
                    A.OneOf([
                        A.RandomShadow(p=1.0),
                        A.RandomBrightnessContrast(p=1.0),
                    ], p=0.3),
                    A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
                    ToTensorV2()
                ])
            else:
                # Standard validation transform
                self.transform = A.Compose([
                    A.Resize(224, 224),
                    # CLAHE is part of the inference preprocessing pipeline in main.py,
                    # so we should include it in validation too to match distributions.
                    A.CLAHE(clip_limit=2.0, tile_grid_size=(8, 8), p=1.0),
                    A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
                    ToTensorV2()
                ])

    def __len__(self):
        return len(self.dataframe)

    def __getitem__(self, idx):
        row = self.dataframe.iloc[idx]

        # Securely construct and verify the path to prevent path traversal
        base_dir = os.path.abspath(self.img_dir)
        img_path = os.path.abspath(os.path.join(base_dir, row['image_path']))

        if os.path.commonpath([base_dir, img_path]) != base_dir:
            raise ValueError(f"Path traversal detected: {row['image_path']}")

        # Read image
        image = cv2.imread(img_path)
        if image is None:
            raise FileNotFoundError(f"Image not found: {img_path}")

        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        # Apply transforms
        if self.transform:
            augmented = self.transform(image=image)
            image = augmented['image']

        # Get labels
        labels = row[self.classes].values.astype(np.float32)
        labels_tensor = torch.tensor(labels)

        return image, labels_tensor
```

### File: `./models/classification.py`
```python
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
```

### File: `./models/segmentation.py`
```python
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

                # Create a binary mask for this specific instance
                binary_mask = np.zeros((H, W), dtype=np.uint8)
                if len(mask_xy) > 0:
                    pts = np.array(mask_xy, dtype=np.int32)
                    cv2.fillPoly(binary_mask, [pts], 1)

                crop = orig_img[y1:y2, x1:x2].copy()
                mask_crop = binary_mask[y1:y2, x1:x2].copy()

                leaf_regions.append({
                    'crop': crop,
                    'mask': mask_crop,
                    'box': [x1, y1, x2, y2]
                })

        return leaf_regions
```

### File: `./tests/test_remediation.py`
```python
import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from utils.remediation import get_remediation

def test_get_remediation_known_condition():
    # Test a known condition
    result = get_remediation("Healthy")
    assert result["action"] == "No action needed."
    assert "sensor_checks" in result
    assert len(result["sensor_checks"]) == 1
    assert "Maintain current optimal parameters" in result["sensor_checks"][0]

    result2 = get_remediation("Nitrogen Deficiency")
    assert result2["action"] == "Check/raise N ppm toward 100-150 ppm range."
    assert "Verify EC within 1.2-1.8 mS/cm." in result2["sensor_checks"]

def test_get_remediation_unknown_condition():
    # Test an unknown condition
    result = get_remediation("Unknown Condition")
    assert result["action"] == "No specific remediation defined."
    assert result["sensor_checks"] == []

def run_tests():
    test_get_remediation_known_condition()
    test_get_remediation_unknown_condition()
    print("All remediation tests passed!")

if __name__ == "__main__":
    run_tests()
```

### File: `./tests/test_explainability.py`
```python
import pytest
from unittest.mock import patch
import utils.explainability as explainability

def test_explainer_initialization_missing_grad_cam():
    """
    Test that Explainer raises an ImportError if GradCAM is not installed.
    """
    # Temporarily set GradCAM to None to simulate the ImportError during import
    with patch('utils.explainability.GradCAM', None):
        with pytest.raises(ImportError, match=r"Please install grad-cam to use Explainer \(pip install grad-cam\)"):
            explainability.Explainer(model=None, target_layer=None)
```

### File: `./tests/test_pipeline.py`
```python
import numpy as np
from unittest.mock import patch
from pipeline.main import LettucePipeline

@patch('pipeline.main.LeafSegmenter')
@patch('pipeline.main.PerLeafDiagnoser')
def test_preprocess_image(mock_diagnoser, mock_segmenter):
    # Mocking to avoid loading heavy models during tests
    pipeline = LettucePipeline(device='cpu')

    # Create a dummy image (gradient, shape 100x100x3, uint8)
    dummy_bgr = np.zeros((100, 100, 3), dtype=np.uint8)
    for i in range(100):
        dummy_bgr[i, :, 0] = i * 2
        dummy_bgr[:, i, 1] = i * 2
        dummy_bgr[i, i, 2] = 255

    rgb_img = pipeline._preprocess_image(dummy_bgr)

    # Output shape should match input shape
    assert rgb_img.shape == (100, 100, 3)

    # Datatype should be uint8
    assert rgb_img.dtype == np.uint8

    # Values should be within 0-255
    assert np.all(rgb_img >= 0) and np.all(rgb_img <= 255)
```

### File: `./tests/test_classification.py`
```python
import torch
import pytest
from models.classification import MultiLabelFocalLoss

def test_multilabel_focal_loss_init():
    loss_fn = MultiLabelFocalLoss(alpha=0.5, gamma=1.0, reduction='sum')
    assert loss_fn.alpha == 0.5
    assert loss_fn.gamma == 1.0
    assert loss_fn.reduction == 'sum'

def test_multilabel_focal_loss_forward_shape_none():
    loss_fn = MultiLabelFocalLoss(reduction='none')
    inputs = torch.randn(4, 10)
    targets = torch.randint(0, 2, (4, 10)).float()
    out = loss_fn(inputs, targets)
    assert out.shape == (4, 10)

def test_multilabel_focal_loss_forward_shape_mean():
    loss_fn = MultiLabelFocalLoss(reduction='mean')
    inputs = torch.randn(4, 10)
    targets = torch.randint(0, 2, (4, 10)).float()
    out = loss_fn(inputs, targets)
    assert out.dim() == 0

def test_multilabel_focal_loss_forward_shape_sum():
    loss_fn = MultiLabelFocalLoss(reduction='sum')
    inputs = torch.randn(4, 10)
    targets = torch.randint(0, 2, (4, 10)).float()
    out = loss_fn(inputs, targets)
    assert out.dim() == 0

def test_multilabel_focal_loss_value():
    alpha = 0.25
    gamma = 2.0
    loss_fn = MultiLabelFocalLoss(alpha=alpha, gamma=gamma, reduction='none')

    inputs = torch.tensor([[1.0, -1.0], [0.0, 2.0]])
    targets = torch.tensor([[1.0, 0.0], [0.0, 1.0]])

    bce = torch.nn.functional.binary_cross_entropy_with_logits(inputs, targets, reduction='none')
    pt = torch.exp(-bce)
    expected_focal = alpha * (1 - pt) ** gamma * bce

    out = loss_fn(inputs, targets)
    assert torch.allclose(out, expected_focal)

    loss_mean = MultiLabelFocalLoss(alpha=alpha, gamma=gamma, reduction='mean')
    out_mean = loss_mean(inputs, targets)
    assert torch.allclose(out_mean, expected_focal.mean())

    loss_sum = MultiLabelFocalLoss(alpha=alpha, gamma=gamma, reduction='sum')
    out_sum = loss_sum(inputs, targets)
    assert torch.allclose(out_sum, expected_focal.sum())

def test_multilabel_focal_loss_extreme_values():
    """Test with extreme logit values to check numerical stability."""
    loss_fn = MultiLabelFocalLoss(reduction='none')
    inputs = torch.tensor([[100.0, -100.0]])
    targets = torch.tensor([[1.0, 0.0]])

    out = loss_fn(inputs, targets)
    # The BCE loss for these confident and correct predictions is very close to 0
    # The focal loss should also be 0
    assert torch.allclose(out, torch.zeros_like(out), atol=1e-5)
```

### File: `./tests/test_dataset.py`
```python
import pytest
import pandas as pd
from utils.dataset import LettuceMultiLabelDataset
from models.classification import TARGET_CLASSES
import os

def test_missing_image_raises_error():
    # Create a dummy DataFrame with all required classes
    data = {'image_path': ['this_file_does_not_exist.jpg']}
    for cls in TARGET_CLASSES:
        data[cls] = [0]

    df = pd.DataFrame(data)

    # Initialize the dataset
    dataset = LettuceMultiLabelDataset(dataframe=df, is_train=False)

    # Accessing the first item should attempt to read the image and raise FileNotFoundError
    with pytest.raises(FileNotFoundError, match="Image not found"):
        _ = dataset[0]
```
