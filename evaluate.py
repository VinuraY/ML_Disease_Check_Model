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
        # Security Fix: use weights_only=True to prevent arbitrary code execution (RCE) via insecure deserialization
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
