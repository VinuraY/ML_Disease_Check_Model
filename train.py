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
