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
