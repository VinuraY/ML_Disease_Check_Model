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
