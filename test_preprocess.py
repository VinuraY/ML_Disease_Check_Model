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
