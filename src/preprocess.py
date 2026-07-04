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
