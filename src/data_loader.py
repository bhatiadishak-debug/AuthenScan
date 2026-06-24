import pandas as pd
import os
from src.config import DATA_RAW, DATA_PROCESSED


def load_raw_data(filename: str) -> pd.DataFrame:
    path = os.path.join(DATA_RAW, filename)
    df = pd.read_csv(path)
    print(f"Loaded {len(df)} rows from {filename}")
    return df


def save_processed(df: pd.DataFrame, filename: str):
    path = os.path.join(DATA_PROCESSED, filename)
    df.to_csv(path, index=False)
    print(f"Saved processed data to {filename}")


def load_processed(filename: str) -> pd.DataFrame:
    path = os.path.join(DATA_PROCESSED, filename)
    return pd.read_csv(path)
