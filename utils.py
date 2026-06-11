from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_PATH = PROJECT_ROOT / "data" / "raw" / "sample_accidents.csv"
DEFAULT_MODEL_PATH = PROJECT_ROOT / "models" / "accident_severity_model.joblib"
DEFAULT_FIGURE_DIR = PROJECT_ROOT / "reports" / "figures"
TARGET_COLUMN = "accident_severity"


def load_dataset(path: str | Path = DEFAULT_DATA_PATH) -> pd.DataFrame:
    data_path = Path(path)
    if not data_path.exists():
        raise FileNotFoundError(f"Dataset not found: {data_path}")
    return pd.read_csv(data_path)


def split_features_target(data: pd.DataFrame, target_column: str = TARGET_COLUMN):
    if target_column not in data.columns:
        raise ValueError(f"Target column '{target_column}' not found in dataset.")
    features = data.drop(columns=[target_column])
    target = data[target_column]
    return features, target
