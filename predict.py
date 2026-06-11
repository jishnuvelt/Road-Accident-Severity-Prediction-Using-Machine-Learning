import argparse
from pathlib import Path

import joblib
import pandas as pd

from utils import DEFAULT_MODEL_PATH


def predict(model_path: str | Path, input_path: str | Path) -> pd.DataFrame:
    model_file = Path(model_path)
    if not model_file.exists():
        raise FileNotFoundError(f"Model not found: {model_file}. Run src/train.py first.")

    data = pd.read_csv(input_path)
    model = joblib.load(model_file)
    data["predicted_accident_severity"] = model.predict(data)
    return data


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Predict accident severity for new records.")
    parser.add_argument("--model", default=str(DEFAULT_MODEL_PATH), help="Path to trained model.")
    parser.add_argument("--input", required=True, help="CSV file containing accident features.")
    parser.add_argument("--output", help="Optional CSV path for predictions.")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    predictions = predict(args.model, args.input)
    if args.output:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        predictions.to_csv(output_path, index=False)
        print(f"Saved predictions to {output_path}")
    else:
        print(predictions)
