import argparse
from pathlib import Path

import matplotlib.pyplot as plt

from utils import DEFAULT_DATA_PATH, DEFAULT_FIGURE_DIR, TARGET_COLUMN, load_dataset


def run_eda(data_path: str | Path, figure_dir: str | Path) -> None:
    data = load_dataset(data_path)
    output_dir = Path(figure_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("Dataset shape:", data.shape)
    print("\nMissing values:")
    print(data.isna().sum())
    print("\nSeverity distribution:")
    print(data[TARGET_COLUMN].value_counts())
    print("\nNumeric summary:")
    print(data.describe(numeric_only=True))

    severity_counts = data[TARGET_COLUMN].value_counts()
    severity_counts.plot(kind="bar", color="#4C78A8")
    plt.title("Accident Severity Distribution")
    plt.xlabel("Severity")
    plt.ylabel("Count")
    plt.tight_layout()
    plt.savefig(output_dir / "severity_distribution.png")
    plt.close()

    for column in ["weather", "road_type", "lighting", "traffic_density"]:
        if column in data.columns:
            grouped = data.groupby([column, TARGET_COLUMN]).size().unstack(fill_value=0)
            grouped.plot(kind="bar", stacked=True, figsize=(8, 5))
            plt.title(f"Accident Severity by {column.replace('_', ' ').title()}")
            plt.xlabel(column.replace("_", " ").title())
            plt.ylabel("Count")
            plt.tight_layout()
            plt.savefig(output_dir / f"severity_by_{column}.png")
            plt.close()

    print(f"\nSaved EDA charts to {output_dir}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate accident severity EDA charts.")
    parser.add_argument("--data", default=str(DEFAULT_DATA_PATH), help="Path to CSV dataset.")
    parser.add_argument("--figures", default=str(DEFAULT_FIGURE_DIR), help="Output chart directory.")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_eda(args.data, args.figures)
