import argparse
from pathlib import Path

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from utils import DEFAULT_DATA_PATH, DEFAULT_MODEL_PATH, load_dataset, split_features_target


def build_preprocessor(features: pd.DataFrame) -> ColumnTransformer:
    numeric_features = features.select_dtypes(include=["number"]).columns.tolist()
    categorical_features = features.select_dtypes(exclude=["number"]).columns.tolist()

    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, numeric_features),
            ("categorical", categorical_pipeline, categorical_features),
        ]
    )


def build_models(preprocessor: ColumnTransformer) -> dict[str, Pipeline]:
    return {
        "logistic_regression": Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                ("classifier", LogisticRegression(max_iter=1000, class_weight="balanced")),
            ]
        ),
        "random_forest": Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                (
                    "classifier",
                    RandomForestClassifier(
                        n_estimators=200,
                        random_state=42,
                        class_weight="balanced",
                    ),
                ),
            ]
        ),
    }


def train(data_path: str | Path, model_path: str | Path) -> Pipeline:
    data = load_dataset(data_path)
    features, target = split_features_target(data)

    stratify = target if target.value_counts().min() >= 2 else None
    x_train, x_test, y_train, y_test = train_test_split(
        features,
        target,
        test_size=0.25,
        random_state=42,
        stratify=stratify,
    )

    models = build_models(build_preprocessor(features))
    results = {}
    best_model_name = ""
    best_accuracy = -1.0

    for name, model in models.items():
        model.fit(x_train, y_train)
        predictions = model.predict(x_test)
        accuracy = accuracy_score(y_test, predictions)
        results[name] = accuracy

        print(f"\n{name}")
        print(f"Accuracy: {accuracy:.3f}")
        print("Classification report:")
        print(classification_report(y_test, predictions, zero_division=0))
        print("Confusion matrix:")
        print(confusion_matrix(y_test, predictions))

        if accuracy > best_accuracy:
            best_accuracy = accuracy
            best_model_name = name

    best_model = models[best_model_name]
    output_path = Path(model_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_model, output_path)

    print("\nModel comparison:")
    for name, accuracy in results.items():
        print(f"- {name}: {accuracy:.3f}")
    print(f"\nSaved best model '{best_model_name}' to {output_path}")
    return best_model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train an accident severity classifier.")
    parser.add_argument("--data", default=str(DEFAULT_DATA_PATH), help="Path to CSV dataset.")
    parser.add_argument("--model", default=str(DEFAULT_MODEL_PATH), help="Output model path.")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    train(args.data, args.model)
