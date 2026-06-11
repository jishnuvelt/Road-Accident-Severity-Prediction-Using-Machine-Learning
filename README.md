# Road Accident Severity Prediction

Machine learning project for predicting road accident severity from historical accident records.

## Technologies

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib

## Project Structure

```text
.
+-- data/raw/sample_accidents.csv
+-- models/
+-- reports/figures/
+-- src/
|   +-- eda.py
|   +-- predict.py
|   +-- train.py
|   +-- utils.py
+-- requirements.txt
+-- README.md
```

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Run EDA

```bash
python src/eda.py
```

This prints dataset summaries and saves charts to `reports/figures/`.

## Train Models

```bash
python src/train.py
```

The training script:

- Loads accident data from `data/raw/sample_accidents.csv`
- Cleans missing values with imputers
- Encodes categorical features
- Scales numeric features
- Trains Logistic Regression and Random Forest classifiers
- Evaluates accuracy, classification report, and confusion matrix
- Saves the best model to `models/accident_severity_model.joblib`

## Predict New Records

Create a CSV with the same feature columns as the training data, excluding `accident_severity`, then run:

```bash
python src/predict.py --input path\to\new_accidents.csv --output reports\predictions.csv
```

## Dataset Columns

- `weather`
- `road_type`
- `lighting`
- `traffic_density`
- `speed_limit`
- `num_vehicles`
- `num_casualties`
- `driver_age`
- `alcohol_involved`
- `accident_severity`

Replace the sample CSV with a real road accident dataset for stronger model performance.
