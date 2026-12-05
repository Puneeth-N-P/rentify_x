from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "dataset" / "rent_data_7500.csv"
MODEL_DIR = BASE_DIR / "model"
MODEL_PATH = MODEL_DIR / "rent_model.pkl"


def train_model():
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")

    df = pd.read_csv(DATA_PATH)
    df.columns = df.columns.str.strip()

    required = ["state", "district", "location", "bhk", "rent"]
    missing = set(required) - set(df.columns)
    if missing:
        raise ValueError(f"Missing dataset columns: {sorted(missing)}")

    use_property_type = "property_type" in df.columns
    selected_cols = required + (["property_type"] if use_property_type else [])

    df = df[selected_cols].dropna(subset=required).copy()

    categorical = ["state", "district", "location"]
    if use_property_type:
        categorical.append("property_type")

    for col in categorical:
        df[col] = df[col].astype(str).str.strip().str.lower()
        df.loc[df[col].isin(["", "nan", "none", "null"]), col] = np.nan

    df["bhk"] = pd.to_numeric(df["bhk"], errors="coerce")
    df["rent"] = pd.to_numeric(df["rent"], errors="coerce")
    df = df.dropna(subset=categorical + ["bhk", "rent"])

    # Filter out non-positive or implausible values
    df = df[(df["bhk"] > 0) & (df["bhk"] <= 20) & (df["rent"] > 0)]

    if len(df) < 10:
        raise ValueError(f"Not enough valid rows after cleaning ({len(df)} remaining).")

    feature_cols = categorical + ["bhk"]
    X = df[feature_cols]
    y = df["rent"]

    preprocess = ColumnTransformer(
        transformers=[
            ("categories", OneHotEncoder(handle_unknown="ignore"), categorical),
            ("numbers", "passthrough", ["bhk"]),
        ]
    )

    pipeline = Pipeline([
        ("preprocess", preprocess),
        (
            "model",
            RandomForestRegressor(
                n_estimators=200,
                min_samples_leaf=2,
                random_state=42,
                n_jobs=-1,
            ),
        ),
    ])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    pipeline.fit(X_train, y_train)
    predictions = pipeline.predict(X_test)

    mae = mean_absolute_error(y_test, predictions)
    rmse = root_mean_squared_error(y_test, predictions)
    r2 = r2_score(y_test, predictions)

    print("Model training completed!")
    print(f"Records used: {len(df)}")
    print(f"Used property_type feature: {use_property_type}")
    print(f"Mean Absolute Error: {mae:.2f}")
    print(f"Root Mean Squared Error: {rmse:.2f}")
    print(f"R² Score: {r2:.3f}")

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, MODEL_PATH)

    print(f"Model saved to: {MODEL_PATH}")


if __name__ == "__main__":
    train_model()