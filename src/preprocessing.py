"""Data cleaning, outlier analysis, feature engineering and the preprocessor."""
from typing import Dict, Iterable, Tuple

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src import config


def load_raw_data(path=config.DATA_PATH) -> pd.DataFrame:
    """Read the CSV file and fail with a clear message if it is missing."""
    try:
        return pd.read_csv(path)
    except FileNotFoundError as exc:
        raise FileNotFoundError(
            f"Dataset not found at {path}. Run `python train.py` to download it."
        ) from exc


def clean_data(df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, int]]:
    """Handle missing values, duplicates and impossible values.

    Returns the cleaned DataFrame and a report with the number of rows removed
    at each step. Genuine high prices (luxury cars) are NOT removed; only
    physically implausible records are.
    """
    missing_cols = set(config.REQUIRED_COLUMNS) - set(df.columns)
    if missing_cols:
        raise ValueError(f"Dataset is missing required columns: {sorted(missing_cols)}")

    report = {"rows_initial": len(df)}
    data = df[config.REQUIRED_COLUMNS].copy()

    # 1) Missing values (non-numeric junk in numeric columns counts as missing).
    for col in config.NUMERIC_COLUMNS:
        data[col] = pd.to_numeric(data[col], errors="coerce")
    report["rows_removed_missing"] = int(data.isna().any(axis=1).sum())
    data = data.dropna()

    for col in config.TEXT_COLUMNS:
        data[col] = data[col].astype(str).str.strip()

    # 2) Duplicates. Removing them BEFORE the train/test split also prevents the
    #    same car appearing in both sets (a form of data leakage).
    report["rows_removed_duplicates"] = int(data.duplicated().sum())
    data = data.drop_duplicates()

    # 3) Impossible values.
    invalid = (
        (data[config.TARGET] <= 0)
        | (data["KM_Driven"] < 0)
        | (data["KM_Driven"] > config.MAX_KM)
        | (data["Year"] < config.MIN_YEAR)
        | (data["Year"] > config.MAX_YEAR)
    )
    report["rows_removed_invalid"] = int(invalid.sum())
    data = data[~invalid]

    data["Year"] = data["Year"].astype(int)
    data["KM_Driven"] = data["KM_Driven"].astype(int)
    data[config.TARGET] = data[config.TARGET].astype(float)
    data = data.reset_index(drop=True)
    report["rows_final"] = len(data)
    return data, report


def outlier_summary(df: pd.DataFrame,
                    columns: Iterable[str] = ("Selling_Price", "KM_Driven", "Year")) -> pd.DataFrame:
    """Count outliers per column with the 1.5 x IQR rule (analysis only)."""
    rows = []
    for col in columns:
        q1, q3 = df[col].quantile([0.25, 0.75])
        iqr = q3 - q1
        lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        count = int(((df[col] < lower) | (df[col] > upper)).sum())
        rows.append({
            "column": col, "Q1": q1, "Q3": q3,
            "lower_fence": lower, "upper_fence": upper,
            "n_outliers": count, "pct_outliers": round(100 * count / len(df), 2),
        })
    return pd.DataFrame(rows).set_index("column")


def extract_model_family(brand: str, model: str) -> str:
    """'Hyundai Hyundai i20 Sportz' -> 'I20'. Reduces ~1,500 model names to a family."""
    name = str(model).strip()
    brand = str(brand).strip()
    if brand and name.lower().startswith(brand.lower()):
        name = name[len(brand):].strip()
    return name.split()[0].title() if name else "Unknown"


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create Model_Family, Car_Age and KM_Per_Year from the raw input columns.

    This function is the first step of the saved pipeline, so the trained model
    accepts raw user input directly.
    """
    data = df.copy()
    data["Model_Family"] = [
        extract_model_family(b, m) for b, m in zip(data["Brand"], data["Model"])
    ]
    data["Car_Age"] = (config.REFERENCE_YEAR - data["Year"].astype(float)).clip(lower=0)
    data["KM_Per_Year"] = data["KM_Driven"].astype(float) / (data["Car_Age"] + 1)
    return data


def build_preprocessor() -> ColumnTransformer:
    """One-hot encode categories and scale numbers.

    The transformer is fitted inside the pipeline, so it only ever sees the
    training data (no leakage). Rare categories are grouped together and unseen
    categories at prediction time are handled instead of crashing.
    """
    return ColumnTransformer(
        transformers=[
            ("categorical",
             OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=5,
                           sparse_output=False),
             config.CATEGORICAL_FEATURES),
            ("numeric", StandardScaler(), config.NUMERIC_FEATURES),
        ]
    )
