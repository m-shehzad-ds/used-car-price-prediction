import pandas as pd
import pytest

from src import config
from src.data_loader import generate_synthetic_dataset
from src.preprocessing import (add_features, clean_data, extract_model_family,
                               outlier_summary)


def make_df():
    return generate_synthetic_dataset(n_rows=200, seed=1)


def test_clean_data_removes_duplicates_and_invalid_rows():
    df = make_df()
    dirty = pd.concat([df, df.iloc[[0]]], ignore_index=True)   # one duplicate
    bad = df.iloc[[1]].copy()
    bad["KM_Driven"] = config.MAX_KM + 1                          # impossible mileage
    bad["Model"] = "Unique bad row"
    dirty = pd.concat([dirty, bad], ignore_index=True)
    clean, report = clean_data(dirty)
    assert report["rows_removed_duplicates"] >= 1
    assert report["rows_removed_invalid"] == 1
    assert clean["KM_Driven"].max() <= config.MAX_KM


def test_clean_data_drops_missing_values():
    df = make_df()
    df.loc[0, "Year"] = None
    clean, report = clean_data(df)
    assert report["rows_removed_missing"] == 1
    assert clean.isna().sum().sum() == 0


def test_clean_data_requires_columns():
    with pytest.raises(ValueError):
        clean_data(pd.DataFrame({"Brand": ["x"]}))


def test_extract_model_family():
    assert extract_model_family("Hyundai", "Hyundai i20 Sportz") == "I20"
    assert extract_model_family("Maruti", "Maruti 800 AC") == "800"
    assert extract_model_family("BMW", "") == "Unknown"


def test_add_features_creates_columns():
    out = add_features(make_df())
    for col in ("Model_Family", "Car_Age", "KM_Per_Year"):
        assert col in out.columns
    assert (out["Car_Age"] >= 0).all()


def test_outlier_summary_shape():
    summary = outlier_summary(make_df())
    assert {"n_outliers", "upper_fence"} <= set(summary.columns)
    assert len(summary) == 3
