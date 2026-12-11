import pytest

from src.data_loader import generate_synthetic_dataset
from src.preprocessing import clean_data
from src.prediction import (format_price, load_model, predict_price,
                            validate_input)
from src.training import train_and_compare


@pytest.fixture(scope="module")
def model():
    df, _ = clean_data(generate_synthetic_dataset(n_rows=400, seed=5))
    return train_and_compare(df, quick=True)[0]


VALID = {"Brand": "Honda", "Model": "Honda City", "Year": 2015, "KM_Driven": 60000,
         "Fuel": "Petrol", "Seller_Type": "Individual", "Transmission": "Manual",
         "Owner": "First Owner"}


def test_valid_input_has_no_errors():
    assert validate_input(VALID) == []


@pytest.mark.parametrize("field,value", [
    ("Year", 1950), ("Year", "abc"), ("KM_Driven", -5), ("KM_Driven", 9_999_999),
    ("Fuel", "Water"), ("Brand", "  "),
])
def test_invalid_input_is_reported(field, value):
    assert validate_input({**VALID, field: value})


def test_missing_field_is_reported():
    data = dict(VALID)
    del data["Fuel"]
    assert "Missing" in validate_input(data)[0]


def test_predict_returns_positive_price(model):
    assert predict_price(model, VALID) > 0


def test_predict_handles_unseen_model_name(model):
    assert predict_price(model, {**VALID, "Model": "Honda Totally New Car"}) > 0


def test_predict_rejects_bad_input(model):
    with pytest.raises(ValueError):
        predict_price(model, {**VALID, "Year": 1800})


def test_load_model_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_model(tmp_path / "nope.joblib")


def test_format_price():
    assert format_price(452_000).startswith("Rs 4,52,000")
    assert "4.52 lakh" in format_price(452_000)
