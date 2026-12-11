"""Load the saved model, validate user input and predict a price."""
import json
from pathlib import Path
from typing import Dict, List

import joblib
import pandas as pd

from src import config


def load_model(path: Path = config.MODEL_PATH):
    """Load the trained pipeline from disk."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"No trained model at {path}. Run `python train.py` first.")
    return joblib.load(path)


def load_metrics(path: Path = config.METRICS_PATH) -> Dict:
    """Load the saved metrics summary."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"No metrics file at {path}. Run `python train.py` first.")
    return json.loads(path.read_text(encoding="utf-8"))


def validate_input(inputs: Dict) -> List[str]:
    """Return a list of human-readable problems (empty list = input is valid)."""
    errors = []
    missing = [c for c in config.INPUT_COLUMNS if c not in inputs]
    if missing:
        return [f"Missing information: {', '.join(missing)}."]

    for field in ("Brand", "Model"):
        if not str(inputs[field]).strip():
            errors.append(f"{field} cannot be empty.")

    try:
        year = int(inputs["Year"])
        if not config.MIN_YEAR <= year <= config.MAX_YEAR:
            errors.append(
                f"Year must be between {config.MIN_YEAR} and {config.MAX_YEAR} "
                "(the range the model was trained on).")
    except (TypeError, ValueError):
        errors.append("Year must be a whole number.")

    try:
        km = float(inputs["KM_Driven"])
        if not 0 <= km <= config.MAX_KM:
            errors.append(f"Kilometres driven must be between 0 and {config.MAX_KM:,}.")
    except (TypeError, ValueError):
        errors.append("Kilometres driven must be a number.")

    allowed = {
        "Fuel": config.FUEL_TYPES,
        "Seller_Type": config.SELLER_TYPES,
        "Transmission": config.TRANSMISSIONS,
        "Owner": config.OWNER_TYPES,
    }
    for field, options in allowed.items():
        if inputs[field] not in options:
            errors.append(f"{field} must be one of: {', '.join(options)}.")
    return errors


def predict_price(model, inputs: Dict) -> float:
    """Predict the selling price (INR) for one car. Raises ValueError if invalid."""
    errors = validate_input(inputs)
    if errors:
        raise ValueError(" ".join(errors))
    row = pd.DataFrame([{
        "Brand": str(inputs["Brand"]).strip(),
        "Model": str(inputs["Model"]).strip(),
        "Year": int(inputs["Year"]),
        "KM_Driven": float(inputs["KM_Driven"]),
        "Fuel": inputs["Fuel"],
        "Seller_Type": inputs["Seller_Type"],
        "Transmission": inputs["Transmission"],
        "Owner": inputs["Owner"],
    }], columns=config.INPUT_COLUMNS)
    return float(model.predict(row)[0])


def format_price(value: float) -> str:
    """Format rupees nicely, e.g. 'Rs 4,52,000 (about 4.52 lakh)'."""
    amount = int(round(value, -2))
    digits = str(amount)
    if len(digits) > 3:  # Indian digit grouping: last 3, then pairs
        head, tail = digits[:-3], digits[-3:]
        parts = []
        while len(head) > 2:
            parts.insert(0, head[-2:])
            head = head[:-2]
        parts.insert(0, head)
        digits = ",".join(parts + [tail])
    return f"Rs {digits} (about {amount / 100_000:.2f} lakh)"
