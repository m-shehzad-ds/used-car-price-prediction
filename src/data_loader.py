"""Download the real dataset, or build a clearly-labelled synthetic fallback."""
import logging
import urllib.request
from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd

from src import config

logger = logging.getLogger(__name__)


def download_dataset(url: str = config.DATASET_URL,
                     dest: Path = config.DATA_PATH,
                     timeout: int = 30) -> Path:
    """Download the CSV to ``dest`` and check that it has the expected columns."""
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    try:
        with urllib.request.urlopen(url, timeout=timeout) as response:
            content = response.read()
    except Exception as exc:  # network errors, HTTP errors, timeouts
        raise RuntimeError(f"Could not download dataset from {url}: {exc}") from exc

    dest.write_bytes(content)
    try:
        columns = set(pd.read_csv(dest, nrows=5).columns)
    except Exception as exc:
        dest.unlink(missing_ok=True)
        raise RuntimeError(f"Downloaded file is not a valid CSV: {exc}") from exc

    missing = set(config.REQUIRED_COLUMNS) - columns
    if missing:
        dest.unlink(missing_ok=True)
        raise RuntimeError(f"Downloaded dataset is missing columns: {sorted(missing)}")
    return dest


def generate_synthetic_dataset(n_rows: int = 3000, seed: int = config.RANDOM_STATE) -> pd.DataFrame:
    """Create a SYNTHETIC used-car dataset with the same schema as the real one.

    The prices come from a hand-written formula plus random noise. Models trained
    on this data say nothing about real-world car prices.
    """
    rng = np.random.default_rng(seed)
    catalogue = {  # brand -> (base price in INR when new-ish, model names)
        "Maruti": (550_000, ["Swift", "Alto", "Wagon R", "Dzire"]),
        "Hyundai": (650_000, ["i20", "Creta", "Grand i10", "Verna"]),
        "Honda": (900_000, ["City", "Amaze", "Jazz"]),
        "Toyota": (1_300_000, ["Innova", "Fortuner", "Etios"]),
        "Mahindra": (900_000, ["Scorpio", "XUV500", "Bolero"]),
        "BMW": (3_000_000, ["3 Series", "5 Series"]),
    }
    brands = rng.choice(list(catalogue), size=n_rows)
    rows = []
    for brand in brands:
        base, models = catalogue[brand]
        year = int(rng.integers(2003, config.MAX_YEAR + 1))
        age = config.REFERENCE_YEAR - year
        km = int(np.clip(rng.normal(12_000 * (age + 1), 15_000), 1_000, config.MAX_KM))
        fuel = rng.choice(["Petrol", "Diesel"], p=[0.5, 0.5])
        transmission = rng.choice(["Manual", "Automatic"], p=[0.85, 0.15])
        owner = rng.choice(config.OWNER_TYPES[:3], p=[0.7, 0.22, 0.08])
        price = base * (0.9 ** age) * (1 - km / 1_500_000)
        price *= 1.15 if fuel == "Diesel" else 1.0
        price *= 1.12 if transmission == "Automatic" else 1.0
        price *= {"First Owner": 1.0, "Second Owner": 0.9, "Third Owner": 0.8}[owner]
        price *= rng.lognormal(0, 0.08)
        rows.append({
            "Brand": brand,
            "Model": f"{brand} {rng.choice(models)}",
            "Year": year,
            "Selling_Price": int(max(price, 30_000)),
            "KM_Driven": km,
            "Fuel": fuel,
            "Seller_Type": rng.choice(["Individual", "Dealer"], p=[0.75, 0.25]),
            "Transmission": transmission,
            "Owner": owner,
        })
    return pd.DataFrame(rows, columns=config.REQUIRED_COLUMNS)


def ensure_dataset(allow_synthetic: bool = True, refresh: bool = False) -> Tuple[Path, str]:
    """Return ``(path, source)`` where source is ``"real"`` or ``"synthetic"``.

    Order: existing real file -> download -> synthetic fallback (if allowed).
    """
    if config.DATA_PATH.exists() and not refresh:
        return config.DATA_PATH, "real"
    try:
        logger.info("Downloading dataset...")
        return download_dataset(), "real"
    except RuntimeError as exc:
        if not allow_synthetic:
            raise
        logger.warning("%s", exc)
        logger.warning("Falling back to a SYNTHETIC dataset (not real-world data).")
        config.SYNTHETIC_DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
        generate_synthetic_dataset().to_csv(config.SYNTHETIC_DATA_PATH, index=False)
        return config.SYNTHETIC_DATA_PATH, "synthetic"
