"""Central configuration: paths, column names and validation limits."""
from pathlib import Path

# ---------------------------------------------------------------- paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"

DATA_PATH = DATA_DIR / "used_cars.csv"                  # real dataset
SYNTHETIC_DATA_PATH = DATA_DIR / "used_cars_synthetic.csv"  # fallback only
MODEL_PATH = MODELS_DIR / "best_model.joblib"
METRICS_PATH = MODELS_DIR / "metrics.json"

# Public CarDekho-derived dataset (prices are in Indian Rupees, INR).
DATASET_URL = (
    "https://raw.githubusercontent.com/ybifoundation/Dataset/main/Car%20Price.csv"
)

# ------------------------------------------------------------- data schema
TARGET = "Selling_Price"
REQUIRED_COLUMNS = [
    "Brand", "Model", "Year", "Selling_Price", "KM_Driven",
    "Fuel", "Seller_Type", "Transmission", "Owner",
]
TEXT_COLUMNS = ["Brand", "Model", "Fuel", "Seller_Type", "Transmission", "Owner"]
NUMERIC_COLUMNS = ["Year", "Selling_Price", "KM_Driven"]

# Columns the user must provide to get a prediction (everything but the target).
INPUT_COLUMNS = [c for c in REQUIRED_COLUMNS if c != TARGET]

# Features after feature engineering (see preprocessing.add_features).
CATEGORICAL_FEATURES = [
    "Brand", "Model_Family", "Fuel", "Seller_Type", "Transmission", "Owner",
]
NUMERIC_FEATURES = ["Car_Age", "KM_Driven", "KM_Per_Year"]

# ------------------------------------------------------- allowed values
FUEL_TYPES = ["Petrol", "Diesel", "CNG", "LPG", "Electric"]
SELLER_TYPES = ["Individual", "Dealer", "Trustmark Dealer"]
TRANSMISSIONS = ["Manual", "Automatic"]
OWNER_TYPES = [
    "First Owner", "Second Owner", "Third Owner",
    "Fourth & Above Owner", "Test Drive Car",
]

# ----------------------------------------------------- validation limits
MIN_YEAR = 1992
MAX_YEAR = 2020          # the dataset is a snapshot that ends in 2020
REFERENCE_YEAR = 2020    # "age" of a car is measured against this year
MAX_KM = 500_000         # above this the odometer reading is treated as an error

# ------------------------------------------------------------ training
RANDOM_STATE = 42
TEST_SIZE = 0.2
CV_FOLDS = 5
