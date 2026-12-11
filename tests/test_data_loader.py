from src import config
from src.data_loader import generate_synthetic_dataset


def test_synthetic_dataset_has_expected_schema():
    df = generate_synthetic_dataset(n_rows=100, seed=0)
    assert list(df.columns) == config.REQUIRED_COLUMNS
    assert len(df) == 100
    assert (df["Selling_Price"] > 0).all()


def test_synthetic_dataset_is_reproducible():
    a = generate_synthetic_dataset(n_rows=50, seed=7)
    b = generate_synthetic_dataset(n_rows=50, seed=7)
    assert a.equals(b)
