import numpy as np
import pytest

from src.data_loader import generate_synthetic_dataset
from src.preprocessing import clean_data
from src.training import evaluate, save_artifacts, split_data, train_and_compare


@pytest.fixture(scope="module")
def trained():
    df, _ = clean_data(generate_synthetic_dataset(n_rows=400, seed=3))
    model, summary = train_and_compare(df, quick=True)
    return df, model, summary


def test_evaluate_perfect_predictions():
    y = np.array([100.0, 200.0, 300.0])
    metrics = evaluate(y, y)
    assert metrics["mae"] == 0 and metrics["rmse"] == 0 and metrics["r2"] == 1


def test_split_is_disjoint_and_sized():
    df, _ = clean_data(generate_synthetic_dataset(n_rows=300, seed=4))
    X_train, X_test, y_train, y_test = split_data(df)
    assert len(X_train) + len(X_test) == len(df)
    assert set(X_train.index).isdisjoint(X_test.index)


def test_three_models_compared(trained):
    _, _, summary = trained
    assert set(summary["models"]) == {"Linear Regression", "Random Forest", "Gradient Boosting"}
    assert summary["best_model"] in summary["models"]
    for metrics in summary["models"].values():
        assert {"mae", "mse", "rmse", "r2", "cv_rmse"} <= set(metrics)


def test_model_is_better_than_guessing_the_mean(trained):
    _, _, summary = trained
    assert summary["models"][summary["best_model"]]["r2"] > 0.5


def test_save_and_load_roundtrip(trained, tmp_path):
    from src.prediction import load_metrics, load_model
    df, model, summary = trained
    save_artifacts(model, summary, tmp_path / "m.joblib", tmp_path / "m.json")
    loaded = load_model(tmp_path / "m.joblib")
    X = df.drop(columns=["Selling_Price"]).head(5)
    assert np.allclose(model.predict(X), loaded.predict(X))
    assert load_metrics(tmp_path / "m.json")["best_model"] == summary["best_model"]
