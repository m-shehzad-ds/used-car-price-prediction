"""Model building, comparison, evaluation and saving."""
import json
from pathlib import Path
from typing import Dict, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer

from src import config
from src.preprocessing import add_features, build_preprocessor


def get_models(quick: bool = False) -> Dict[str, object]:
    """The three regressors to compare. ``quick`` uses fewer trees (for tests)."""
    n_rf, n_gb = (20, 40) if quick else (300, 300)
    return {
        "Linear Regression": LinearRegression(),
        # Hyperparameters were chosen with cross-validation on the training set only.
        "Random Forest": RandomForestRegressor(
            n_estimators=n_rf, max_features=0.3, n_jobs=-1,
            random_state=config.RANDOM_STATE),
        "Gradient Boosting": GradientBoostingRegressor(
            n_estimators=n_gb, learning_rate=0.05, max_depth=5, subsample=0.8,
            max_features=0.5, random_state=config.RANDOM_STATE),
    }


def build_pipeline(estimator) -> TransformedTargetRegressor:
    """Raw columns -> features -> encode/scale -> regressor.

    Prices are right-skewed, so the model learns log(price) and predictions are
    converted back to rupees automatically (TransformedTargetRegressor).
    """
    pipeline = Pipeline([
        ("features", FunctionTransformer(add_features)),
        ("preprocess", build_preprocessor()),
        ("model", estimator),
    ])
    return TransformedTargetRegressor(
        regressor=pipeline, func=np.log1p, inverse_func=np.expm1)


def split_data(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Split into train and test sets (before any fitting happens)."""
    X = df[config.INPUT_COLUMNS]
    y = df[config.TARGET]
    return train_test_split(
        X, y, test_size=config.TEST_SIZE, random_state=config.RANDOM_STATE)


def evaluate(y_true, y_pred) -> Dict[str, float]:
    """MAE, MSE, RMSE and R2 on the original (rupee) scale."""
    mse = mean_squared_error(y_true, y_pred)
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "mse": float(mse),
        "rmse": float(np.sqrt(mse)),
        "r2": float(r2_score(y_true, y_pred)),
    }


def train_and_compare(df: pd.DataFrame, quick: bool = False):
    """Train every model, compare them, and return the best fitted pipeline.

    The best model is chosen by 5-fold cross-validated RMSE on the TRAINING set,
    so the test set is never used to pick the winner. Test-set scores are then
    reported once for every model.
    """
    X_train, X_test, y_train, y_test = split_data(df)
    cv = KFold(n_splits=config.CV_FOLDS, shuffle=True, random_state=config.RANDOM_STATE)

    results, fitted = {}, {}
    for name, estimator in get_models(quick).items():
        pipeline = build_pipeline(estimator)
        cv_scores = cross_val_score(
            pipeline, X_train, y_train, cv=cv,
            scoring="neg_root_mean_squared_error")
        pipeline.fit(X_train, y_train)
        metrics = evaluate(y_test, pipeline.predict(X_test))
        metrics["cv_rmse"] = float(-cv_scores.mean())
        results[name] = metrics
        fitted[name] = pipeline

    best_name = min(results, key=lambda n: results[n]["cv_rmse"])
    summary = {
        "best_model": best_name,
        "selection_criterion": "lowest 5-fold cross-validated RMSE on the training set",
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "models": results,
    }
    return fitted[best_name], summary


def save_artifacts(model, summary: Dict, model_path: Path = config.MODEL_PATH,
                   metrics_path: Path = config.METRICS_PATH) -> None:
    """Persist the fitted pipeline (joblib) and the metrics summary (JSON)."""
    model_path, metrics_path = Path(model_path), Path(metrics_path)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, model_path)
    metrics_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
