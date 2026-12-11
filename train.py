"""Command-line entry point: download data, train, compare and save the best model.

Usage:
    python train.py                # use data/used_cars.csv (downloads if missing)
    python train.py --refresh-data # download the dataset again
"""
import argparse
import logging
import sys

from src import config
from src.data_loader import ensure_dataset
from src.preprocessing import clean_data, load_raw_data, outlier_summary
from src.training import save_artifacts, train_and_compare


def main() -> int:
    parser = argparse.ArgumentParser(description="Train the used-car price models.")
    parser.add_argument("--refresh-data", action="store_true",
                        help="download the dataset again, even if it already exists")
    parser.add_argument("--no-synthetic", action="store_true",
                        help="fail instead of using synthetic data if download fails")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    try:
        data_path, source = ensure_dataset(
            allow_synthetic=not args.no_synthetic, refresh=args.refresh_data)
        if source == "synthetic":
            print("\n*** WARNING: using SYNTHETIC data. Results are NOT real-world findings. ***\n")

        raw = load_raw_data(data_path)
        print(f"Loaded {len(raw):,} rows from {data_path.name} ({source} data)")
        clean, report = clean_data(raw)
        print("Cleaning report:", report)
        print("\nOutlier analysis (1.5 x IQR rule, analysis only):")
        print(outlier_summary(clean).round(1).to_string())

        print("\nTraining models (this can take a minute)...")
        model, summary = train_and_compare(clean)
        summary.update({
            "data_source": source,
            "data_file": str(data_path.relative_to(config.PROJECT_ROOT)),
            "cleaning_report": report,
        })
        save_artifacts(model, summary)
    except (RuntimeError, FileNotFoundError, ValueError) as exc:
        print(f"\nTraining failed: {exc}", file=sys.stderr)
        return 1

    print("\nResults on the held-out test set (prices in INR):")
    print(f"{'Model':<20}{'MAE':>12}{'RMSE':>12}{'R2':>8}{'CV RMSE':>12}")
    for name, m in summary["models"].items():
        print(f"{name:<20}{m['mae']:>12,.0f}{m['rmse']:>12,.0f}{m['r2']:>8.3f}{m['cv_rmse']:>12,.0f}")
    print(f"\nBest model: {summary['best_model']}")
    print(f"Saved model to   {config.MODEL_PATH}")
    print(f"Saved metrics to {config.METRICS_PATH}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
