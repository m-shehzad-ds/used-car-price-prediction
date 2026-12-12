# Used Car Price Prediction System

An end-to-end machine learning project that predicts the selling price of a used car and serves the predictions through an interactive Streamlit dashboard.

## Overview

Enter a car's brand, model, year, kilometres driven, fuel type, transmission, seller type and ownership history, and the app returns an estimated selling price in Indian Rupees (INR). Three regression algorithms are trained and compared, and the best one is saved and used by the app.

## Problem Statement

Pricing a used car is hard: sellers do not know what to ask and buyers do not know what is fair. This project learns the relationship between a car's characteristics and its past selling prices to give a data-driven estimate.

## Objectives

- Build a clean, reproducible ML workflow (load, clean, explore, engineer features, train, evaluate, save).
- Compare Linear Regression, Random Forest and Gradient Boosting using MAE, MSE, RMSE and R².
- Avoid data leakage by fitting all preprocessing inside a Scikit-learn pipeline on training data only.
- Deliver a user-friendly Streamlit app with input validation.

## Features

- Automatic dataset download with a clearly labelled synthetic fallback if the download fails
- Data cleaning report, outlier analysis (IQR rule) and EDA notebook
- Feature engineering: model family, car age, kilometres per year
- Three-model comparison with 5-fold cross-validation
- Streamlit pages: Home, Predict Price, Model Performance, Data Visualization, About
- 26 unit tests with pytest

## Technology Stack

Python, Pandas, NumPy, Matplotlib, Seaborn, Scikit-learn, Streamlit, Joblib, Jupyter Notebook. All free and open source.

## Dataset

- **Source:** public CarDekho-derived used-car listings, hosted on GitHub by the YBI Foundation: https://github.com/ybifoundation/Dataset (file `Car Price.csv`). It has the same 4,340 listings as the CarDekho "Vehicle dataset" by Nehal Birla on Kaggle, which is shared under the Open Database License (ODbL). Please credit those sources if you reuse the data.
- **Not stored in this repository:** the raw CSV is not committed. `python train.py` downloads it into `data/` automatically.
- **Size:** 4,340 rows; 3,575 remain after cleaning (763 duplicates and 2 impossible records removed, no missing values).
- **Columns:** Brand, Model, Year, Selling_Price (INR), KM_Driven, Fuel, Seller_Type, Transmission, Owner.
- **Limitations:** the dataset has no engine-capacity column, so that feature is not used. It is a snapshot ending in 2020. Fuel types CNG, LPG and Electric have very few rows.
- **Synthetic fallback:** if the download fails, `train.py` creates a synthetic dataset (`data/used_cars_synthetic.csv`), prints a warning, and the app shows a warning banner. Synthetic results are never real-world findings. The results below come from the real data.

## Project Architecture

```
used-car-price-prediction/
├── app.py                   # Streamlit dashboard
├── train.py                 # Download data, train, compare, save the best model
├── requirements.txt
├── README.md
├── LICENSE
├── .gitignore
├── pytest.ini
├── data/
│   └── used_cars.csv        # downloaded by train.py (not committed)
├── models/
│   ├── best_model.joblib    # saved pipeline (created by train.py, not committed)
│   └── metrics.json         # saved evaluation results (created by train.py)
├── notebooks/
│   └── used_car_price_prediction.ipynb
├── src/
│   ├── config.py            # paths, column names, limits
│   ├── data_loader.py       # download + synthetic fallback
│   ├── preprocessing.py     # cleaning, outliers, feature engineering, encoder/scaler
│   ├── training.py          # pipelines, model comparison, metrics, saving
│   └── prediction.py        # load model, validate input, predict
├── tests/
└── screenshots/
```

Pipeline: raw columns → `add_features` → one-hot encode + scale → regressor, wrapped so the model learns log(price) and returns rupees (prices are right-skewed).

## Installation

Requires Python 3.9 or newer.

```bash
git clone https://github.com/m-shehzad-ds/used-car-price-prediction.git
cd used-car-price-prediction
python -m venv venv
```

Activate the virtual environment:

```bash
# Windows (PowerShell / Command Prompt)
venv\Scripts\activate
# macOS / Linux
source venv/bin/activate
```

Then install the dependencies:

```bash
pip install -r requirements.txt
```

## How to Run

```bash
python train.py          # trains the models and saves them in models/ (about 30-60 seconds)
streamlit run app.py     # opens the dashboard in your browser
```

Run the tests:

```bash
python -m pytest
```

Open the notebook:

```bash
jupyter notebook notebooks/used_car_price_prediction.ipynb
```

## Model Evaluation Results

Test set = 715 unseen cars. Errors are in INR. The best model is chosen by the lowest 5-fold cross-validated RMSE on the training set, so the test set is never used to pick the winner.

| Model | MAE | MSE | RMSE | R² | CV RMSE |
|---|---|---|---|---|---|
| Linear Regression | 108,949 | 80,886,737,225 | 284,406 | 0.746 | 220,319 |
| Random Forest | 122,840 | 109,378,959,878 | 330,725 | 0.656 | 251,267 |
| Gradient Boosting | 118,666 | 106,705,498,104 | 326,658 | 0.665 | 225,679 |

**Selected model: Linear Regression.**

How to read this honestly:

- Linear Regression has the lowest cross-validated RMSE (220,319), with Gradient Boosting close behind (225,679). Linear Regression is also better on the test set.
- RMSE is much larger than MAE because a few expensive cars are predicted badly and RMSE punishes big misses. The typical error is closer to the MAE (about Rs 1.1 lakh).
- The tree models were lightly tuned only. More tuning or extra features (such as engine capacity, which this dataset lacks) could change the ranking.
- Results depend on the random split and library versions; the tree-model numbers can differ slightly between machines.

## Screenshots

### Home
![Home page](screenshots/home.png)

### Predict Price
![Predict Price page](screenshots/predict.png)

### Model Performance
![Model Performance page](screenshots/performance.png)

![Model comparison charts](screenshots/model_comparison.png)

![Actual vs predicted prices](screenshots/actual_vs_predicted.png)

### Data Visualization
![Data Visualization page](screenshots/visualization.png)

## Future Improvements

- Add engine capacity and other features from a richer dataset
- Tune hyperparameters with GridSearchCV or Optuna
- Try gradient boosting libraries such as LightGBM or XGBoost
- Add prediction intervals instead of a single number
- Retrain on more recent listings and deploy to Streamlit Community Cloud

## License

MIT - see [LICENSE](LICENSE).
