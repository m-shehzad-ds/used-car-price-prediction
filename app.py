"""Streamlit dashboard for the Used Car Price Prediction System.

Run with:  streamlit run app.py
"""
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import streamlit as st

from src import config
from src.preprocessing import add_features, clean_data, load_raw_data
from src.prediction import format_price, load_metrics, load_model, predict_price, validate_input
from src.training import split_data

st.set_page_config(page_title="Used Car Price Prediction", page_icon="🚗", layout="wide")
sns.set_theme(style="whitegrid")


# ------------------------------------------------------------ cached loaders
@st.cache_resource
def get_model():
    return load_model()


@st.cache_data
def get_metrics():
    return load_metrics()


@st.cache_data
def get_data(data_file: str) -> pd.DataFrame:
    clean, _ = clean_data(load_raw_data(config.PROJECT_ROOT / data_file))
    return clean


def load_everything():
    """Load model, metrics and data, or stop the page with a friendly message."""
    try:
        metrics = get_metrics()
        model = get_model()
        data = get_data(metrics.get("data_file", str(config.DATA_PATH.relative_to(config.PROJECT_ROOT))))
        return model, metrics, data
    except FileNotFoundError as exc:
        st.error(f"{exc}")
        st.info("Open a terminal in the project folder and run:  `python train.py`")
        st.stop()
    except Exception as exc:  # corrupted/incompatible model file etc.
        st.error(f"Could not load the model or data: {exc}")
        st.info("Try retraining with:  `python train.py`")
        st.stop()


def synthetic_banner(metrics):
    if metrics.get("data_source") == "synthetic":
        st.warning("This app is using SYNTHETIC data. Predictions are NOT real-world estimates.")


# --------------------------------------------------------------------- pages
def page_home(model, metrics, data):
    st.title("🚗 Used Car Price Prediction System")
    st.write("Estimate the selling price of a used car from its brand, model, age, "
             "mileage, fuel type, transmission, seller type and ownership history.")
    synthetic_banner(metrics)

    best = metrics["best_model"]
    best_metrics = metrics["models"][best]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Cars in dataset", f"{len(data):,}")
    c2.metric("Best model", best)
    c3.metric("R² (test set)", f"{best_metrics['r2']:.2f}")
    c4.metric("MAE (test set)", f"Rs {best_metrics['mae']:,.0f}")

    st.subheader("How to use this app")
    st.markdown(
        "1. **Predict Price** - enter a car's details and get an estimate.\n"
        "2. **Model Performance** - see how the three algorithms compare.\n"
        "3. **Data Visualization** - explore the training data.\n"
        "4. **About** - learn how the project works and what its limits are."
    )
    st.caption("All prices are in Indian Rupees (INR). 1 lakh = 100,000.")


def page_predict(model, metrics, data):
    st.title("Predict a Car's Selling Price")
    synthetic_banner(metrics)

    col1, col2 = st.columns(2)
    with col1:
        brand = st.selectbox("Brand", sorted(data["Brand"].unique()))
        models_for_brand = sorted(data.loc[data["Brand"] == brand, "Model"].unique())
        car_model = st.selectbox("Model", models_for_brand)
        year = st.number_input("Year of manufacture", min_value=config.MIN_YEAR,
                               max_value=config.MAX_YEAR, value=2015, step=1)
        km = st.number_input("Kilometres driven", min_value=0, max_value=config.MAX_KM,
                             value=50_000, step=1_000)
    with col2:
        fuel = st.selectbox("Fuel type", config.FUEL_TYPES)
        transmission = st.selectbox("Transmission", config.TRANSMISSIONS)
        seller = st.selectbox("Seller type", config.SELLER_TYPES)
        owner = st.selectbox("Ownership", config.OWNER_TYPES)

    if st.button("Predict price", type="primary"):
        inputs = {"Brand": brand, "Model": car_model, "Year": year, "KM_Driven": km,
                  "Fuel": fuel, "Seller_Type": seller, "Transmission": transmission,
                  "Owner": owner}
        errors = validate_input(inputs)
        if errors:
            for message in errors:
                st.error(message)
            return
        try:
            price = predict_price(model, inputs)
        except Exception as exc:
            st.error(f"Prediction failed: {exc}")
            return

        st.success("Prediction complete")
        st.metric("Estimated selling price", format_price(price))
        mae = metrics["models"][metrics["best_model"]]["mae"]
        st.caption(f"On unseen cars this model is typically off by about Rs {mae:,.0f}. "
                   "Treat the result as a rough estimate, not a valuation.")
        if fuel == "Electric":
            st.warning("The dataset contains only one electric car, so electric estimates are unreliable.")


def page_performance(model, metrics, data):
    st.title("Model Performance")
    synthetic_banner(metrics)
    st.write(f"Models were compared with {config.CV_FOLDS}-fold cross-validation on the "
             f"training data ({metrics['n_train']:,} cars). The winner is the model with the "
             f"lowest cross-validated RMSE. Test-set scores ({metrics['n_test']:,} unseen cars) "
             "are shown for every model.")

    table = pd.DataFrame(metrics["models"]).T
    table = table[["mae", "mse", "rmse", "r2", "cv_rmse"]]
    table.columns = ["MAE", "MSE", "RMSE", "R²", "CV RMSE"]
    st.dataframe(table.style.format({"MAE": "{:,.0f}", "MSE": "{:,.0f}", "RMSE": "{:,.0f}",
                                     "R²": "{:.3f}", "CV RMSE": "{:,.0f}"}),
                )
    st.success(f"Selected model: **{metrics['best_model']}** ({metrics['selection_criterion']})")

    col1, col2 = st.columns(2)
    with col1:
        fig, ax = plt.subplots(figsize=(5, 3.5))
        sns.barplot(x=table.index, y=table["RMSE"], ax=ax)
        ax.set_title("Test RMSE (lower is better)")
        ax.set_xlabel("")
        ax.tick_params(axis="x", rotation=15)
        st.pyplot(fig)
    with col2:
        fig, ax = plt.subplots(figsize=(5, 3.5))
        sns.barplot(x=table.index, y=table["R²"], ax=ax)
        ax.set_title("Test R² (higher is better)")
        ax.set_xlabel("")
        ax.tick_params(axis="x", rotation=15)
        st.pyplot(fig)

    st.subheader("Actual vs predicted prices (test set)")
    _, X_test, _, y_test = split_data(data)
    predicted = model.predict(X_test)
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.scatter(y_test / 1e5, predicted / 1e5, alpha=0.4, s=15)
    limit = max(y_test.max(), predicted.max()) / 1e5
    ax.plot([0, limit], [0, limit], "r--", label="Perfect prediction")
    ax.set_xlabel("Actual price (lakh Rs)")
    ax.set_ylabel("Predicted price (lakh Rs)")
    ax.legend()
    st.pyplot(fig)


def page_visualization(model, metrics, data):
    st.title("Data Visualization")
    synthetic_banner(metrics)
    featured = add_features(data)

    choice = st.selectbox("Choose a chart", [
        "Price distribution", "Average price by brand", "Price vs car age",
        "Price by fuel type", "Correlation heatmap"])
    fig, ax = plt.subplots(figsize=(8, 4.5))
    if choice == "Price distribution":
        sns.histplot(data[config.TARGET] / 1e5, bins=50, ax=ax)
        ax.set_xlabel("Selling price (lakh Rs)")
        ax.set_title("Most cars sell for under 10 lakh; the right tail is luxury cars")
    elif choice == "Average price by brand":
        top = data.groupby("Brand")[config.TARGET].agg(["mean", "count"])
        top = top[top["count"] >= 10].sort_values("mean", ascending=False)
        sns.barplot(x=top["mean"] / 1e5, y=top.index, ax=ax)
        ax.set_xlabel("Average price (lakh Rs), brands with at least 10 cars")
    elif choice == "Price vs car age":
        sns.scatterplot(data=featured, x="Car_Age", y=featured[config.TARGET] / 1e5,
                        alpha=0.4, ax=ax)
        ax.set_xlabel(f"Car age in years (relative to {config.REFERENCE_YEAR})")
        ax.set_ylabel("Selling price (lakh Rs)")
    elif choice == "Price by fuel type":
        common = data[data["Fuel"].isin(["Petrol", "Diesel"])]
        sns.boxplot(data=common, x="Fuel", y=common[config.TARGET] / 1e5, ax=ax)
        ax.set_ylabel("Selling price (lakh Rs)")
        ax.set_xlabel("Fuel type (Petrol and Diesel only; other fuels have very few cars)")
    else:
        numeric = featured[[config.TARGET, "Car_Age", "KM_Driven", "KM_Per_Year"]]
        sns.heatmap(numeric.corr(), annot=True, fmt=".2f", cmap="coolwarm", ax=ax)
    st.pyplot(fig)

    with st.expander("Show a sample of the cleaned data"):
        st.dataframe(data.head(50))


def page_about(model, metrics, data):
    st.title("About this Project")
    st.markdown(f"""
**Goal:** predict the selling price of a used car from its characteristics.

**Pipeline:** load data → clean (duplicates, missing values, impossible values) → engineer
features (model family, car age, kilometres per year) → one-hot encode and scale →
train Linear Regression, Random Forest and Gradient Boosting → compare with
cross-validation → save the best pipeline.

**Data leakage:** the train/test split happens first, and every preprocessing step lives
inside a Scikit-learn pipeline, so it is fitted on training data only.

**Dataset:** {metrics.get('data_source', 'real')} data, {len(data):,} cars after cleaning.
Public CarDekho-derived listings (prices in INR) hosted by the YBI Foundation on GitHub.

**Limitations**
- The data is a snapshot that ends in 2020, so the model is not aware of today's market.
- The dataset has no engine-capacity column, so that feature is not used.
- Only the three algorithms above were compared; the tuning is light.
- Estimates are rough guides, not professional valuations.

**Tech stack:** Python, Pandas, NumPy, Matplotlib, Seaborn, Scikit-learn, Joblib, Streamlit.
""")


PAGES = {
    "Home": page_home,
    "Predict Price": page_predict,
    "Model Performance": page_performance,
    "Data Visualization": page_visualization,
    "About": page_about,
}

st.sidebar.title("Navigation")
selected = st.sidebar.radio("Go to", list(PAGES))
_model, _metrics, _data = load_everything()
PAGES[selected](_model, _metrics, _data)
