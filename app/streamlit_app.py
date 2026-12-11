"""
Streamlit app for the used car price project.

Run it from the project folder with:  streamlit run app/streamlit_app.py
"""

import os
import sys

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.preprocessing import load_raw, clean_and_engineer, TARGET, CURRENT_YEAR
from src.prediction import build_single_row, predict_price

# --------------------------------------------------------------------------
# Page config & cached loaders
# --------------------------------------------------------------------------
st.set_page_config(page_title="Car Price Predictor", page_icon="🚗", layout="wide")

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(PROJECT_ROOT, "data", "Car_details_v3.csv")
MODEL_PATH = os.path.join(PROJECT_ROOT, "models", "best_model.pkl")
SUMMARY_PATH = os.path.join(PROJECT_ROOT, "models", "model_summary.pkl")
COMPARISON_PATH = os.path.join(PROJECT_ROOT, "models", "baseline_comparison.csv")
SHAP_PATH = os.path.join(PROJECT_ROOT, "models", "shap_bundle.pkl")


@st.cache_data
def get_data():
    raw = load_raw(DATA_PATH)
    return clean_and_engineer(raw)


@st.cache_resource
def get_model():
    return joblib.load(MODEL_PATH)


@st.cache_resource
def get_summary():
    return joblib.load(SUMMARY_PATH)


@st.cache_data
def get_comparison():
    return pd.read_csv(COMPARISON_PATH)


@st.cache_resource
def get_shap_bundle():
    if os.path.exists(SHAP_PATH):
        return joblib.load(SHAP_PATH)
    return None


def missing_artifacts():
    missing = []
    if not os.path.exists(DATA_PATH):
        missing.append("data/Car_details_v3.csv")
    if not os.path.exists(MODEL_PATH):
        missing.append("models/best_model.pkl")
    if not os.path.exists(SUMMARY_PATH):
        missing.append("models/model_summary.pkl")
    return missing


# --------------------------------------------------------------------------
# Sidebar navigation
# --------------------------------------------------------------------------
st.sidebar.title("🚗 Car Price Predictor")
page = st.sidebar.radio(
    "Navigate",
    ["🏠 Home", "📊 Data Analysis", "🏆 Model Comparison", "🔮 Prediction", "🧠 Model Insights"],
)
st.sidebar.markdown("---")
st.sidebar.caption("Regression project · scikit-learn + XGBoost")

missing = missing_artifacts()
if missing:
    st.error(
        "Some files the app needs are missing: " + ", ".join(missing) +
        ". Run the notebooks in order (01 to 06) first. Notebook 06 saves the "
        "trained model and summary the app uses."
    )
    st.stop()

df = get_data()
model = get_model()
summary = get_summary()

# ==========================================================================
# HOME
# ==========================================================================
if page == "🏠 Home":
    st.title("🚗 Used Car Selling Price Predictor")
    st.markdown(
        """
        This app predicts what a used car should sell for based on its
        specs. It's trained on Indian used-car listings (`Car_details_v3.csv`).
        """
    )

    st.subheader("Project Objective")
    st.write(
        "Estimate a used car's **selling price** from things like its age, "
        "kilometres driven, engine specs and number of owners, so sellers can "
        "price fairly and buyers can spot a good deal."
    )

    st.subheader("Dataset at a Glance")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Listings", f"{len(df):,}")
    c2.metric("Features used", len(summary["feature_names"]))
    c3.metric("Median price", f"₹{df[TARGET].median():,.0f}")
    c4.metric("Price range", f"₹{df[TARGET].min():,.0f} – ₹{df[TARGET].max():,.0f}")

    st.subheader("Model Performance (held-out test set)")
    c1, c2, c3 = st.columns(3)
    c1.metric("R² Score", f"{summary['test_r2']:.3f}")
    c2.metric("MAE", f"₹{summary['test_mae']:,.0f}")
    c3.metric("RMSE", f"₹{summary['test_rmse']:,.0f}")
    st.caption(f"Final model: **{summary['model_name']}** (tuned with RandomizedSearchCV, picked out of 8 models)")

    st.subheader("How to use this app")
    st.markdown(
        """
        - **📊 Data Analysis** — look through the data.
        - **🏆 Model Comparison** — see how all 8 models scored.
        - **🔮 Prediction** — enter a car's specs and get a price estimate.
        - **🧠 Model Insights** — see what the model pays attention to.
        """
    )

# ==========================================================================
# DATA ANALYSIS
# ==========================================================================
elif page == "📊 Data Analysis":
    st.title("📊 Data Analysis")

    st.subheader("Dataset Preview")
    st.dataframe(df.head(20), use_container_width=True)

    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Statistical Summary")
        st.dataframe(df.describe().T, use_container_width=True)
    with c2:
        st.subheader("Missing Values")
        miss = df.isnull().sum()
        miss = miss[miss > 0]
        if len(miss):
            st.dataframe(miss.rename("missing_count"), use_container_width=True)
        else:
            st.success("No missing values in the cleaned dataset.")

    st.subheader("Interactive Exploration")
    num_cols = ["selling_price", "km_driven", "mileage", "engine", "max_power", "torque_nm", "seats", "car_age"]
    cat_cols = ["fuel", "seller_type", "transmission", "owner", "brand"]

    tab1, tab2, tab3 = st.tabs(["Distributions", "Price vs. Feature", "Correlation"])

    with tab1:
        col = st.selectbox("Choose a numeric feature", num_cols, index=0)
        fig = px.histogram(df, x=col, nbins=50, title=f"Distribution of {col}", color_discrete_sequence=["#2563eb"])
        st.plotly_chart(fig, use_container_width=True)

        cat_col = st.selectbox("Choose a categorical feature", cat_cols, index=0)
        counts = df[cat_col].value_counts().reset_index()
        counts.columns = [cat_col, "count"]
        fig2 = px.bar(counts, x=cat_col, y="count", title=f"Count by {cat_col}", color_discrete_sequence=["#16a34a"])
        st.plotly_chart(fig2, use_container_width=True)

    with tab2:
        x_col = st.selectbox("Feature vs. selling_price", [c for c in num_cols if c != "selling_price"])
        color_col = st.selectbox("Color by", ["None"] + cat_cols)
        fig3 = px.scatter(
            df, x=x_col, y="selling_price",
            color=None if color_col == "None" else color_col,
            opacity=0.5, title=f"selling_price vs {x_col}",
        )
        st.plotly_chart(fig3, use_container_width=True)

        cat_for_box = st.selectbox("Price distribution by category", cat_cols, key="box_cat")
        fig4 = px.box(df, x=cat_for_box, y="selling_price", title=f"selling_price by {cat_for_box}")
        st.plotly_chart(fig4, use_container_width=True)

    with tab3:
        corr = df[num_cols].corr()
        fig5 = px.imshow(corr, text_auto=".2f", color_continuous_scale="RdBu_r", title="Correlation Matrix")
        st.plotly_chart(fig5, use_container_width=True)

# ==========================================================================
# MODEL COMPARISON
# ==========================================================================
elif page == "🏆 Model Comparison":
    st.title("🏆 Model Comparison")
    st.write("All 8 models, compared with the same 5-fold cross-validation (default hyperparameters).")

    comparison = get_comparison()
    best_model_row = comparison.sort_values("CV R2 (mean)", ascending=False).iloc[0]

    def highlight_best(row):
        return ["background-color: #dcfce7" if row["Model"] == best_model_row["Model"] else "" for _ in row]

    st.dataframe(comparison.style.apply(highlight_best, axis=1), use_container_width=True)
    st.success(f"Best baseline model: **{best_model_row['Model']}** (CV R² = {best_model_row['CV R2 (mean)']:.3f}). After tuning, the final model used in this app is **{summary['model_name']}**.")

    c1, c2 = st.columns(2)
    with c1:
        fig = px.bar(
            comparison.sort_values("CV R2 (mean)"), x="CV R2 (mean)", y="Model", orientation="h",
            error_x="CV R2 (std)", title="Cross-Validated R² by Model", color_discrete_sequence=["#2563eb"],
        )
        st.plotly_chart(fig, use_container_width=True)
    with c2:
        fig2 = px.bar(
            comparison.sort_values("CV RMSE (mean)", ascending=False), x="CV RMSE (mean)", y="Model", orientation="h",
            title="Cross-Validated RMSE by Model (lower is better)", color_discrete_sequence=["#dc2626"],
        )
        st.plotly_chart(fig2, use_container_width=True)

    st.subheader("Final model, after hyperparameter tuning")
    c1, c2, c3 = st.columns(3)
    c1.metric("Final Model", summary["model_name"])
    c2.metric("Test R²", f"{summary['test_r2']:.3f}")
    c3.metric("Test RMSE", f"₹{summary['test_rmse']:,.0f}")
    st.caption("Tuned with RandomizedSearchCV (3-fold CV) and evaluated once on a held-out test set never used during training or tuning.")

# ==========================================================================
# PREDICTION
# ==========================================================================
elif page == "🔮 Prediction":
    st.title("🔮 Predict a Car's Selling Price")
    st.write("Enter the car's details below to get an instant price estimate from the trained model.")

    brands = sorted(df["brand"].unique().tolist())
    fuels = sorted(df["fuel"].unique().tolist())
    seller_types = sorted(df["seller_type"].unique().tolist())
    transmissions = sorted(df["transmission"].unique().tolist())
    owners = sorted(df["owner"].unique().tolist())

    with st.form("prediction_form"):
        c1, c2, c3 = st.columns(3)
        with c1:
            brand = st.selectbox("Brand", brands)
            year = st.number_input("Manufacturing Year", min_value=1990, max_value=CURRENT_YEAR, value=2017, step=1)
            km_driven = st.number_input("Kilometers Driven", min_value=0, max_value=1_000_000, value=40000, step=1000)
            seats = st.selectbox("Seats", [2, 4, 5, 6, 7, 8, 9, 10], index=2)
        with c2:
            fuel = st.selectbox("Fuel Type", fuels)
            transmission = st.selectbox("Transmission", transmissions)
            seller_type = st.selectbox("Seller Type", seller_types)
            owner = st.selectbox("Ownership", owners)
        with c3:
            mileage = st.number_input("Mileage (kmpl / km per kg)", min_value=0.0, max_value=50.0, value=18.0, step=0.1)
            engine = st.number_input("Engine Size (CC)", min_value=500, max_value=6000, value=1200, step=50)
            max_power = st.number_input("Max Power (bhp)", min_value=20.0, max_value=600.0, value=80.0, step=1.0)
            torque_nm = st.number_input("Torque (Nm, approx.)", min_value=20.0, max_value=1000.0, value=110.0, step=5.0)

        submitted = st.form_submit_button("Predict Selling Price", use_container_width=True)

    if submitted:
        errors = []
        if year > CURRENT_YEAR:
            errors.append("Manufacturing year cannot be in the future.")
        if km_driven < 0:
            errors.append("Kilometers driven cannot be negative.")
        if engine <= 0 or max_power <= 0:
            errors.append("Engine size and max power must be positive.")

        if errors:
            for e in errors:
                st.error(e)
        else:
            row = build_single_row(
                year=year, km_driven=km_driven, fuel=fuel, seller_type=seller_type,
                transmission=transmission, owner=owner, mileage=mileage, engine=engine,
                max_power=max_power, torque_nm=torque_nm, seats=seats, brand=brand,
            )
            prediction = predict_price(model, row)

            st.markdown("### 💰 Estimated Selling Price")
            st.markdown(f"## ₹ {prediction:,.0f}")

            margin = summary["test_mae"]
            st.info(
                f"On unseen data the model is typically off by about **₹{margin:,.0f}** (MAE), "
                f"so a realistic range is **₹{max(prediction - margin, 0):,.0f} – ₹{prediction + margin:,.0f}** "
                "rather than one exact number."
            )

            car_age = CURRENT_YEAR - year
            if car_age > 15 or km_driven > 200000:
                st.warning("This car is older or has more kilometres than most cars in the training data, so be extra careful with this estimate.")
            if brand == "Other":
                st.warning("This brand was rare in the training data (it's grouped as 'Other'), so the estimate may be less reliable.")

# ==========================================================================
# MODEL INSIGHTS
# ==========================================================================
elif page == "🧠 Model Insights":
    st.title("🧠 Model Insights & Explainability")

    st.subheader("Global Feature Importance")
    importance = summary.get("feature_importance")
    if importance:
        imp_df = pd.DataFrame({"feature": list(importance.keys()), "importance": list(importance.values())})
        imp_df = imp_df.sort_values("importance", ascending=False).head(15)
        fig = px.bar(
            imp_df.sort_values("importance"), x="importance", y="feature", orientation="h",
            title=f"Top 15 Feature Importances — {summary['model_name']}", color_discrete_sequence=["#7c3aed"],
        )
        st.plotly_chart(fig, use_container_width=True)

    st.markdown(
        """
        **What drives price predictions:**
        - **`max_power` and `engine`**: more powerful, bigger-engine cars cost more.
        - **`car_age`**: newer cars sell for more, and the price drops with each extra year.
        - **`km_driven`**: more kilometres lowers the predicted price a little.
        - **Brand and fuel type**: smaller adjustments on top of the specs above.
        """
    )

    shap_bundle = get_shap_bundle()
    if shap_bundle is not None:
        st.subheader("SHAP: How Features Push Predictions Up or Down")
        shap_values = shap_bundle["shap_values"]
        feature_names = shap_bundle["feature_names"]

        mean_abs_shap = np.abs(shap_values).mean(axis=0)
        shap_imp = pd.DataFrame({"feature": feature_names, "mean_|SHAP|": mean_abs_shap}).sort_values("mean_|SHAP|", ascending=False).head(15)
        fig_shap = px.bar(
            shap_imp.sort_values("mean_|SHAP|"), x="mean_|SHAP|", y="feature", orientation="h",
            title="Mean |SHAP value| per feature (test set)", color_discrete_sequence=["#0891b2"],
        )
        st.plotly_chart(fig_shap, use_container_width=True)
        st.caption(
            "A higher mean |SHAP value| means the feature moves individual predictions more, up or down. "
            "It's a different way of measuring importance, and it agrees with the ranking above."
        )
    else:
        st.info("Run notebook 06 to generate the SHAP explainability bundle for this page.")

    st.subheader("Model Summary")
    st.json({
        "final_model": summary["model_name"],
        "test_r2": round(summary["test_r2"], 4),
        "test_mae": round(summary["test_mae"], 2),
        "test_rmse": round(summary["test_rmse"], 2),
        "num_features": len(summary["feature_names"]),
    })
