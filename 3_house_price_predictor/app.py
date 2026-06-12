"""
Streamlit web app for the House Price Predictor.
Run with:  streamlit run app.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from house_price import (
    load_data, preprocess, engineer_features,
    train_gradient_boosting, train_random_forest,
    evaluate, predict_price, FEATURE_COLS
)

st.set_page_config(page_title="House Price Predictor", page_icon="🏠", layout="wide")
st.title("🏠 House Price Predictor")
st.caption("Gradient Boosting Regressor trained on California Housing dataset")

# ── Load & train once ────────────────────────────────────────────────────────
@st.cache_resource
def setup():
    df = load_data()
    X_train, X_test, y_train, y_test, scaler = preprocess(df)
    model = train_gradient_boosting(X_train, y_train)
    rf    = train_random_forest(X_train, y_train)
    return model, rf, scaler, df, X_test, y_test

model, rf, scaler, df, X_test, y_test = setup()

tab1, tab2, tab3 = st.tabs(["🏡 Predict Price", "📊 Model Analysis", "🗺️ Dataset Explorer"])

# ── Tab 1: Predict ────────────────────────────────────────────────────────────
with tab1:
    st.subheader("Enter house details")
    col1, col2, col3 = st.columns(3)

    with col1:
        med_inc   = st.slider("Median Income (×$10k)", 0.5, 15.0, 5.0, step=0.1)
        house_age = st.slider("House Age (years)", 1, 52, 15)
        ave_rooms = st.slider("Average Rooms", 1.0, 20.0, 6.0, step=0.5)

    with col2:
        ave_bedrms = st.slider("Average Bedrooms", 1.0, 6.0, 1.0, step=0.1)
        population = st.number_input("Block Population", 100, 35000, 1200, step=100)
        ave_occup  = st.slider("Average Occupancy", 1.0, 10.0, 2.8, step=0.1)

    with col3:
        latitude  = st.slider("Latitude",  32.5, 42.0, 37.5, step=0.1,
                              help="California: 32.5 (south) to 42.0 (north)")
        longitude = st.slider("Longitude", -124.5, -114.0, -122.0, step=0.1,
                              help="California: -124.5 (west coast) to -114 (inland)")

    house = {
        "MedInc": med_inc, "HouseAge": house_age, "AveRooms": ave_rooms,
        "AveBedrms": ave_bedrms, "Population": population, "AveOccup": ave_occup,
        "Latitude": latitude, "Longitude": longitude
    }

    result = predict_price(model, scaler, house)

    st.markdown("---")
    c1, c2, c3 = st.columns(3)
    c1.metric("Estimated Price", result["estimated_price"])
    c2.metric("Low Estimate (−10%)", result["price_low"])
    c3.metric("High Estimate (+10%)", result["price_high"])

    # Feature contribution bar
    st.markdown("**Key value drivers for this property:**")
    drivers = {
        "Income level":    med_inc / 15,
        "Location (lat)":  1 - abs(latitude - 37) / 10,
        "House size":      ave_rooms / 20,
        "Newer build":     1 - house_age / 52,
        "Low occupancy":   1 - min(ave_occup / 10, 1),
    }
    df_drv = pd.DataFrame({"Driver": list(drivers.keys()), "Score": list(drivers.values())})
    fig, ax = plt.subplots(figsize=(7, 2.5))
    colors = ["steelblue" if v >= 0.5 else "lightcoral" for v in df_drv["Score"]]
    ax.barh(df_drv["Driver"], df_drv["Score"], color=colors)
    ax.set_xlim(0, 1)
    ax.set_xlabel("Relative contribution (0–1)")
    ax.axvline(0.5, color='gray', linestyle='--', alpha=0.5)
    plt.tight_layout()
    st.pyplot(fig)


# ── Tab 2: Model Analysis ─────────────────────────────────────────────────────
with tab2:
    st.subheader("Model performance")
    y_pred = model.predict(X_test)
    from sklearn.metrics import r2_score, mean_absolute_error
    import numpy as np

    c1, c2, c3 = st.columns(3)
    c1.metric("R² Score", f"{r2_score(y_test, y_pred):.3f}")
    c2.metric("MAE", f"${mean_absolute_error(y_test, y_pred)*100_000:,.0f}")
    c3.metric("RMSE", f"${np.sqrt(np.mean((y_test - y_pred)**2))*100_000:,.0f}")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("**Actual vs Predicted**")
        fig, ax = plt.subplots(figsize=(5, 4))
        ax.scatter(y_test, y_pred, alpha=0.3, s=5, color='steelblue')
        lo, hi = y_test.min(), y_test.max()
        ax.plot([lo, hi], [lo, hi], 'r--', label='Perfect prediction')
        ax.set_xlabel("Actual Price ($100k)")
        ax.set_ylabel("Predicted Price ($100k)")
        ax.set_title("Actual vs Predicted")
        ax.legend()
        plt.tight_layout()
        st.pyplot(fig)

    with col2:
        st.markdown("**Feature Importance (Random Forest)**")
        feat_imp = pd.Series(rf.feature_importances_, index=FEATURE_COLS).sort_values()
        fig2, ax2 = plt.subplots(figsize=(5, 4))
        feat_imp.plot(kind='barh', ax=ax2, color='steelblue')
        ax2.set_title("Feature Importance")
        plt.tight_layout()
        st.pyplot(fig2)


# ── Tab 3: Dataset Explorer ───────────────────────────────────────────────────
with tab3:
    st.subheader("California Housing Dataset")
    st.dataframe(df.head(100), use_container_width=True)
    st.markdown(f"**{len(df):,} total records** | Price range: ${df['price_usd'].min():,.0f} – ${df['price_usd'].max():,.0f}")

    fig, ax = plt.subplots(figsize=(8, 3))
    ax.hist(df["price_usd"] / 1000, bins=60, color='steelblue', edgecolor='white')
    ax.set_xlabel("Price ($thousands)")
    ax.set_ylabel("Count")
    ax.set_title("House Price Distribution")
    plt.tight_layout()
    st.pyplot(fig)
