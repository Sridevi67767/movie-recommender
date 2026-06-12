"""
Streamlit web app for the Credit Card Fraud Detector.
Run with:  streamlit run app.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from fraud_detector import (
    generate_dataset, preprocess, apply_smote,
    train_random_forest, predict_single, evaluate,
    FEATURE_COLS
)

st.set_page_config(page_title="Fraud Detector", page_icon="🛡️", layout="wide")

st.title("🛡️ Credit Card Fraud Detector")
st.caption("Random Forest classifier with SMOTE oversampling for imbalanced data")

# ── Train model once and cache ────────────────────────────────────────────────
@st.cache_resource
def load_model():
    df = generate_dataset(n_samples=10_000)
    X_train, X_test, y_train, y_test, scaler = preprocess(df)
    X_sm, y_sm = apply_smote(X_train, y_train)
    model = train_random_forest(X_sm, y_sm)
    return model, scaler, df, X_test, y_test

model, scaler, df, X_test, y_test = load_model()

# ── Tabs ──────────────────────────────────────────────────────────────────────
tab1, tab2, tab3 = st.tabs(["🔍 Predict Transaction", "📊 Model Performance", "📈 Dataset Stats"])

# ── Tab 1: Predict ────────────────────────────────────────────────────────────
with tab1:
    st.subheader("Enter transaction details")

    col1, col2 = st.columns(2)
    with col1:
        amount      = st.number_input("Amount ($)", 1.0, 9999.0, 45.0, step=10.0)
        hour        = st.slider("Transaction hour", 0, 23, 14)
        distance_km = st.number_input("Distance from last transaction (km)", 0, 5000, 3)
        tx_per_day  = st.slider("Transactions today", 0, 40, 2)
    with col2:
        is_foreign    = st.selectbox("Country", ["Home country", "Foreign country"])
        merchant_risk = st.selectbox("Merchant type",
                                     ["Low risk (grocery/restaurant)",
                                      "Medium risk (online retail)",
                                      "High risk (ATM/luxury)",
                                      "Very high risk (crypto exchange)"])

    # Encode inputs
    risk_map = {
        "Low risk (grocery/restaurant)": 0,
        "Medium risk (online retail)": 1,
        "High risk (ATM/luxury)": 2,
        "Very high risk (crypto exchange)": 4,
    }
    tx = {
        "amount": amount, "hour": hour, "distance_km": distance_km,
        "tx_per_day": tx_per_day,
        "is_foreign": 1 if is_foreign == "Foreign country" else 0,
        "merchant_risk": risk_map[merchant_risk],
        "v1": 0, "v2": 0, "v3": 0, "v4": 0, "v5": 0
    }

    if st.button("Analyze Transaction 🔍"):
        result = predict_single(model, scaler, tx)
        prob   = result["fraud_probability"]
        risk   = result["risk_level"]
        label  = result["prediction"]

        color = {"LOW": "green", "MEDIUM": "orange", "HIGH": "red"}[risk]
        st.markdown(f"### Verdict: :{color}[{label}]")
        st.progress(prob, text=f"Fraud probability: {prob:.1%}")

        cols = st.columns(3)
        cols[0].metric("Risk Level", risk)
        cols[1].metric("Fraud Probability", f"{prob:.1%}")
        cols[2].metric("Decision", label)

# ── Tab 2: Model Performance ──────────────────────────────────────────────────
with tab2:
    st.subheader("Random Forest — evaluation metrics")
    y_prob = model.predict_proba(X_test)[:, 1]
    y_pred = (y_prob >= 0.5).astype(int)

    from sklearn.metrics import classification_report, confusion_matrix, roc_curve, roc_auc_score
    report = classification_report(y_test, y_pred, target_names=["Legit", "Fraud"], output_dict=True)
    rpt_df = pd.DataFrame(report).T.round(3)
    st.dataframe(rpt_df, use_container_width=True)

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("**Confusion Matrix**")
        cm = confusion_matrix(y_test, y_pred)
        fig, ax = plt.subplots(figsize=(4, 3))
        ax.imshow(cm, cmap="Blues")
        for i in range(2):
            for j in range(2):
                ax.text(j, i, str(cm[i, j]), ha='center', va='center', fontsize=14, fontweight='bold')
        ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
        ax.set_xticklabels(["Pred Legit", "Pred Fraud"])
        ax.set_yticklabels(["Actual Legit", "Actual Fraud"])
        ax.set_title(f"ROC-AUC: {roc_auc_score(y_test, y_prob):.3f}", fontsize=11)
        plt.tight_layout()
        st.pyplot(fig)

    with col2:
        st.markdown("**Feature Importance**")
        feat_imp = pd.Series(model.feature_importances_, index=FEATURE_COLS).sort_values()
        fig2, ax2 = plt.subplots(figsize=(4, 3))
        feat_imp.plot(kind='barh', ax=ax2, color='steelblue')
        ax2.set_title("Feature importance", fontsize=11)
        plt.tight_layout()
        st.pyplot(fig2)

# ── Tab 3: Dataset Stats ──────────────────────────────────────────────────────
with tab3:
    st.subheader("Dataset overview")
    col1, col2, col3 = st.columns(3)
    col1.metric("Total transactions", f"{len(df):,}")
    col2.metric("Fraud transactions", f"{df['class'].sum():,}")
    col3.metric("Fraud rate", f"{df['class'].mean()*100:.1f}%")

    st.dataframe(df.describe().round(2), use_container_width=True)
    st.caption("Tip: Swap the `generate_dataset()` call with `pd.read_csv('creditcard.csv')` to use real Kaggle data.")
