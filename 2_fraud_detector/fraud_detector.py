"""
Credit Card Fraud Detector
---------------------------
Binary classification on imbalanced transaction data.
Techniques: Logistic Regression, Random Forest, SMOTE oversampling.
Dataset: synthetic (mirrors the Kaggle Credit Card Fraud dataset structure).
         Swap `generate_dataset()` with pd.read_csv('creditcard.csv') for the real data.
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    classification_report, confusion_matrix,
    roc_auc_score, precision_recall_curve, average_precision_score
)
import warnings
warnings.filterwarnings("ignore")

# ── 1. SYNTHETIC DATASET ──────────────────────────────────────────────────────

def generate_dataset(n_samples: int = 10_000, fraud_ratio: float = 0.02,
                     random_state: int = 42) -> pd.DataFrame:
    """
    Generate a synthetic transaction dataset that mirrors creditcard.csv.
    Real-world fraud datasets are ~0.17% positive — we use 2% here for demo clarity.

    Features
    --------
    amount        : Transaction amount in USD
    hour          : Hour of day (0–23)
    distance_km   : Distance from last transaction location
    tx_per_day    : Number of transactions by this card today
    is_foreign    : 1 if transaction is in a foreign country
    merchant_risk : Encoded merchant risk level (0–4)
    v1..v5        : Anonymized PCA features (like real dataset)
    """
    rng = np.random.RandomState(random_state)
    n_fraud  = int(n_samples * fraud_ratio)
    n_legit  = n_samples - n_fraud

    def make_legit(n):
        return pd.DataFrame({
            "amount":        rng.exponential(scale=80,  size=n).clip(1, 5000),
            "hour":          rng.choice(range(6, 23),   size=n),
            "distance_km":   rng.exponential(scale=10,  size=n).clip(0, 200),
            "tx_per_day":    rng.poisson(lam=3,         size=n).clip(0, 20),
            "is_foreign":    rng.binomial(1, 0.05,      size=n),
            "merchant_risk": rng.choice([0, 1, 2],      size=n, p=[0.6, 0.3, 0.1]),
            "v1": rng.normal(0, 1, n),
            "v2": rng.normal(0, 1, n),
            "v3": rng.normal(0, 1, n),
            "v4": rng.normal(0, 1, n),
            "v5": rng.normal(0, 1, n),
            "class": 0,
        })

    def make_fraud(n):
        return pd.DataFrame({
            "amount":        rng.exponential(scale=500, size=n).clip(100, 9999),
            "hour":          rng.choice(range(0, 6),    size=n),
            "distance_km":   rng.exponential(scale=400, size=n).clip(50, 5000),
            "tx_per_day":    rng.poisson(lam=10,        size=n).clip(5, 40),
            "is_foreign":    rng.binomial(1, 0.6,       size=n),
            "merchant_risk": rng.choice([2, 3, 4],      size=n, p=[0.3, 0.4, 0.3]),
            "v1": rng.normal(-2, 1.5, n),
            "v2": rng.normal( 2, 1.5, n),
            "v3": rng.normal(-1, 1.5, n),
            "v4": rng.normal( 1, 1.5, n),
            "v5": rng.normal(-1, 1.5, n),
            "class": 1,
        })

    data = pd.concat([make_legit(n_legit), make_fraud(n_fraud)], ignore_index=True)
    return data.sample(frac=1, random_state=random_state).reset_index(drop=True)


# ── 2. PREPROCESSING ─────────────────────────────────────────────────────────

FEATURE_COLS = ["amount", "hour", "distance_km", "tx_per_day",
                "is_foreign", "merchant_risk", "v1", "v2", "v3", "v4", "v5"]
TARGET_COL   = "class"


def preprocess(df: pd.DataFrame):
    """Scale features and split into train/test."""
    X = df[FEATURE_COLS]
    y = df[TARGET_COL]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    scaler  = StandardScaler()
    X_train = pd.DataFrame(scaler.fit_transform(X_train), columns=FEATURE_COLS)
    X_test  = pd.DataFrame(scaler.transform(X_test),      columns=FEATURE_COLS)

    return X_train, X_test, y_train, y_test, scaler


def apply_smote(X_train, y_train):
    """
    SMOTE = Synthetic Minority Over-sampling Technique.
    Creates synthetic fraud samples so the model sees more examples.
    Requires: pip install imbalanced-learn
    """
    try:
        from imblearn.over_sampling import SMOTE
        sm = SMOTE(random_state=42)
        X_res, y_res = sm.fit_resample(X_train, y_train)
        print(f"After SMOTE — class distribution: {pd.Series(y_res).value_counts().to_dict()}")
        return X_res, y_res
    except ImportError:
        print("imbalanced-learn not installed. Using class_weight='balanced' instead.")
        return X_train, y_train


# ── 3. MODELS ─────────────────────────────────────────────────────────────────

def train_logistic(X_train, y_train):
    model = LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42)
    model.fit(X_train, y_train)
    return model


def train_random_forest(X_train, y_train):
    model = RandomForestClassifier(
        n_estimators=100, class_weight="balanced",
        random_state=42, n_jobs=-1
    )
    model.fit(X_train, y_train)
    return model


# ── 4. EVALUATION ─────────────────────────────────────────────────────────────

def evaluate(model, X_test, y_test, model_name: str):
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    print(f"\n{'='*55}")
    print(f"  {model_name}")
    print(f"{'='*55}")
    print(classification_report(y_test, y_pred, target_names=["Legit", "Fraud"]))
    print(f"ROC-AUC score : {roc_auc_score(y_test, y_prob):.4f}")
    print(f"Avg Precision : {average_precision_score(y_test, y_prob):.4f}")
    print(f"\nConfusion Matrix:")
    cm = confusion_matrix(y_test, y_pred)
    print(pd.DataFrame(cm,
                       index=["Actual Legit", "Actual Fraud"],
                       columns=["Pred Legit", "Pred Fraud"]))
    return y_prob


def predict_single(model, scaler, transaction: dict) -> dict:
    """
    Predict whether a single transaction is fraudulent.

    Parameters
    ----------
    transaction : dict with keys matching FEATURE_COLS

    Returns
    -------
    dict with keys: prediction, fraud_probability, risk_level
    """
    row = pd.DataFrame([{col: transaction.get(col, 0) for col in FEATURE_COLS}])
    row_scaled = scaler.transform(row)
    prob = model.predict_proba(row_scaled)[0][1]
    pred = int(prob >= 0.5)
    risk = "HIGH" if prob >= 0.7 else "MEDIUM" if prob >= 0.4 else "LOW"
    return {"prediction": "FRAUD" if pred else "LEGIT",
            "fraud_probability": round(prob, 4),
            "risk_level": risk}


# ── 5. MAIN ───────────────────────────────────────────────────────────────────

def main():
    print("Generating dataset...")
    df = generate_dataset(n_samples=10_000)
    print(f"Dataset: {len(df)} rows | Fraud: {df['class'].sum()} ({df['class'].mean()*100:.1f}%)")

    X_train, X_test, y_train, y_test, scaler = preprocess(df)
    X_train_sm, y_train_sm = apply_smote(X_train, y_train)

    # Train both models
    lr_model = train_logistic(X_train_sm, y_train_sm)
    rf_model = train_random_forest(X_train_sm, y_train_sm)

    # Evaluate
    evaluate(lr_model, X_test, y_test, "Logistic Regression")
    evaluate(rf_model, X_test, y_test, "Random Forest")

    # Feature importance (Random Forest)
    feat_imp = pd.Series(rf_model.feature_importances_, index=FEATURE_COLS)
    print("\nTop feature importances (Random Forest):")
    print(feat_imp.sort_values(ascending=False).round(4).to_string())

    # Single transaction prediction demo
    print("\n--- Single Transaction Demo ---")
    normal_tx = {"amount": 45, "hour": 14, "distance_km": 3, "tx_per_day": 2,
                 "is_foreign": 0, "merchant_risk": 0, "v1": 0, "v2": 0, "v3": 0, "v4": 0, "v5": 0}
    fraud_tx  = {"amount": 4999, "hour": 3, "distance_km": 2800, "tx_per_day": 15,
                 "is_foreign": 1, "merchant_risk": 4, "v1": -2, "v2": 2, "v3": -1, "v4": 1, "v5": -1}

    print("\nNormal transaction:")
    print(predict_single(rf_model, scaler, normal_tx))
    print("\nSuspicious transaction:")
    print(predict_single(rf_model, scaler, fraud_tx))

    return rf_model, scaler, df


if __name__ == "__main__":
    main()
