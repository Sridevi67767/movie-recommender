"""
House Price Predictor
----------------------
Regression pipeline using Linear Regression, Ridge, and Random Forest.
Dataset: California Housing (built into scikit-learn — no download needed).
"""

import numpy as np
import pandas as pd
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
import warnings
warnings.filterwarnings("ignore")


# ── 1. DATA ──────────────────────────────────────────────────────────────────

def load_data() -> pd.DataFrame:
    """
    Load the California Housing dataset (built into scikit-learn).
    Target: median house price in $100,000s.

    Features
    --------
    MedInc      : Median income in the block (in tens of thousands $)
    HouseAge    : Median house age in block
    AveRooms    : Average number of rooms per household
    AveBedrms   : Average number of bedrooms per household
    Population  : Block population
    AveOccup    : Average household occupancy
    Latitude    : Block latitude
    Longitude   : Block longitude
    """
    raw = fetch_california_housing(as_frame=True)
    df  = raw.frame.copy()
    df.rename(columns={"MedHouseVal": "price"}, inplace=True)
    df["price_usd"] = df["price"] * 100_000   # Convert to actual USD
    return df


# ── 2. FEATURE ENGINEERING ────────────────────────────────────────────────────

def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add derived features that help the model."""
    df = df.copy()
    df["rooms_per_person"]    = df["AveRooms"]   / df["AveOccup"].clip(1)
    df["bedrooms_per_room"]   = df["AveBedrms"]  / df["AveRooms"].clip(1)
    df["income_per_room"]     = df["MedInc"]     / df["AveRooms"].clip(1)
    df["log_population"]      = np.log1p(df["Population"])
    return df

FEATURE_COLS = [
    "MedInc", "HouseAge", "AveRooms", "AveBedrms",
    "AveOccup", "Latitude", "Longitude",
    "rooms_per_person", "bedrooms_per_room", "income_per_room", "log_population"
]
TARGET_COL = "price"


# ── 3. PREPROCESSING ──────────────────────────────────────────────────────────

def preprocess(df: pd.DataFrame):
    df = engineer_features(df)
    X = df[FEATURE_COLS]
    y = df[TARGET_COL]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    scaler  = StandardScaler()
    X_train_s = pd.DataFrame(scaler.fit_transform(X_train), columns=FEATURE_COLS)
    X_test_s  = pd.DataFrame(scaler.transform(X_test),      columns=FEATURE_COLS)

    return X_train_s, X_test_s, y_train, y_test, scaler


# ── 4. MODELS ─────────────────────────────────────────────────────────────────

def train_linear(X_train, y_train):
    model = LinearRegression()
    model.fit(X_train, y_train)
    return model


def train_ridge(X_train, y_train, alpha: float = 1.0):
    model = Ridge(alpha=alpha)
    model.fit(X_train, y_train)
    return model


def train_random_forest(X_train, y_train):
    model = RandomForestRegressor(
        n_estimators=100, max_depth=10,
        random_state=42, n_jobs=-1
    )
    model.fit(X_train, y_train)
    return model


def train_gradient_boosting(X_train, y_train):
    model = GradientBoostingRegressor(
        n_estimators=200, learning_rate=0.05,
        max_depth=4, random_state=42
    )
    model.fit(X_train, y_train)
    return model


# ── 5. EVALUATION ─────────────────────────────────────────────────────────────

def evaluate(model, X_test, y_test, model_name: str) -> dict:
    y_pred = model.predict(X_test)
    mae  = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2   = r2_score(y_test, y_pred)

    print(f"\n{'='*50}")
    print(f"  {model_name}")
    print(f"{'='*50}")
    print(f"  MAE  (Mean Abs Error)   : {mae:.4f}  (${mae*100_000:,.0f})")
    print(f"  RMSE (Root Mean Sq Err) : {rmse:.4f}  (${rmse*100_000:,.0f})")
    print(f"  R²   (Variance explained): {r2:.4f}  ({r2*100:.1f}%)")
    return {"name": model_name, "MAE": mae, "RMSE": rmse, "R2": r2, "preds": y_pred}


def predict_price(model, scaler, house: dict) -> dict:
    """
    Predict price for a single house described by a dict.

    Parameters
    ----------
    house : dict with keys from FEATURE_COLS (raw, un-scaled)

    Returns
    -------
    dict with estimated_price_usd, confidence_interval, formatted string
    """
    # Derive engineered features
    h = house.copy()
    ave_occ = max(h.get("AveOccup", 3), 1)
    ave_rooms = max(h.get("AveRooms", 5), 1)
    h["rooms_per_person"]  = ave_rooms / ave_occ
    h["bedrooms_per_room"] = h.get("AveBedrms", 1) / ave_rooms
    h["income_per_room"]   = h.get("MedInc", 3) / ave_rooms
    h["log_population"]    = np.log1p(h.get("Population", 1000))

    row = pd.DataFrame([[h.get(c, 0) for c in FEATURE_COLS]], columns=FEATURE_COLS)
    row_s = scaler.transform(row)
    pred = model.predict(row_s)[0]
    price_usd = pred * 100_000

    return {
        "estimated_price":     f"${price_usd:,.0f}",
        "price_low":           f"${price_usd * 0.9:,.0f}",
        "price_high":          f"${price_usd * 1.1:,.0f}",
        "raw_prediction":      round(pred, 4),
    }


# ── 6. MAIN ───────────────────────────────────────────────────────────────────

def main():
    print("Loading California Housing dataset...")
    df = load_data()
    print(f"Dataset: {df.shape[0]:,} rows, {df.shape[1]} columns")

    X_train, X_test, y_train, y_test, scaler = preprocess(df)

    # Train all models
    models = {
        "Linear Regression":    train_linear(X_train, y_train),
        "Ridge Regression":     train_ridge(X_train, y_train),
        "Random Forest":        train_random_forest(X_train, y_train),
        "Gradient Boosting":    train_gradient_boosting(X_train, y_train),
    }

    # Evaluate all
    results = []
    for name, model in models.items():
        results.append(evaluate(model, X_test, y_test, name))

    # Comparison table
    print("\n\n=== MODEL COMPARISON ===")
    comp = pd.DataFrame([{k: v for k, v in r.items() if k != 'preds'} for r in results])
    comp = comp.set_index("name").round(4)
    print(comp.to_string())

    # Single prediction demo using best model (Gradient Boosting)
    best_model = models["Gradient Boosting"]
    print("\n\n--- Single House Prediction Demo ---")
    house = {
        "MedInc": 5.0,     "HouseAge": 15,    "AveRooms": 6.0,
        "AveBedrms": 1.0,  "Population": 800,  "AveOccup": 2.8,
        "Latitude": 37.5,  "Longitude": -122.0
    }
    print(f"Input: {house}")
    print(predict_price(best_model, scaler, house))

    return models, scaler, df


if __name__ == "__main__":
    main()
