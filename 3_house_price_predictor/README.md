# 🏠 House Price Predictor

Regression pipeline comparing 4 models on the California Housing dataset.

## Models compared
| Model | Typical R² |
|---|---|
| Linear Regression | ~0.60 |
| Ridge Regression | ~0.61 |
| Random Forest | ~0.81 |
| Gradient Boosting | ~0.84 |

## Key ML Concepts Demonstrated
- **Feature engineering** — derived features from raw data
- **Regularization** — Ridge (L2) to handle multicollinearity
- **Ensemble methods** — Random Forest & Gradient Boosting
- **Regression metrics** — MAE, RMSE, R²
- **Feature importance** — what drives house prices

## Tech Stack
- `scikit-learn` — models, metrics, California Housing dataset
- `pandas` / `numpy` — data manipulation
- `streamlit` — 3-tab web app
- `matplotlib` / `seaborn` — EDA + charts

## Project Structure
```
3_house_price_predictor/
├── house_price.py   # Data loading, feature engineering, models, evaluation
├── app.py           # Streamlit app (Predict / Analysis / Explorer tabs)
├── notebook.ipynb   # Full EDA + model comparison walkthrough
├── requirements.txt
└── README.md
```

## Run locally

```bash
pip install -r requirements.txt

# CLI — trains all 4 models and compares
python house_price.py

# Web app
streamlit run app.py

# Jupyter
jupyter notebook notebook.ipynb
```

## No download needed!
The California Housing dataset is built into scikit-learn — just `pip install scikit-learn` and you're ready to go.

## What to tell interviewers
> "I benchmarked four regression models — from Linear Regression as a baseline to Gradient Boosting — and compared them using MAE, RMSE, and R². I also did feature engineering: deriving ratios like rooms_per_person that capture relationships the raw features miss."
