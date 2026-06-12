# 💳 Credit Card Fraud Detector

Binary classification on imbalanced transaction data using ML.

## Key ML Concepts Demonstrated
- **Class imbalance handling** with SMOTE oversampling
- **Logistic Regression** vs **Random Forest** comparison
- **Precision / Recall tradeoff** — critical in fraud detection
- **ROC-AUC** as evaluation metric
- **Feature importance** analysis

## Tech Stack
- `scikit-learn` — models, metrics, preprocessing
- `imbalanced-learn` — SMOTE oversampling
- `pandas` / `numpy` — data handling
- `streamlit` — web UI
- `matplotlib` / `seaborn` — visualizations

## Project Structure
```
2_fraud_detector/
├── fraud_detector.py   # Dataset, preprocessing, training, evaluation
├── app.py              # Streamlit web app (3 tabs)
├── notebook.ipynb      # Full walkthrough with plots
├── requirements.txt
└── README.md
```

## Run locally

```bash
pip install -r requirements.txt

# CLI demo
python fraud_detector.py

# Web app (3 tabs: predict / metrics / dataset)
streamlit run app.py

# Jupyter
jupyter notebook notebook.ipynb
```

## Using Real Data (Kaggle)
1. Download [Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) from Kaggle
2. In `fraud_detector.py`, replace `generate_dataset()` with:
   ```python
   df = pd.read_csv('creditcard.csv')
   df.rename(columns={'Class': 'class'}, inplace=True)
   ```

## What to tell interviewers
> "I tackled class imbalance — a core challenge in fraud detection — using SMOTE oversampling and `class_weight='balanced'`. I compared Logistic Regression and Random Forest on ROC-AUC and Precision-Recall, which are the right metrics for imbalanced classification (accuracy is misleading here)."
