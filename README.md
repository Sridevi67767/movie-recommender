# 🚀 ML Projects — Amazon Summer School Internship

Three complete beginner-friendly ML projects, each with:
- ✅ Core Python model (`recommender.py` / `fraud_detector.py` / `house_price.py`)
- ✅ Streamlit web app (`app.py`)
- ✅ Jupyter notebook with full EDA + walkthrough (`notebook.ipynb`)
- ✅ `requirements.txt` + `README.md`

---

## Projects

| # | Project | Technique | Dataset | Key concept |
|---|---------|-----------|---------|-------------|
| 1 | 🎬 Movie Recommender | TF-IDF + Cosine Similarity | Built-in sample (swap with MovieLens) | Content-based filtering |
| 2 | 💳 Fraud Detector | Random Forest + SMOTE | Synthetic (swap with Kaggle creditcard.csv) | Class imbalance |
| 3 | 🏠 House Price Predictor | Linear → Gradient Boosting | California Housing (sklearn built-in) | Regression + feature engineering |

---

## Quick Start (any project)

```bash
# 1. Go into a project folder
cd 1_movie_recommender    # or 2_fraud_detector / 3_house_price_predictor

# 2. Install dependencies
pip install -r requirements.txt

# 3a. Run the command-line demo
python recommender.py       # or fraud_detector.py / house_price.py

# 3b. OR launch the web app
streamlit run app.py

# 3c. OR open the notebook
jupyter notebook notebook.ipynb
```

---

## What these projects demonstrate

### Project 1 — Movie Recommender
- TF-IDF vectorization on text (genres)
- Cosine similarity to rank items by feature closeness
- Content-based vs collaborative filtering (concept explained in notebook)

### Project 2 — Fraud Detector
- Binary classification on severely imbalanced data
- SMOTE oversampling to balance training set
- Precision / Recall / F1 / ROC-AUC as the right metrics (not accuracy!)
- Feature importance with Random Forest

### Project 3 — House Price Predictor
- End-to-end regression pipeline
- Feature engineering (derived features)
- Model comparison: Linear → Ridge → Random Forest → Gradient Boosting
- MAE, RMSE, R² evaluation metrics

---

## GitHub Setup (push to GitHub in 5 minutes)

```bash
# From the ml_projects root folder
git init
git add .
git commit -m "Add ML portfolio projects"
gh repo create ml-portfolio --public --push
```

Or manually on github.com → New repo → upload files.

---

## Interview talking points

**Q: What was the hardest part?**
> "Handling class imbalance in the fraud detector — naive models achieve 98% accuracy just by predicting 'legit' every time. I used SMOTE and switched to precision/recall metrics."

**Q: How would you scale the movie recommender?**
> "For millions of movies, TF-IDF + cosine similarity is too slow. I'd switch to approximate nearest neighbour search (FAISS) and add collaborative filtering using user watch history."

**Q: What's the difference between MAE and RMSE?**
> "RMSE penalises large errors more heavily because it squares them first — better when big prediction errors are especially bad. MAE treats all errors equally — better when all errors matter the same."
