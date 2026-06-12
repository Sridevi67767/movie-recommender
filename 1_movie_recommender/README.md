# 🎬 Movie Recommendation System

A content-based movie recommender built with Python and scikit-learn.

## How it works

1. Each movie's genres are converted into a **TF-IDF vector**
2. **Cosine similarity** measures how close two movies are in genre-space
3. Top-N most similar movies are returned as recommendations

## Tech Stack
- `pandas` — data handling
- `scikit-learn` — TF-IDF vectorizer & cosine similarity
- `streamlit` — web UI
- `matplotlib` / `seaborn` — visualizations (notebook)

## Project Structure
```
1_movie_recommender/
├── recommender.py   # Core model class
├── app.py           # Streamlit web app
├── notebook.ipynb   # Full EDA + model walkthrough
├── requirements.txt
└── README.md
```

## Run locally

```bash
pip install -r requirements.txt

# Command-line demo
python recommender.py

# Web app
streamlit run app.py

# Jupyter notebook
jupyter notebook notebook.ipynb
```

## Example output
```
Movies similar to 'Inception':
   title                    genres                  year  rating  similarity_score
1  The Dark Knight          Action Crime Thriller   2008  9.0     0.7071
2  The Matrix               Action Sci-Fi           1999  8.7     0.6667
3  Mad Max: Fury Road       Action Adventure Sci-Fi 2015  8.1     0.6667
4  Avengers: Endgame        Action Adventure Sci-Fi 2019  8.4     0.6667
5  Blade Runner 2049        Action Drama Mystery... 2017  8.0     0.5270
```

## What to tell interviewers
> "I built a content-based recommender using TF-IDF to vectorize movie genres and cosine similarity to rank movies by feature closeness. The same core technique powers early-stage recommendation systems at streaming platforms."
