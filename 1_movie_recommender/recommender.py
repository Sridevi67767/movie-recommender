"""
Movie Recommendation System
----------------------------
Uses TF-IDF vectorization + cosine similarity on movie genres & descriptions.
Dataset: MovieLens (loaded from a small built-in sample; swap with full dataset easily).
"""

import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# ── 1. DATA ──────────────────────────────────────────────────────────────────

# Sample dataset — replace with MovieLens CSV for a real project
MOVIES = [
    {"title": "The Dark Knight",         "genres": "Action Crime Thriller",          "year": 2008, "rating": 9.0},
    {"title": "Inception",               "genres": "Action Adventure Sci-Fi Thriller","year": 2010, "rating": 8.8},
    {"title": "The Godfather",           "genres": "Crime Drama",                     "year": 1972, "rating": 9.2},
    {"title": "Interstellar",            "genres": "Adventure Drama Sci-Fi",          "year": 2014, "rating": 8.6},
    {"title": "Pulp Fiction",            "genres": "Crime Drama Thriller",            "year": 1994, "rating": 8.9},
    {"title": "The Matrix",              "genres": "Action Sci-Fi",                   "year": 1999, "rating": 8.7},
    {"title": "Forrest Gump",            "genres": "Drama Romance",                   "year": 1994, "rating": 8.8},
    {"title": "Avengers: Endgame",       "genres": "Action Adventure Sci-Fi",         "year": 2019, "rating": 8.4},
    {"title": "La La Land",              "genres": "Drama Music Romance",             "year": 2016, "rating": 8.0},
    {"title": "Parasite",                "genres": "Comedy Drama Thriller",           "year": 2019, "rating": 8.5},
    {"title": "The Shawshank Redemption","genres": "Drama",                           "year": 1994, "rating": 9.3},
    {"title": "Spirited Away",           "genres": "Animation Adventure Family Fantasy","year": 2001,"rating": 8.6},
    {"title": "The Prestige",            "genres": "Drama Mystery Sci-Fi Thriller",   "year": 2006, "rating": 8.5},
    {"title": "Blade Runner 2049",       "genres": "Action Drama Mystery Sci-Fi",     "year": 2017, "rating": 8.0},
    {"title": "No Country for Old Men",  "genres": "Crime Drama Thriller",            "year": 2007, "rating": 8.2},
    {"title": "Dune",                    "genres": "Action Adventure Drama Sci-Fi",   "year": 2021, "rating": 8.0},
    {"title": "Whiplash",                "genres": "Drama Music",                     "year": 2014, "rating": 8.5},
    {"title": "Mad Max: Fury Road",      "genres": "Action Adventure Sci-Fi",         "year": 2015, "rating": 8.1},
    {"title": "Her",                     "genres": "Drama Romance Sci-Fi",            "year": 2013, "rating": 8.0},
    {"title": "Knives Out",              "genres": "Comedy Crime Drama Mystery",      "year": 2019, "rating": 7.9},
    {"title": "Everything Everywhere",   "genres": "Action Adventure Comedy Drama Sci-Fi","year": 2022,"rating": 7.8},
    {"title": "A Beautiful Mind",        "genres": "Biography Drama",                 "year": 2001, "rating": 8.2},
    {"title": "Eternal Sunshine",        "genres": "Drama Romance Sci-Fi",            "year": 2004, "rating": 8.3},
    {"title": "WALL-E",                  "genres": "Animation Adventure Family Romance Sci-Fi","year": 2008,"rating": 8.4},
    {"title": "The Grand Budapest Hotel","genres": "Adventure Comedy Crime Drama",    "year": 2014, "rating": 8.1},
]

df = pd.DataFrame(MOVIES)


# ── 2. MODEL ─────────────────────────────────────────────────────────────────

class MovieRecommender:
    """Content-based recommender using TF-IDF + cosine similarity."""

    def __init__(self, dataframe: pd.DataFrame):
        self.df = dataframe.copy().reset_index(drop=True)
        self.tfidf = TfidfVectorizer(stop_words="english")
        self.tfidf_matrix = self.tfidf.fit_transform(self.df["genres"])
        self.sim_matrix = cosine_similarity(self.tfidf_matrix, self.tfidf_matrix)

    def recommend(self, title: str, n: int = 5) -> pd.DataFrame:
        """
        Return the top-n most similar movies to `title`.

        Parameters
        ----------
        title : str   Exact movie title (case-insensitive)
        n     : int   Number of recommendations to return

        Returns
        -------
        pd.DataFrame with columns: title, genres, year, rating, similarity_score
        """
        # Find index (case-insensitive)
        mask = self.df["title"].str.lower() == title.lower()
        if not mask.any():
            raise ValueError(f"Movie '{title}' not found. Available titles:\n" +
                             "\n".join(self.df["title"].tolist()))

        idx = mask.idxmax()
        scores = list(enumerate(self.sim_matrix[idx]))
        scores = sorted(scores, key=lambda x: x[1], reverse=True)

        # Exclude the query movie itself
        top_indices = [i for i, _ in scores if i != idx][:n]
        top_scores  = [s for i, s in scores if i != idx][:n]

        result = self.df.iloc[top_indices][["title", "genres", "year", "rating"]].copy()
        result["similarity_score"] = [round(s, 4) for s in top_scores]
        result = result.reset_index(drop=True)
        result.index += 1   # 1-based ranking
        return result

    def recommend_by_genres(self, genres: list, n: int = 5) -> pd.DataFrame:
        """
        Recommend movies based on a list of genre strings.
        Useful when the user hasn't watched any specific movie.
        """
        query_vec = self.tfidf.transform([" ".join(genres)])
        scores = cosine_similarity(query_vec, self.tfidf_matrix).flatten()
        top_indices = scores.argsort()[::-1][:n]

        result = self.df.iloc[top_indices][["title", "genres", "year", "rating"]].copy()
        result["similarity_score"] = [round(scores[i], 4) for i in top_indices]
        result = result.reset_index(drop=True)
        result.index += 1
        return result


# ── 3. DEMO ──────────────────────────────────────────────────────────────────

def main():
    recommender = MovieRecommender(df)

    print("=" * 60)
    print("  Movie Recommendation System")
    print("=" * 60)

    # Demo 1: Recommend similar movies
    query = "Inception"
    print(f"\nMovies similar to '{query}':\n")
    print(recommender.recommend(query, n=5).to_string())

    # Demo 2: Recommend by genres
    print("\n\nMovies matching genres [Sci-Fi, Drama]:\n")
    print(recommender.recommend_by_genres(["Sci-Fi", "Drama"], n=5).to_string())

    # Demo 3: Interactive loop
    print("\n\n--- Try it yourself ---")
    print("Available movies:")
    for i, title in enumerate(df["title"].tolist(), 1):
        print(f"  {i:2}. {title}")

    while True:
        user_input = input("\nEnter a movie title (or 'q' to quit): ").strip()
        if user_input.lower() == "q":
            break
        try:
            recs = recommender.recommend(user_input, n=5)
            print(f"\nTop 5 recommendations for '{user_input}':\n")
            print(recs.to_string())
        except ValueError as e:
            print(e)


if __name__ == "__main__":
    main()
