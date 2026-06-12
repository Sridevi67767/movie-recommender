"""
Streamlit web app for the Movie Recommendation System.
Run with:  streamlit run app.py
"""

import streamlit as st
import pandas as pd
from recommender import MovieRecommender, df

st.set_page_config(page_title="Movie Recommender", page_icon="🎬", layout="centered")

st.title("🎬 Movie Recommendation System")
st.caption("Content-based filtering using TF-IDF + Cosine Similarity")

# Init model
@st.cache_resource
def load_model():
    return MovieRecommender(df)

model = load_model()

# Sidebar
st.sidebar.header("Settings")
mode = st.sidebar.radio("Recommend by", ["Movie title", "Genres"])
n_recs = st.sidebar.slider("Number of recommendations", 3, 10, 5)

if mode == "Movie title":
    selected = st.selectbox("Pick a movie you like:", df["title"].tolist())
    if st.button("Get Recommendations 🚀"):
        recs = model.recommend(selected, n=n_recs)
        st.subheader(f"Because you liked **{selected}**:")
        for _, row in recs.iterrows():
            with st.container():
                cols = st.columns([3, 1, 1, 1])
                cols[0].write(f"**{row['title']}**")
                cols[1].write(row['year'])
                cols[2].write(f"⭐ {row['rating']}")
                cols[3].progress(float(row['similarity_score']),
                                 text=f"{row['similarity_score']:.0%}")
                st.caption(row['genres'])
                st.divider()

else:
    all_genres = sorted(set(
        g for genres in df["genres"].str.split() for g in genres
    ))
    selected_genres = st.multiselect("Select genres you enjoy:", all_genres,
                                     default=["Sci-Fi", "Drama"])
    if st.button("Find Movies 🚀") and selected_genres:
        recs = model.recommend_by_genres(selected_genres, n=n_recs)
        st.subheader(f"Top picks for {', '.join(selected_genres)}:")
        for _, row in recs.iterrows():
            with st.container():
                cols = st.columns([3, 1, 1, 1])
                cols[0].write(f"**{row['title']}**")
                cols[1].write(row['year'])
                cols[2].write(f"⭐ {row['rating']}")
                cols[3].progress(float(row['similarity_score']),
                                 text=f"{row['similarity_score']:.0%}")
                st.caption(row['genres'])
                st.divider()

st.sidebar.markdown("---")
st.sidebar.markdown("**How it works:**")
st.sidebar.markdown(
    "1. Each movie's genres are converted to a TF-IDF vector\n"
    "2. Cosine similarity measures how close two movies are\n"
    "3. Top-N closest movies are returned"
)
