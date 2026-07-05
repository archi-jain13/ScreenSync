"""
app.py
Streamlit demo app for ScreenSync.
Run with: streamlit run app.py
"""

import streamlit as st
from data_prep import load_ratings, load_movies, download_dataset
from hybrid import HybridRecommender

st.set_page_config(page_title="ScreenSync", layout="centered")


@st.cache_resource
def load_model(alpha):
    download_dataset()
    ratings = load_ratings()
    movies = load_movies()
    model = HybridRecommender(movies, ratings, alpha=alpha)
    return model, ratings, movies


st.title("🎬 ScreenSync")
st.write(
    "Combines **collaborative filtering** (patterns across users) with "
    "**content-based filtering** (genre similarity) to recommend movies."
)

alpha = st.slider(
    "Blend weight (0 = pure content-based, 1 = pure collaborative)",
    0.0, 1.0, 0.6, 0.1,
)

model, ratings, movies = load_model(alpha)

mode = st.radio("Choose a mode:", ["Recommend for existing user", "Find movies similar to one I pick"])

if mode == "Recommend for existing user":
    user_ids = sorted(ratings["userId"].unique())
    user_id = st.selectbox("Select a user ID", user_ids)

    if st.button("Get Recommendations"):
        with st.spinner("Computing hybrid recommendations..."):
            recs = model.recommend_for_user(user_id, top_n=10)
        st.subheader(f"Top picks for User {user_id}")
        st.dataframe(recs, use_container_width=True)

        with st.expander("See what this user already rated highly"):
            past = ratings[ratings["userId"] == user_id].merge(movies, on="movieId")
            past = past.sort_values("rating", ascending=False)[["title", "rating"]]
            st.dataframe(past, use_container_width=True)

else:
    movie_titles = movies.set_index("movieId")["title"].to_dict()
    selected_title = st.selectbox("Pick a movie you like", list(movie_titles.values()))
    selected_id = [mid for mid, t in movie_titles.items() if t == selected_title][0]

    if st.button("Find Similar Movies"):
        with st.spinner("Finding similar movies..."):
            similar = model.recommend_similar_to_movie(selected_id, top_n=10)
        st.subheader(f"Movies similar to '{selected_title}'")
        st.dataframe(similar, use_container_width=True)

st.caption("Dataset: MovieLens 100K · Model: Weighted Hybrid (SVD + TF-IDF genre similarity)")
