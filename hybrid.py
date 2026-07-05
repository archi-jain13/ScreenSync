"""
hybrid.py
Combines the Content-Based and Collaborative recommenders into a single
weighted hybrid model. Handles cold-start users/movies by falling back
to content-based scoring when collaborative data is unavailable.
"""

import pandas as pd
from content_based import ContentBasedRecommender
from collaborative import CollaborativeRecommender


class HybridRecommender:
    def __init__(self, movies_df, ratings_df, alpha=0.6):
        """
        alpha: weight given to collaborative filtering score (0-1).
               (1 - alpha) is the weight given to content-based score.
               alpha=1.0 -> pure collaborative, alpha=0.0 -> pure content-based.
        """
        self.alpha = alpha
        self.movies_df = movies_df
        self.ratings_df = ratings_df

        self.cb_model = ContentBasedRecommender(movies_df)
        self.cf_model = CollaborativeRecommender()
        self.cf_model.fit(ratings_df)

        self.all_movie_ids = movies_df["movieId"].unique()

    def _normalize(self, series):
        """Min-max normalize a pandas Series to 0-1 so CF and CB scores are comparable."""
        if series.max() == series.min():
            return series * 0
        return (series - series.min()) / (series.max() - series.min())

    def recommend_for_user(self, user_id, top_n=10):
        """
        Generate hybrid recommendations for a given user.
        Cold start: if the user has no ratings, fall back to content-based
        recommendations seeded by... nothing available, so return popular movies.
        """
        user_ratings = self.ratings_df[self.ratings_df["userId"] == user_id]
        rated_movie_ids = user_ratings["movieId"].tolist()

        if not rated_movie_ids:
            return self._cold_start_popular(top_n)

        # --- Collaborative score for all candidate movies ---
        candidates = [m for m in self.all_movie_ids if m not in rated_movie_ids]
        cf_scores = {m: self.cf_model.predict_rating(user_id, m) for m in candidates}
        cf_series = pd.Series(cf_scores)
        cf_norm = self._normalize(cf_series)

        # --- Content-based score: average similarity to user's liked movies ---
        liked_movies = user_ratings[user_ratings["rating"] >= user_ratings["rating"].mean()]
        liked_ids = liked_movies["movieId"].tolist() or rated_movie_ids

        cb_df = self.cb_model.recommend_for_user(liked_ids, top_n=len(candidates))
        cb_series = cb_df.set_index("movieId")["score"] if not cb_df.empty else pd.Series(dtype=float)
        cb_series = cb_series.reindex(candidates).fillna(0)
        cb_norm = self._normalize(cb_series)

        # --- Weighted combination ---
        hybrid_score = self.alpha * cf_norm + (1 - self.alpha) * cb_norm
        hybrid_score = hybrid_score.sort_values(ascending=False).head(top_n)

        result = self.movies_df[self.movies_df["movieId"].isin(hybrid_score.index)].copy()
        result["hybrid_score"] = result["movieId"].map(hybrid_score)
        result = result.sort_values("hybrid_score", ascending=False)
        return result[["movieId", "title", "hybrid_score"]].reset_index(drop=True)

    def _cold_start_popular(self, top_n=10):
        """For brand-new users with no ratings: recommend most popular movies."""
        popularity = (
            self.ratings_df.groupby("movieId")["rating"]
            .agg(["mean", "count"])
            .query("count >= 20")  # avoid movies with too few ratings
            .sort_values(["mean", "count"], ascending=False)
            .head(top_n)
        )
        result = self.movies_df[self.movies_df["movieId"].isin(popularity.index)].copy()
        result["hybrid_score"] = result["movieId"].map(popularity["mean"])
        return result[["movieId", "title", "hybrid_score"]].reset_index(drop=True)

    def recommend_similar_to_movie(self, movie_id, top_n=10):
        """Pure content-based lookup — useful for 'more like this' features."""
        return self.cb_model.similar_movies(movie_id, top_n=top_n)


if __name__ == "__main__":
    from data_prep import load_ratings, load_movies

    ratings = load_ratings()
    movies = load_movies()

    hybrid = HybridRecommender(movies, ratings, alpha=0.6)

    user_id = 1
    print(f"Hybrid recommendations for user {user_id}:")
    print(hybrid.recommend_for_user(user_id, top_n=10))
