"""
content_based.py
Content-based filtering using TF-IDF over movie genres + cosine similarity.
Recommends movies similar in content to ones a user already liked.
"""

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


class ContentBasedRecommender:
    def __init__(self, movies: pd.DataFrame):
        """
        movies: DataFrame with columns ['movieId', 'title', 'genres']
                genres should be a pipe-separated string, e.g. "Action|Sci-Fi"
        """
        self.movies = movies.reset_index(drop=True)
        self.movie_id_to_idx = {
            mid: idx for idx, mid in enumerate(self.movies["movieId"])
        }
        self._build_similarity_matrix()

    def _build_similarity_matrix(self):
        # Treat "|" separated genres as a document of tokens
        tfidf = TfidfVectorizer(token_pattern=r"[^\|]+")
        genre_matrix = tfidf.fit_transform(self.movies["genres"])
        self.similarity_matrix = cosine_similarity(genre_matrix)

    def similar_movies(self, movie_id, top_n=10):
        """Return top_n movies most similar in content to the given movie_id."""
        if movie_id not in self.movie_id_to_idx:
            return pd.DataFrame(columns=["movieId", "title", "score"])

        idx = self.movie_id_to_idx[movie_id]
        scores = list(enumerate(self.similarity_matrix[idx]))
        scores = sorted(scores, key=lambda x: x[1], reverse=True)
        scores = [s for s in scores if s[0] != idx][:top_n]

        results = []
        for i, score in scores:
            row = self.movies.iloc[i]
            results.append({"movieId": row["movieId"], "title": row["title"], "score": score})
        return pd.DataFrame(results)

    def recommend_for_user(self, user_rated_movie_ids, top_n=10):
        """
        Given a list of movieIds a user has liked/rated highly,
        recommend similar movies (excluding ones already rated).
        Uses the average similarity to all liked movies.
        """
        valid_ids = [m for m in user_rated_movie_ids if m in self.movie_id_to_idx]
        if not valid_ids:
            return pd.DataFrame(columns=["movieId", "title", "score"])

        idxs = [self.movie_id_to_idx[m] for m in valid_ids]
        avg_scores = np.mean(self.similarity_matrix[idxs], axis=0)

        scored = list(enumerate(avg_scores))
        scored = sorted(scored, key=lambda x: x[1], reverse=True)
        scored = [s for s in scored if s[0] not in idxs][:top_n]

        results = []
        for i, score in scored:
            row = self.movies.iloc[i]
            results.append({"movieId": row["movieId"], "title": row["title"], "score": score})
        return pd.DataFrame(results)


if __name__ == "__main__":
    from data_prep import load_movies

    movies = load_movies()
    cb = ContentBasedRecommender(movies)

    # Example: movies similar to movieId 1 (Toy Story)
    print(cb.similar_movies(1, top_n=5))
