"""
collaborative.py
Collaborative filtering using SVD matrix factorization (via the `surprise` library).
Learns latent factors for users and movies from the ratings matrix.
"""

import pandas as pd
from surprise import Dataset, Reader, SVD
from surprise.model_selection import cross_validate


class CollaborativeRecommender:
    def __init__(self, n_factors=50, n_epochs=20, random_state=42):
        self.model = SVD(n_factors=n_factors, n_epochs=n_epochs, random_state=random_state)
        self.trainset = None
        self.all_movie_ids = None

    def fit(self, ratings_df: pd.DataFrame):
        """
        ratings_df: DataFrame with columns ['userId', 'movieId', 'rating']
        """
        reader = Reader(rating_scale=(ratings_df["rating"].min(), ratings_df["rating"].max()))
        data = Dataset.load_from_df(ratings_df[["userId", "movieId", "rating"]], reader)
        self.trainset = data.build_full_trainset()
        self.model.fit(self.trainset)
        self.all_movie_ids = ratings_df["movieId"].unique()

    def predict_rating(self, user_id, movie_id):
        """Predict the rating a user would give a specific movie."""
        pred = self.model.predict(user_id, movie_id)
        return pred.est

    def recommend_for_user(self, user_id, rated_movie_ids, top_n=10):
        """
        Recommend top_n movies for a user, excluding ones they've already rated.
        Scores every unrated movie and returns the highest predicted ratings.
        """
        candidates = [m for m in self.all_movie_ids if m not in rated_movie_ids]
        predictions = [(m, self.predict_rating(user_id, m)) for m in candidates]
        predictions.sort(key=lambda x: x[1], reverse=True)
        top = predictions[:top_n]
        return pd.DataFrame(top, columns=["movieId", "predicted_rating"])


def evaluate_model(ratings_df: pd.DataFrame):
    """Quick 5-fold cross-validation to sanity-check RMSE/MAE."""
    reader = Reader(rating_scale=(ratings_df["rating"].min(), ratings_df["rating"].max()))
    data = Dataset.load_from_df(ratings_df[["userId", "movieId", "rating"]], reader)
    model = SVD()
    results = cross_validate(model, data, measures=["RMSE", "MAE"], cv=5, verbose=True)
    return results


if __name__ == "__main__":
    from data_prep import load_ratings

    ratings = load_ratings()

    print("Running cross-validation...")
    evaluate_model(ratings)

    print("\nTraining full model...")
    cf = CollaborativeRecommender()
    cf.fit(ratings)

    user_id = 1
    rated = ratings[ratings["userId"] == user_id]["movieId"].tolist()
    print(f"\nTop recommendations for user {user_id}:")
    print(cf.recommend_for_user(user_id, rated, top_n=5))
