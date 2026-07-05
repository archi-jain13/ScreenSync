"""
data_prep.py
Downloads MovieLens 100K dataset (if not already present) and loads it
into pandas DataFrames ready for modeling.
"""

import os
import zipfile
import requests
import pandas as pd

DATA_DIR = "ml-100k"
ZIP_URL = "https://files.grouplens.org/datasets/movielens/ml-100k.zip"
ZIP_PATH = "ml-100k.zip"


def download_dataset():
    """Download and extract MovieLens 100K if not already present."""
    if os.path.exists(DATA_DIR):
        print(f"Dataset already exists at ./{DATA_DIR}")
        return

    print("Downloading MovieLens 100K dataset...")
    response = requests.get(ZIP_URL, stream=True)
    response.raise_for_status()
    with open(ZIP_PATH, "wb") as f:
        for chunk in response.iter_content(chunk_size=8192):
            f.write(chunk)

    print("Extracting...")
    with zipfile.ZipFile(ZIP_PATH, "r") as zip_ref:
        zip_ref.extractall(".")

    os.remove(ZIP_PATH)
    print("Done.")


def load_ratings():
    """Load ratings data: userId, movieId, rating, timestamp."""
    path = os.path.join(DATA_DIR, "u.data")
    ratings = pd.read_csv(
        path,
        sep="\t",
        names=["userId", "movieId", "rating", "timestamp"],
        encoding="latin-1",
    )
    return ratings


def load_movies():
    """Load movie metadata: movieId, title, genres (one-hot)."""
    path = os.path.join(DATA_DIR, "u.item")
    genre_cols = [
        "unknown", "Action", "Adventure", "Animation", "Children's",
        "Comedy", "Crime", "Documentary", "Drama", "Fantasy",
        "Film-Noir", "Horror", "Musical", "Mystery", "Romance",
        "Sci-Fi", "Thriller", "War", "Western",
    ]
    cols = ["movieId", "title", "release_date", "video_release_date", "IMDb_URL"] + genre_cols

    movies = pd.read_csv(
        path,
        sep="|",
        names=cols,
        encoding="latin-1",
    )

    # Combine genre one-hot columns into a single pipe-separated string,
    # e.g. "Action|Sci-Fi", to make TF-IDF vectorization easy later.
    def genres_to_string(row):
        active = [g for g in genre_cols if row[g] == 1 and g != "unknown"]
        return "|".join(active) if active else "unknown"

    movies["genres"] = movies.apply(genres_to_string, axis=1)
    movies = movies[["movieId", "title", "genres"]]
    return movies


def train_test_split_by_time(ratings, test_frac=0.2):
    """
    Time-based split: for each user, the most recent `test_frac`
    of their ratings go into the test set. More realistic than a
    random split since it mimics predicting *future* behavior.
    """
    ratings = ratings.sort_values(["userId", "timestamp"])
    test_rows = []
    train_rows = []

    for _, group in ratings.groupby("userId"):
        n = len(group)
        n_test = max(1, int(n * test_frac))
        train_rows.append(group.iloc[:-n_test])
        test_rows.append(group.iloc[-n_test:])

    train = pd.concat(train_rows).reset_index(drop=True)
    test = pd.concat(test_rows).reset_index(drop=True)
    return train, test


if __name__ == "__main__":
    download_dataset()
    ratings = load_ratings()
    movies = load_movies()
    train, test = train_test_split_by_time(ratings)

    print("Ratings shape:", ratings.shape)
    print("Movies shape:", movies.shape)
    print("Train shape:", train.shape)
    print("Test shape:", test.shape)
    print(movies.head())
