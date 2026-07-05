"""
evaluate.py
Compares Hybrid vs pure Collaborative vs pure Content-Based recommenders
using Precision@K on a held-out test set.
"""

import pandas as pd
from data_prep import load_ratings, load_movies, train_test_split_by_time
from hybrid import HybridRecommender


def precision_at_k(recommended_ids, relevant_ids, k=10):
    """
    Fraction of the top-k recommended items that are actually relevant
    (i.e. the user rated them highly in the held-out test set).
    """
    recommended_k = recommended_ids[:k]
    if not recommended_k:
        return 0.0
    hits = len(set(recommended_k) & set(relevant_ids))
    return hits / len(recommended_k)


def evaluate_hybrid(alpha_values=(0.0, 0.3, 0.6, 1.0), top_n=10, sample_users=50, relevance_threshold=4):
    ratings = load_ratings()
    movies = load_movies()
    train, test = train_test_split_by_time(ratings)

    # Relevant = movies the user rated >= relevance_threshold in the test set
    test_relevant = (
        test[test["rating"] >= relevance_threshold]
        .groupby("userId")["movieId"]
        .apply(list)
    )

    sample_user_ids = test_relevant.index.to_series().sample(
        min(sample_users, len(test_relevant)), random_state=42
    )

    results = {}
    for alpha in alpha_values:
        print(f"\nEvaluating alpha={alpha} (0=pure content, 1=pure collaborative)...")
        model = HybridRecommender(movies, train, alpha=alpha)

        precisions = []
        for user_id in sample_user_ids:
            relevant = test_relevant.get(user_id, [])
            if not relevant:
                continue
            recs = model.recommend_for_user(user_id, top_n=top_n)
            recommended_ids = recs["movieId"].tolist()
            precisions.append(precision_at_k(recommended_ids, relevant, k=top_n))

        avg_precision = sum(precisions) / len(precisions) if precisions else 0.0
        results[alpha] = avg_precision
        print(f"  Precision@{top_n} = {avg_precision:.4f}")

    return results


if __name__ == "__main__":
    # alpha=0.0 -> pure content-based, alpha=1.0 -> pure collaborative
    # values in between -> hybrid blends
    results = evaluate_hybrid(alpha_values=(0.0, 0.3, 0.6, 1.0), sample_users=50)

    print("\n=== Summary ===")
    for alpha, precision in results.items():
        label = "Pure Content-Based" if alpha == 0.0 else "Pure Collaborative" if alpha == 1.0 else f"Hybrid (alpha={alpha})"
        print(f"{label}: Precision@10 = {precision:.4f}")
