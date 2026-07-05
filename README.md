# ScreenSync

A hybrid recommendation engine combining **collaborative filtering** (SVD matrix
factorization) with **content-based filtering** (TF-IDF genre similarity),
built on the MovieLens 100K dataset.

## Project Structure

```
hybrid_recommender/
├── data_prep.py       # Downloads & loads MovieLens 100K, train/test split
├── content_based.py   # TF-IDF + cosine similarity on genres
├── collaborative.py   # SVD matrix factorization (via `surprise`)
├── hybrid.py           # Weighted combination of both models + cold-start handling
├── evaluate.py         # Precision@K comparison: hybrid vs pure CF vs pure CB
├── app.py               # Streamlit demo app
└── requirements.txt
```

## Setup

```bash
pip install -r requirements.txt
```

## Usage

**1. Prepare data (downloads MovieLens 100K automatically)**
```bash
python data_prep.py
```

**2. Test individual components**
```bash
python content_based.py     # content-based similarity example
python collaborative.py     # collaborative filtering + cross-validation
```

**3. Run the hybrid model**
```bash
python hybrid.py
```

**4. Evaluate: hybrid vs pure CF vs pure content-based**
```bash
python evaluate.py
```
This runs Precision@10 across different `alpha` values (0 = pure content-based,
1 = pure collaborative) so you can see empirically whether blending actually helps.

**5. Launch the interactive demo**
```bash
streamlit run app.py
```

## How the Hybrid Model Works

- **Collaborative filtering (SVD)**: learns latent factors for users and movies
  from the ratings matrix. Captures "users like you also liked this" patterns.
- **Content-based filtering (TF-IDF + cosine similarity)**: represents each movie
  by its genres and recommends similar movies to what a user already liked.
- **Hybrid blend**: `score = alpha * CF_score + (1 - alpha) * CB_score`, with both
  scores min-max normalized to be comparable before blending.
- **Cold start handling**: brand-new users with no ratings get popularity-based
  recommendations instead of a broken collaborative score.

## Next Steps / Ideas to Extend

- Swap SVD for `implicit` ALS if you switch to implicit feedback data (clicks/views)
- Add tag-based content features (MovieLens 20M has user-generated tags) for richer
  content similarity
- Try a learned hybrid (train a small model to predict the optimal alpha per user)
  instead of a fixed weight
- Add NDCG or Recall@K alongside Precision@K in evaluate.py for a fuller picture
