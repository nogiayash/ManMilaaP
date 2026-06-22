# models/similarity.py

import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity


class SimilarityEngine:
    """Computes and caches a cosine-similarity matrix over the processed feature set."""

    def __init__(self):
        self.similarity_df: pd.DataFrame | None = None

    def fit(self, feature_df: pd.DataFrame, ids: pd.Series) -> None:
        """Compute the full N×N cosine similarity matrix."""
        matrix = cosine_similarity(feature_df)
        self.similarity_df = pd.DataFrame(matrix, index=ids, columns=ids)

    def get_scores(self, user_id: int) -> pd.Series:
        """Return similarity scores for one user, sorted descending (excludes self)."""
        if self.similarity_df is None:
            raise RuntimeError("SimilarityEngine must be fit() before querying.")
        scores = self.similarity_df[user_id].sort_values(ascending=False)
        return scores[scores.index != user_id]

    def get_score_between(self, id_a: int, id_b: int) -> float:
        """Return the similarity score between two specific users."""
        return float(self.similarity_df.loc[id_a, id_b])

    def score_new_profile(self, new_vector: np.ndarray, feature_df: pd.DataFrame, ids: pd.Series) -> pd.Series:
        """Compute similarity between a new (unsaved) profile vector and all existing users."""
        scores = cosine_similarity(new_vector, feature_df)[0]
        return pd.Series(scores, index=ids).sort_values(ascending=False)
