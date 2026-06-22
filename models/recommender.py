# models/recommender.py

import pandas as pd
from models.preprocessor import VibePreprocessor
from models.similarity import SimilarityEngine
from utils.helpers import load_dataset, DATA_PATH


class VibeRecommender:
    def __init__(self):
        self.preprocessor = VibePreprocessor()
        self.engine = SimilarityEngine()
        self.raw_df = None
        self.feature_df = None

    def fit(self, df: pd.DataFrame) -> None:
        self.raw_df = df.reset_index(drop=True)
        self.feature_df = self.preprocessor.fit_transform(self.raw_df)
        self.engine.fit(self.feature_df, self.raw_df["id"])

    def retrain(self, path: str = DATA_PATH) -> int:
        df = load_dataset(path)
        self.fit(df)
        return len(df)

    def recommend(self, user_id, top_n=5, opposite_gender=True, min_score=0.0,
                  filters: dict = None) -> pd.DataFrame:
        self._assert_fitted()
        scores = self.engine.get_scores(user_id)
        scores = scores[scores >= min_score]
        candidates = self.raw_df[self.raw_df["id"].isin(scores.index)].copy()

        if opposite_gender:
            tg = self.raw_df.loc[self.raw_df["id"] == user_id, "gender"].iloc[0]
            opp = "Female" if tg == "Male" else "Male"
            candidates = candidates[candidates["gender"] == opp]

        if filters:
            for col, val in filters.items():
                if val and col in candidates.columns:
                    if isinstance(val, list):
                        candidates = candidates[candidates[col].isin(val)]
                    else:
                        candidates = candidates[candidates[col] == val]

        ordered = [i for i in scores.index if i in candidates["id"].values][:top_n]
        if not ordered:
            return pd.DataFrame()
        result = candidates.set_index("id").loc[ordered].reset_index()
        result["similarity_score"] = [float(scores[i]) for i in result["id"]]
        return result

    def recommend_new(self, profile: dict, top_n=5, opposite_gender=True,
                      min_score=0.0, filters: dict = None) -> pd.DataFrame:
        self._assert_fitted()
        vec = self.preprocessor.transform_single(profile, self.preprocessor.feature_columns)
        scores = self.engine.score_new_profile(vec.values, self.feature_df, self.raw_df["id"])
        scores = scores[scores >= min_score]
        candidates = self.raw_df[self.raw_df["id"].isin(scores.index)].copy()

        if opposite_gender and "gender" in profile:
            opp = "Female" if profile["gender"] == "Male" else "Male"
            candidates = candidates[candidates["gender"] == opp]

        if filters:
            for col, val in filters.items():
                if val and col in candidates.columns:
                    if isinstance(val, list):
                        candidates = candidates[candidates[col].isin(val)]
                    else:
                        candidates = candidates[candidates[col] == val]

        ordered = [i for i in scores.index if i in candidates["id"].values][:top_n]
        if not ordered:
            return pd.DataFrame()
        result = candidates.set_index("id").loc[ordered].reset_index()
        result["similarity_score"] = [float(scores[i]) for i in result["id"]]
        return result

    def get_profile(self, user_id: int) -> dict:
        self._assert_fitted()
        row = self.raw_df[self.raw_df["id"] == user_id]
        if row.empty:
            raise ValueError(f"User ID {user_id} not found.")
        return row.iloc[0].to_dict()

    def _assert_fitted(self):
        if self.raw_df is None:
            raise RuntimeError("VibeRecommender must be fit() before use.")
