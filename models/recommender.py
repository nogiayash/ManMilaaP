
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

        if "caste_community" in self.raw_df.columns:
            self.raw_df["caste_community"] = (
                self.raw_df["caste_community"]
                .fillna("")
                .astype(str)
                .str.strip()
                .str.title()
            )

        self.feature_df = self.preprocessor.fit_transform(self.raw_df)
        self.engine.fit(self.feature_df, self.raw_df["id"])

    def retrain(self, path: str = DATA_PATH) -> int:
        df = load_dataset(path)
        self.fit(df)
        return len(df)

    def _apply_filters(self, candidates, filters):
        if filters:
            for col, val in filters.items():
                if not val or col not in candidates.columns:
                    continue

                if col == "caste_community":
                    candidates[col] = candidates[col].fillna("").astype(str)

                    if isinstance(val, list):
                        vals = [str(v).strip().lower() for v in val]
                        candidates = candidates[
                            candidates[col].str.strip().str.lower().isin(vals)
                        ]
                    else:
                        candidates = candidates[
                            candidates[col].str.strip().str.lower()
                            == str(val).strip().lower()
                        ]
                else:
                    if isinstance(val, list):
                        candidates = candidates[candidates[col].isin(val)]
                    else:
                        candidates = candidates[candidates[col] == val]
        return candidates

    def recommend(self, user_id, top_n=5, opposite_gender=True, min_score=0.0, filters=None):
        self._assert_fitted()
        scores = self.engine.get_scores(user_id)
        scores = scores[scores >= min_score]
        candidates = self.raw_df[self.raw_df["id"].isin(scores.index)].copy()

        if opposite_gender:
            tg = self.raw_df.loc[self.raw_df["id"] == user_id, "gender"].iloc[0]
            opp = "Female" if tg == "Male" else "Male"
            candidates = candidates[candidates["gender"] == opp]

        candidates = self._apply_filters(candidates, filters)

        ordered = [i for i in scores.index if i in candidates["id"].values][:top_n]
        if not ordered:
            return pd.DataFrame()

        result = candidates.set_index("id").loc[ordered].reset_index()
        result["similarity_score"] = [float(scores[i]) for i in result["id"]]
        return result

    def recommend_new(self, profile, top_n=5, opposite_gender=True, min_score=0.0, filters=None):
        self._assert_fitted()
        vec = self.preprocessor.transform_single(profile, self.preprocessor.feature_columns)
        scores = self.engine.score_new_profile(vec.values, self.feature_df, self.raw_df["id"])
        scores = scores[scores >= min_score]
        candidates = self.raw_df[self.raw_df["id"].isin(scores.index)].copy()

        if opposite_gender and "gender" in profile:
            opp = "Female" if profile["gender"] == "Male" else "Male"
            candidates = candidates[candidates["gender"] == opp]

        candidates = self._apply_filters(candidates, filters)

        ordered = [i for i in scores.index if i in candidates["id"].values][:top_n]
        if not ordered:
            return pd.DataFrame()

        result = candidates.set_index("id").loc[ordered].reset_index()
        result["similarity_score"] = [float(scores[i]) for i in result["id"]]
        return result

    def get_profile(self, user_id):
        self._assert_fitted()
        row = self.raw_df[self.raw_df["id"] == user_id]
        if row.empty:
            raise ValueError(f"User ID {user_id} not found.")
        return row.iloc[0].to_dict()

    def _assert_fitted(self):
        if self.raw_df is None:
            raise RuntimeError("VibeRecommender must be fit() before use.")
