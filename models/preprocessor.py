# models/preprocessor.py

import pandas as pd
from sklearn.preprocessing import StandardScaler

MULTI_VALUE_COLS = ["interests", "music_genres", "movie_categories"]
SINGLE_VALUE_COLS = [
    "gender", "city", "state", "religion", "caste_community",
    "education_stream", "profession", "skin_colour",
    "texting_speed", "humor_style", "conflict_style", "spiritual",
]
NUMERICAL_COLS = [
    "age", "height_ft", "weight_kg",
    "social_battery", "spontaneity_score", "annual_income_inr"
]
# Columns never used as features
DROP_COLS = ["id", "name", "profile_picture"]


def one_hot_encode_multi_value(df: pd.DataFrame, column: str) -> pd.DataFrame:
    df = df.copy()
    df[column] = df[column].apply(lambda x: x.split("|") if isinstance(x, str) else [])
    all_values = set(v.strip() for row in df[column] for v in row if v.strip())
    for value in sorted(all_values):
        col_name = f"{column}_{value.replace(' ', '_')}"
        df[col_name] = df[column].apply(lambda x: 1 if value in x else 0)
    return df.drop(columns=[column])


class VibePreprocessor:
    def __init__(self):
        self.scaler = StandardScaler()
        self.feature_columns: list = []
        self._fitted = False

    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        encoded = df.copy()
        for col in MULTI_VALUE_COLS:
            if col in encoded.columns:
                encoded = one_hot_encode_multi_value(encoded, col)
        avail_single = [c for c in SINGLE_VALUE_COLS if c in encoded.columns]
        encoded = pd.get_dummies(encoded, columns=avail_single)
        avail_num = [c for c in NUMERICAL_COLS if c in encoded.columns]
        encoded[avail_num] = self.scaler.fit_transform(encoded[avail_num])
        drop = [c for c in DROP_COLS if c in encoded.columns]
        feature_df = encoded.drop(columns=drop, errors="ignore")
        self.feature_columns = feature_df.columns.tolist()
        self._fitted = True
        return feature_df

    def transform_single(self, profile: dict, all_columns: list) -> pd.DataFrame:
        if not self._fitted:
            raise RuntimeError("Preprocessor must be fit_transform'd first.")
        row = pd.DataFrame([profile])
        for col in MULTI_VALUE_COLS:
            if col in row.columns:
                row = one_hot_encode_multi_value(row, col)
        avail_single = [c for c in SINGLE_VALUE_COLS if c in row.columns]
        row = pd.get_dummies(row, columns=avail_single)
        avail_num = [c for c in NUMERICAL_COLS if c in row.columns]
        if avail_num:
            row[avail_num] = self.scaler.transform(row[avail_num])
        row = row.reindex(columns=all_columns, fill_value=0)
        return row
