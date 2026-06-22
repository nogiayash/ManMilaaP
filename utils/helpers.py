# utils/helpers.py

import os
import pandas as pd
import tempfile

DATA_PATH = "data/user_profiles_enriched.csv"


def load_dataset(path: str = DATA_PATH) -> pd.DataFrame:
    df = pd.read_csv(path)
    df.columns = df.columns.str.strip()
    return df


def save_new_profile(profile: dict, path: str = DATA_PATH) -> int:
    """Append a new profile row to the CSV and return the assigned ID."""
    df = load_dataset(path)
    new_id = int(df["id"].max()) + 1
    profile = profile.copy()
    profile["id"] = new_id
    # Align columns to existing CSV
    ordered = {col: profile.get(col, "") for col in df.columns}
    new_row = pd.DataFrame([ordered])
    # Write entire dataframe to avoid file lock issues during append
    df = pd.concat([df, new_row], ignore_index=True)
    
    # Use atomic write: write to temp file, then replace
    with tempfile.NamedTemporaryFile(mode='w', delete=False, suffix='.csv', dir=os.path.dirname(path) or '.') as tmp:
        tmp_path = tmp.name
    try:
        df.to_csv(tmp_path, index=False)
        os.replace(tmp_path, path)
    except:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
        raise
    return new_id


def format_match_output(matches: pd.DataFrame) -> list:
    records = matches.to_dict(orient="records")
    for r in records:
        r["similarity_score"] = round(float(r["similarity_score"]), 4)
        r["similarity_pct"] = f"{r['similarity_score'] * 100:.1f}%"
    return records


def format_income(val) -> str:
    try:
        val = int(val)
        if val >= 100000:
            return f"₹{val/100000:.1f}L/yr"
        return f"₹{val:,}/yr"
    except:
        return "—"
