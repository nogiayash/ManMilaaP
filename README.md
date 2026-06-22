# VibeMatch 💘

A personality-based matchmaking system using **cosine similarity** over lifestyle, personality, and interest features — built as a portfolio ML project.

## Live Demo

```bash
pip install -r requirements.txt
streamlit run app.py
```

Opens at `http://localhost:8501` — no Node.js, no Docker needed.

---

## Features

| Feature | Description |
|---|---|
| 🔍 Find by User ID | Match any of the 500 profiles against the dataset |
| ✏️ New Profile | Enter your own details and get matched live |
| ✨ Why You Match | Explains top shared traits for every match |
| 📊 Similarity Chart | Shows your score distribution vs all candidates |
| 📊 EDA Dashboard | 10+ charts — city, gender, interests, humor, music |

---

## ML Pipeline

```
Raw CSV (500 profiles)
    │
    ▼
Feature Engineering
    ├── Multi-value OHE  (interests | music | movies → binary columns)
    ├── Single-value OHE (gender, city, religion, humor, etc.)
    └── StandardScaler   (age, height, weight, social_battery, spontaneity)
    │
    ▼
Cosine Similarity Matrix (500 × 500)
    │
    ▼
Recommendation Engine
    ├── Filter by opposite gender (optional)
    ├── Filter by min similarity threshold
    └── Rank by score → return top-N with "Why you match" explanation
```

---

## Project Structure

```
vibe_match/
├── app.py                    ← Streamlit UI (single entry point)
├── models/
│   ├── preprocessor.py       ← Feature encoding + scaling
│   ├── similarity.py         ← Cosine similarity engine
│   └── recommender.py        ← End-to-end match logic
├── utils/helpers.py          ← Data loading, formatting
├── data/user_profiles_500.csv
└── requirements.txt
```

---

## What I Learned

- Encoding **multi-valued categorical features** (pipe-separated strings → sparse binary vectors) for similarity-based ML
- Why **cosine similarity** works better than Euclidean distance for high-dimensional sparse feature spaces
- Building a **live explainability layer** that surfaces shared traits rather than just a score
- **Streamlit** for rapid ML prototyping without frontend overhead

---

## Tech Stack

`Python` · `pandas` · `scikit-learn` · `Streamlit` · `Plotly`
