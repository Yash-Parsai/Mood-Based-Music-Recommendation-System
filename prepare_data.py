import os
import json
import sqlite3
import joblib
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

os.makedirs("data", exist_ok=True)
os.makedirs("models", exist_ok=True)

FEATURE_COLS = [
    "valence",
    "energy",
    "danceability",
    "acousticness",
    "instrumentalness",
    "tempo",
]

# Genres prioritized when deduplicating tracks
MOOD_GENRE_MAP = {
    "Sad": {"sad", "acoustic", "piano", "singer-songwriter", "emo", "blues"},
    "Stressed": {"study", "ambient", "sleep", "chill", "classical", "new-age"},
    "Happy": {"happy", "dance", "pop", "party", "edm", "disco", "funk"},
    "Neutral": {"indie", "folk", "jazz", "soul", "lo-fi", "r-n-b", "indian"},
}


def assign_primary_mood(row: pd.Series) -> str:
    genre = str(row["track_genre"]).lower()
    val = row["valence"]
    eng = row["energy"]
    inst = row["instrumentalness"]

    # 1. Explicit genre + audio rule alignment
    if genre in MOOD_GENRE_MAP["Stressed"] or (inst > 0.65 and eng < 0.55):
        return "Stressed"
    if genre in MOOD_GENRE_MAP["Sad"] or (val < 0.35 and eng < 0.60):
        return "Sad"
    if genre in MOOD_GENRE_MAP["Happy"] or (val > 0.68 and eng > 0.60):
        return "Happy"
    if genre in MOOD_GENRE_MAP["Neutral"]:
        return "Neutral"

    # 2. Fallback purely on valence & energy quadrants
    if val < 0.40:
        return "Sad" if eng >= 0.35 else "Stressed"
    if val > 0.65:
        return "Happy"
    return "Neutral"


def main():
    print("Loading dataset.csv...")
    df = pd.read_csv("data/dataset.csv")

    # Drop missing metadata and zero-duration tracks
    df = df.dropna(subset=["track_id", "track_name", "artists", "track_genre"])
    df = df[df["duration_ms"] > 30000].copy()

    # Assign primary mood before deduplicating so mood-relevant genres win
    df["mood"] = df.apply(assign_primary_mood, axis=1)
    df = df.sort_values(by="popularity", ascending=False)
    df = df.drop_duplicates(subset=["track_id"], keep="first").reset_index(drop=True)

    # Normalize the 6 audio features for Cosine Similarity & K-Means
    scaler = StandardScaler()
    scaled_features = scaler.fit_transform(df[FEATURE_COLS])
    joblib.dump(scaler, "models/scaler.pkl")

    df["scaled_vector"] = [json.dumps(vec.tolist()) for vec in scaled_features]
    df["cluster_id"] = -1

    # Create 4 micro-clusters inside each mood (e.g., Sad Piano vs. Sad Pop)
    for mood in ["Happy", "Sad", "Neutral", "Stressed"]:
        mask = df["mood"] == mood
        mood_vectors = scaled_features[mask]
        kmeans = KMeans(n_clusters=4, random_state=42, n_init=10)
        df.loc[mask, "cluster_id"] = kmeans.fit_predict(mood_vectors)
        print(f"Mood '{mood}': {mask.sum()} tracks clustered into 4 micro-styles.")

    # Save to SQLite
    keep_cols = [
        "track_id",
        "track_name",
        "artists",
        "album_name",
        "track_genre",
        "popularity",
        "duration_ms",
        "mood",
        "cluster_id",
        "valence",
        "energy",
        "danceability",
        "acousticness",
        "instrumentalness",
        "tempo",
        "scaled_vector",
    ]

    conn = sqlite3.connect("data/music_rec.db")
    df[keep_cols].to_sql("songs", conn, if_exists="replace", index=False)

    # Create indexes for fast real-time querying
    conn.execute("CREATE INDEX idx_mood_cluster ON songs (mood, cluster_id);")
    conn.execute("CREATE INDEX idx_track_id ON songs (track_id);")
    conn.commit()
    conn.close()
    print(f"Done! Saved {len(df)} unique tracks to data/music_rec.db.")


if __name__ == "__main__":
    main()