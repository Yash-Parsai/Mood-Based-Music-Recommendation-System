import json
import sqlite3
import uuid
import numpy as np
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel

app = FastAPI()
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

DB_PATH = "data/music_rec.db"
SESSIONS = {}

REGION_GENRES = {
    "Indian": ["indian"],
    "American / Western": [
        "pop", "hip-hop", "r-n-b", "country", "rock",
        "indie-pop", "alt-rock", "dance", "soul", "folk",
    ],
    "K-Pop": ["k-pop"],
    "Latin": ["latin", "latino", "reggaeton", "salsa", "spanish"],
    "Other International": [
        "j-pop", "j-rock", "anime", "french", "german",
        "turkish", "british", "swedish", "mandopop", "cantopop", "mpb",
    ],
}


class StartRequest(BaseModel):
    user_id: str
    mood: str
    sub_category: str
    region: str = "All"


class FeedbackRequest(BaseModel):
    session_id: str
    track_id: str
    cluster_id: int
    seconds_listened: int
    liked: bool


def get_db():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_user_tables():
    """Creates region-aware user profile & listening history tables in SQLite."""
    conn = get_db()
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS user_region_profiles (
            user_id TEXT,
            mood TEXT,
            region TEXT,
            user_vector TEXT,
            alpha TEXT,
            beta TEXT,
            interactions_count INTEGER DEFAULT 0,
            PRIMARY KEY (user_id, mood, region)
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS user_history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id TEXT,
            track_id TEXT,
            mood TEXT,
            sub_category TEXT,
            liked INTEGER,
            seconds_listened INTEGER,
            reward REAL,
            created_at DATETIME DEFAULT CURRENT_TIMESTAMP
        )
        """
    )
    conn.commit()
    conn.close()


init_user_tables()


def build_region_sql(region: str) -> tuple[str, list]:
    """Returns SQL WHERE snippet and parameters for the selected region."""
    genres = REGION_GENRES.get(region)
    if not genres:
        return "", []
    placeholders = ",".join("?" for _ in genres)
    return f" AND LOWER(track_genre) IN ({placeholders})", genres


def get_initial_vector(conn, mood: str, sub_category: str, region: str) -> np.ndarray:
    """Computes baseline Target Pin for Mood + Sub-Category + Region."""
    region_sql, region_params = build_region_sql(region)
    query = f"SELECT scaled_vector FROM songs WHERE mood = ?{region_sql}"
    params = [mood] + region_params

    if sub_category in ["Exam Pressure", "Job Problem", "Studying / Focus"]:
        query += " AND (instrumentalness > 0.5 OR track_genre IN ('study', 'ambient', 'piano', 'chill', 'indian'))"
    elif sub_category == "Bad Marks":
        query += " AND energy < 0.5"
    elif sub_category == "Breakup":
        query += " AND instrumentalness < 0.3 AND valence < 0.45"
    elif sub_category in ["Party / Hangout", "Good Marks / Success"]:
        query += " AND danceability > 0.6 AND energy > 0.6"

    query += " ORDER BY popularity DESC LIMIT 150"
    rows = conn.execute(query, params).fetchall()

    # Fallback 1: Mood + Region without sub-category audio filters
    if len(rows) < 8 and region != "All":
        rows = conn.execute(
            f"SELECT scaled_vector FROM songs WHERE mood = ?{region_sql} ORDER BY popularity DESC LIMIT 150",
            [mood] + region_params,
        ).fetchall()

    # Fallback 2: General Mood across all regions
    if len(rows) < 8:
        rows = conn.execute(
            "SELECT scaled_vector FROM songs WHERE mood = ? ORDER BY popularity DESC LIMIT 150",
            [mood],
        ).fetchall()

    vectors = [np.array(json.loads(r["scaled_vector"])) for r in rows]
    return np.mean(vectors, axis=0)


def pick_next_song(session: dict) -> dict:
    """Selects next track matching Mood, Region, Bandit Bucket, and Target Pin."""
    conn = get_db()
    mood = session["mood"]
    region = session["region"]
    played = session["played_ids"]
    user_vec = session["user_vector"]
    region_sql, region_params = build_region_sql(region)

    sampled_scores = [
        np.random.beta(session["alpha"][i], session["beta"][i]) for i in range(4)
    ]
    chosen_cluster = int(np.argmax(sampled_scores))

    # 1. Primary query: Mood + Region + Bandit Cluster
    rows = conn.execute(
        f"""
        SELECT track_id, track_name, artists, track_genre, cluster_id,
               valence, energy, tempo, scaled_vector
        FROM songs
        WHERE mood = ? AND cluster_id = ?{region_sql}
        ORDER BY popularity DESC LIMIT 500
        """,
        [mood, chosen_cluster] + region_params,
    ).fetchall()
    candidates = [r for r in rows if r["track_id"] not in played]

    # 2. Fallback 1: Same Mood + Region across all 4 clusters
    if not candidates and region != "All":
        rows = conn.execute(
            f"""
            SELECT track_id, track_name, artists, track_genre, cluster_id,
                   valence, energy, tempo, scaled_vector
            FROM songs
            WHERE mood = ?{region_sql}
            ORDER BY popularity DESC LIMIT 600
            """,
            [mood] + region_params,
        ).fetchall()
        candidates = [r for r in rows if r["track_id"] not in played]

    # 3. Fallback 2: Same Region across any mood (useful for smaller regional catalogs)
    if not candidates and region != "All":
        rows = conn.execute(
            f"""
            SELECT track_id, track_name, artists, track_genre, cluster_id,
                   valence, energy, tempo, scaled_vector
            FROM songs
            WHERE 1=1{region_sql}
            ORDER BY popularity DESC LIMIT 600
            """,
            region_params,
        ).fetchall()
        candidates = [r for r in rows if r["track_id"] not in played]

    # 4. Final fallback: Global mood pool
    if not candidates:
        rows = conn.execute(
            """
            SELECT track_id, track_name, artists, track_genre, cluster_id,
                   valence, energy, tempo, scaled_vector
            FROM songs WHERE mood = ? ORDER BY popularity DESC LIMIT 600
            """,
            [mood],
        ).fetchall()
        candidates = [r for r in rows if r["track_id"] not in played]

    conn.close()

    best_song = None
    best_sim = -999.0
    user_norm = np.linalg.norm(user_vec) + 1e-8

    for row in candidates:
        song_vec = np.array(json.loads(row["scaled_vector"]))
        sim = float(np.dot(user_vec, song_vec) / (user_norm * np.linalg.norm(song_vec) + 1e-8))
        score = sim + np.random.uniform(-0.03, 0.03)
        if score > best_sim:
            best_sim = score
            best_song = row

    session["played_ids"].add(best_song["track_id"])

    total_a = sum(session["alpha"])
    bucket_weights = [round((a / total_a) * 100, 1) for a in session["alpha"]]

    return {
        "track_id": best_song["track_id"],
        "track_name": best_song["track_name"],
        "artists": best_song["artists"],
        "genre": best_song["track_genre"],
        "region": region,
        "cluster_id": best_song["cluster_id"],
        "valence": round(best_song["valence"], 2),
        "energy": round(best_song["energy"], 2),
        "tempo": round(best_song["tempo"]),
        "bucket_weights": bucket_weights,
    }


@app.get("/")
def serve_ui():
    return FileResponse("index.html")


@app.post("/api/start")
def start_session(req: StartRequest):
    clean_user = req.user_id.strip().lower() or "guest"
    conn = get_db()

    past_rows = conn.execute(
        "SELECT DISTINCT track_id FROM user_history WHERE user_id = ?",
        (clean_user,),
    ).fetchall()
    played_ids = {r["track_id"] for r in past_rows}

    profile = conn.execute(
        "SELECT * FROM user_region_profiles WHERE user_id = ? AND mood = ? AND region = ?",
        (clean_user, req.mood, req.region),
    ).fetchone()

    sub_vec = get_initial_vector(conn, req.mood, req.sub_category, req.region)

    if profile and profile["interactions_count"] > 0:
        saved_vec = np.array(json.loads(profile["user_vector"]))
        init_vec = 0.80 * saved_vec + 0.20 * sub_vec
        alpha = json.loads(profile["alpha"])
        beta = json.loads(profile["beta"])
        interactions_count = profile["interactions_count"]
        badge = (
            f"Welcome back, {req.user_id.strip()}! Loaded your saved {req.region} • {req.mood} profile "
            f"({interactions_count} past listens)."
        )
    else:
        init_vec = sub_vec
        alpha = [1.0, 1.0, 1.0, 1.0]
        beta = [1.0, 1.0, 1.0, 1.0]
        interactions_count = 0
        conn.execute(
            """
            INSERT OR REPLACE INTO user_region_profiles
            (user_id, mood, region, user_vector, alpha, beta, interactions_count)
            VALUES (?, ?, ?, ?, ?, ?, 0)
            """,
            (
                clean_user,
                req.mood,
                req.region,
                json.dumps(init_vec.tolist()),
                json.dumps(alpha),
                json.dumps(beta),
            ),
        )
        conn.commit()
        badge = f"Started {req.region} • {req.mood} ({req.sub_category}) for {req.user_id.strip()}"

    conn.close()

    session_id = str(uuid.uuid4())
    SESSIONS[session_id] = {
        "user_id": clean_user,
        "mood": req.mood,
        "sub_category": req.sub_category,
        "region": req.region,
        "user_vector": init_vec,
        "alpha": alpha,
        "beta": beta,
        "interactions_count": interactions_count,
        "played_ids": played_ids,
    }

    first_song = pick_next_song(SESSIONS[session_id])
    return {
        "session_id": session_id,
        "song": first_song,
        "reason_badge": badge,
    }


@app.post("/api/feedback")
def record_feedback(req: FeedbackRequest):
    session = SESSIONS[req.session_id]
    conn = get_db()
    row = conn.execute(
        "SELECT scaled_vector FROM songs WHERE track_id = ?", (req.track_id,)
    ).fetchone()

    song_vec = np.array(json.loads(row["scaled_vector"]))
    c = req.cluster_id

    if req.liked:
        reward = 2.0
        badge = f"Liked & saved to {session['region']} profile! Boosted Bucket #{c + 1}."
    elif req.seconds_listened < 15:
        reward = -1.5
        badge = f"Early skip ({req.seconds_listened}s) — saved! Penalized Bucket #{c + 1}."
    elif req.seconds_listened >= 45:
        reward = 1.0
        badge = f"Full listen ({req.seconds_listened}s) — saved! Kept similar vibe."
    else:
        reward = -0.3
        badge = f"Mid-song skip ({req.seconds_listened}s) — slightly adjusted & saved."

    if reward > 0:
        session["alpha"][c] += reward
    else:
        session["beta"][c] += abs(reward)

    learning_rate = 0.15
    session["user_vector"] = session["user_vector"] + learning_rate * reward * (
        song_vec - session["user_vector"]
    )
    session["interactions_count"] += 1

    conn.execute(
        """
        INSERT OR REPLACE INTO user_region_profiles
        (user_id, mood, region, user_vector, alpha, beta, interactions_count)
        VALUES (?, ?, ?, ?, ?, ?, ?)
        """,
        (
            session["user_id"],
            session["mood"],
            session["region"],
            json.dumps(session["user_vector"].tolist()),
            json.dumps(session["alpha"]),
            json.dumps(session["beta"]),
            session["interactions_count"],
        ),
    )
    conn.execute(
        """
        INSERT INTO user_history (user_id, track_id, mood, sub_category, liked, seconds_listened, reward)
        VALUES (?, ?, ?, ?, ?, ?, ?)
        """,
        (
            session["user_id"],
            req.track_id,
            session["mood"],
            session["sub_category"],
            1 if req.liked else 0,
            req.seconds_listened,
            reward,
        ),
    )
    conn.commit()
    conn.close()

    next_song = pick_next_song(session)
    return {"song": next_song, "reason_badge": badge}