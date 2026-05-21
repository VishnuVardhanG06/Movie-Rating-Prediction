"""
app.py - FastAPI Backend for Movie Rating Prediction
Loads trained Random Forest model and serves predictions via REST API.

Endpoints:
    POST /predict  -> predict rating for a given movie profile
    GET  /metrics  -> return model evaluation metrics
    GET  /random   -> return a random famous Indian movie profile
"""

import sys
import json
import math
import random
import warnings
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Protocol, cast

import joblib
import pandas as pd

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field


# Force UTF-8 output on Windows to avoid emoji encoding errors
if sys.stdout.encoding != 'utf-8' and hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

warnings.filterwarnings('ignore')


BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"
DATASET_PATH = BASE_DIR / "dataset" / "IMDb Movies India.csv"
SUPPORTED_GENRES = {
    "Action",
    "Biography",
    "Comedy",
    "Crime",
    "Drama",
    "Horror",
    "Musical",
    "Romance",
    "Thriller",
}


class PredictionModel(Protocol):
    def predict(self, X: pd.DataFrame) -> Any:
        ...


@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncIterator[None]:
    load_artifacts()
    yield


# ─────────────────────────────────────────────
# App Initialisation
# ─────────────────────────────────────────────
app = FastAPI(
    title="CineRank - Movie Rating Predictor",
    description="Predict IMDB ratings for Indian movies using Bayesian encoding + HistGradientBoosting.",
    version="2.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Serve static files (CSS, JS, HTML) from the /static directory
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@app.get("/", include_in_schema=False)
def serve_landing():
    """Serve the animated landing page."""
    return FileResponse(STATIC_DIR / "landing.html")


@app.get("/app", include_in_schema=False)
def serve_frontend():
    """Serve the main prediction frontend."""
    return FileResponse(STATIC_DIR / "index.html")


# ─────────────────────────────────────────────
# Global Model State
# ─────────────────────────────────────────────
model: PredictionModel | None = None
encoders: dict[str, Any] | None = None
metrics_data: dict[str, float] = {}
movie_pool: list[dict[str, Any]] = []


def load_artifacts():
    """Load model artifacts, metrics, and random movie profiles on startup."""
    global model, encoders, metrics_data, movie_pool

    required = ["model.pkl", "encoders.pkl", "metrics.json"]
    for f in required:
        if not (BASE_DIR / f).exists():
            raise RuntimeError(
                f"❌  '{f}' not found. Please run `python train.py` first."
            )

    model = cast(PredictionModel, joblib.load(BASE_DIR / "model.pkl"))
    encoders = cast(dict[str, Any], joblib.load(BASE_DIR / "encoders.pkl"))

    with open(BASE_DIR / "metrics.json", "r", encoding="utf-8") as fh:
        metrics_data = json.load(fh)

    movie_pool = load_movie_pool()

    print("[+] Model and encoders loaded successfully.")
    print(f"[+] Model metrics: {metrics_data}")
    print(f"[+] Random movie pool loaded: {len(movie_pool)} movies")


# ─────────────────────────────────────────────
# Dataset Movie Profiles (for /random)
# ─────────────────────────────────────────────
def clean_text(value: Any, default: str = "Unknown") -> str:
    if pd.isna(value):
        return default
    text = str(value).strip()
    return text if text else default


def normalize_genre(value: Any) -> str:
    genres = [part.strip() for part in clean_text(value, "Drama").split(",")]
    for genre in genres:
        if genre in SUPPORTED_GENRES:
            return genre
    return "Drama"


def load_movie_pool() -> list[dict[str, Any]]:
    """Load usable random movie profiles from the local IMDb CSV."""
    if not DATASET_PATH.exists():
        return []

    df = pd.read_csv(DATASET_PATH, encoding="latin-1")
    df.columns = df.columns.str.strip()

    years = pd.to_numeric(
        df["Year"].astype(str).str.extract(r"(\d{4})")[0], errors="coerce"
    )
    durations = pd.to_numeric(
        df["Duration"]
        .astype(str)
        .str.replace(r"[^\d]", "", regex=True)
        .replace("", pd.NA),
        errors="coerce",
    )
    votes = pd.to_numeric(
        df["Votes"]
        .astype(str)
        .str.replace(",", "")
        .str.replace(r"[^\d]", "", regex=True)
        .replace("", "0"),
        errors="coerce",
    ).fillna(0)

    profiles: list[dict[str, Any]] = []
    for idx, row in df.iterrows():
        name = clean_text(row.get("Name"), "")
        director = clean_text(row.get("Director"), "")
        actor = clean_text(row.get("Actor 1"), "")
        year = years.iloc[idx]
        duration = durations.iloc[idx]

        if not name or not director or not actor or pd.isna(year) or pd.isna(duration):
            continue

        profiles.append({
            "name": name,
            "genre": normalize_genre(row.get("Genre")),
            "director": director,
            "actor": actor,
            "year": int(year),
            "duration": int(duration),
            "votes": int(votes.iloc[idx]),
        })

    return profiles


# ─────────────────────────────────────────────
# Schemas
# ─────────────────────────────────────────────
class PredictRequest(BaseModel):
    genre:    str = Field(..., json_schema_extra={"example": "Drama"})
    director: str = Field(..., json_schema_extra={"example": "Rajkumar Hirani"})
    actor:    str = Field(..., json_schema_extra={"example": "Aamir Khan"})
    year:     int = Field(..., ge=1900, le=2030, json_schema_extra={"example": 2009})
    duration: int = Field(..., ge=1, le=500, json_schema_extra={"example": 170})
    votes:    int = Field(..., ge=0, json_schema_extra={"example": 500000})


class PredictResponse(BaseModel):
    rating:             float
    confidence_low:     float
    confidence_high:    float
    feature_influences: list


class MetricsResponse(BaseModel):
    rmse:      float
    mae:       float
    r2:        float
    within_1:  float = 0.0
    within_05: float = 0.0


# ─────────────────────────────────────────────
# Helper: target encode with Bayesian smoothing fallback
# ─────────────────────────────────────────────
def target_enc(mapping: dict, value: str, global_mean: float) -> float:
    """
    Look up a category's smoothed target-encoded mean.
    Falls back to global_mean for unseen categories.
    Tries case-insensitive match as secondary attempt.
    """
    if value in mapping:
        return float(mapping[value])
    lower_map = {k.lower(): v for k, v in mapping.items()}
    if value.lower() in lower_map:
        return float(lower_map[value.lower()])
    return float(global_mean)


def lookup(d: dict, key: str, default: float) -> float:
    """Safe dict lookup with default."""
    return float(d.get(key, d.get(key.lower(), default)))


# ─────────────────────────────────────────────
# Endpoints
# ─────────────────────────────────────────────
@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest):
    """
    Predict the IMDB rating using the advanced 17-feature pipeline:
      - Bayesian target-encoded Director / Actor / Genre
      - Historical stats (avg votes, movie count, rating std dev)
      - Log/sqrt transforms of Votes and Duration
      - Temporal features (Year, Decade)
    """
    if model is None or encoders is None:
        raise HTTPException(status_code=503, detail="Model not loaded. Run train.py first.")

    gm   = encoders['global_mean']
    gvl  = encoders['global_votes_log']
    gstd = encoders['global_std']

    # ── Bayesian target encoding ──────────────
    dir_enc   = target_enc(encoders['director_target'], req.director, gm)
    act_enc   = target_enc(encoders['actor_target'],    req.actor,    gm)
    genre_enc = target_enc(encoders['genre_target'],    req.genre,    gm)

    # ── Historical stats ─────────────────────
    dir_votes_log  = lookup(encoders['dir_votes_log'],  req.director, gvl)
    act_votes_log  = lookup(encoders['act_votes_log'],  req.actor,    gvl)
    genre_votes_log= lookup(encoders['genre_votes_log'],req.genre,    gvl)
    dir_count_log  = lookup(encoders['dir_count_log'],  req.director, math.log1p(1))
    act_count_log  = lookup(encoders['act_count_log'],  req.actor,    math.log1p(1))
    dir_std        = lookup(encoders['dir_std'],         req.director, gstd)
    act_std        = lookup(encoders['act_std'],         req.actor,    gstd)

    # ── Temporal ─────────────────────────────
    year   = float(req.year)
    decade = (year - 1950) / 10.0

    # ── Duration ─────────────────────────────
    duration     = float(req.duration)
    duration_log = math.log1p(duration)

    # ── Popularity ───────────────────────────
    votes_log   = math.log10(req.votes + 1)
    votes_sqrt  = math.sqrt(req.votes)
    is_high     = 1.0 if req.votes > 50000 else 0.0

    # ── Build feature DataFrame (names must match train.py) ──
    X = pd.DataFrame([{
        'DirectorTargetEnc':   dir_enc,
        'ActorTargetEnc':      act_enc,
        'GenreTargetEnc':      genre_enc,
        'DirectorAvgVotesLog': dir_votes_log,
        'ActorAvgVotesLog':    act_votes_log,
        'GenreVotesLog':       genre_votes_log,
        'DirectorMovieCountLog': dir_count_log,
        'ActorMovieCountLog':    act_count_log,
        'DirectorStdRating':   dir_std,
        'ActorStdRating':      act_std,
        'Year':                year,
        'Decade':              decade,
        'Duration':            duration,
        'DurationLog':         duration_log,
        'VotesLog':            votes_log,
        'VotesSqrt':           votes_sqrt,
        'IsHighVotes':         is_high,
    }])

    # ── Predict ──────────────────────────────
    prediction = float(model.predict(X)[0])
    prediction = round(max(1.0, min(10.0, prediction)), 1)

    # ── Confidence interval based on MAE ─────
    mae = metrics_data.get('mae', 0.8)
    confidence_low  = round(max(1.0, prediction - mae), 1)
    confidence_high = round(min(10.0, prediction + mae), 1)

    # ── Feature influences (loaded from pre-saved importances) ──
    # HistGradientBoostingRegressor doesn't expose feature_importances_
    # directly, so we use importances computed and saved during training.
    feature_display = {
        'DirectorTargetEnc':     'Director',
        'ActorTargetEnc':        'Actor',
        'GenreTargetEnc':        'Genre',
        'DirectorAvgVotesLog':   'Dir. Popularity',
        'ActorAvgVotesLog':      'Actor Popularity',
        'GenreVotesLog':         'Genre Popularity',
        'DirectorMovieCountLog': 'Dir. Experience',
        'ActorMovieCountLog':    'Actor Experience',
        'DirectorStdRating':     'Dir. Consistency',
        'ActorStdRating':        'Actor Consistency',
        'Year':                  'Year',
        'Decade':                'Decade',
        'Duration':              'Duration',
        'DurationLog':           'Duration (log)',
        'VotesLog':              'Votes',
        'VotesSqrt':             'Votes (sqrt)',
        'IsHighVotes':           'High Votes',
    }
    saved_imps = encoders.get('feature_importances', {})
    feat_names = encoders.get('feature_names', list(feature_display.keys()))

    if saved_imps:
        scored = sorted(
            [(feature_display.get(n, n), saved_imps.get(n, 0.0)) for n in feat_names],
            key=lambda x: x[1], reverse=True
        )[:3]
    else:
        # Fallback: equal weights
        scored = [(feature_display.get(n, n), 1.0) for n in feat_names[:3]]

    max_imp = scored[0][1] if scored and scored[0][1] > 0 else 1.0
    feature_influences = [
        {'name': name, 'value': round((imp / max_imp) * 100)}
        for name, imp in scored
    ]

    return PredictResponse(
        rating=prediction,
        confidence_low=confidence_low,
        confidence_high=confidence_high,
        feature_influences=feature_influences,
    )


@app.get("/metrics", response_model=MetricsResponse)
def get_metrics():
    """Return model evaluation metrics."""
    if not metrics_data:
        raise HTTPException(status_code=503, detail="Metrics not available. Run train.py first.")
    return MetricsResponse(
        rmse=metrics_data.get('rmse', 0.0),
        mae=metrics_data.get('mae',  0.0),
        r2=metrics_data.get('r2',   0.0),
        within_1=metrics_data.get('within_1', 0.0),
        within_05=metrics_data.get('within_05', 0.0),
    )


@app.get("/random")
def get_random_movie():
    """Return a random movie profile from the local IMDb dataset."""
    if not movie_pool:
        raise HTTPException(status_code=503, detail="Movie dataset not available.")

    movie = random.choice(movie_pool)
    return {
        "name":     movie["name"],
        "genre":    movie["genre"],
        "director": movie["director"],
        "actor":    movie["actor"],
        "year":     movie["year"],
        "duration": movie["duration"],
        "votes":    movie["votes"],
    }
