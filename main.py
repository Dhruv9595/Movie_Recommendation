import os
import pickle
from typing import Optional, List, Dict, Any, Tuple

import numpy as np
import pandas as pd
import httpx
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from dotenv import load_dotenv

# =========================
# LOAD ENV
# =========================
load_dotenv()
TMDB_API_KEY = os.getenv("TMDB_API_KEY")

TMDB_BASE = "https://api.themoviedb.org/3"
TMDB_IMG_500 = "https://image.tmdb.org/t/p/w500"

if not TMDB_API_KEY:
    raise RuntimeError("TMDB_API_KEY missing. Put it in .env")

# =========================
# FASTAPI APP
# =========================
app = FastAPI(title="Movie Recommender API", version="3.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/home")
def home():
    return {"message": "Movie Recommendation API is running 🚀"}

@app.get("/health")
def health():
    return {"status": "ok"}

# =========================
# GLOBAL HTTP CLIENT (FASTER)
# =========================
client = httpx.AsyncClient(timeout=20)

# =========================
# PATHS
# =========================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DF_PATH = os.path.join(BASE_DIR, "df.pkl")
INDICES_PATH = os.path.join(BASE_DIR, "indices.pkl")
TFIDF_MATRIX_PATH = os.path.join(BASE_DIR, "tfidf_matrix.pkl")
TFIDF_PATH = os.path.join(BASE_DIR, "tfidf.pkl")

df: Optional[pd.DataFrame] = None
indices_obj: Any = None
tfidf_matrix: Any = None
tfidf_obj: Any = None
TITLE_TO_IDX: Optional[Dict[str, int]] = None

# =========================
# MODELS
# =========================
class TMDBMovieCard(BaseModel):
    tmdb_id: int
    title: str
    poster_url: Optional[str] = None
    release_date: Optional[str] = None
    vote_average: Optional[float] = None


class TMDBMovieDetails(BaseModel):
    tmdb_id: int
    title: str
    overview: Optional[str] = None
    release_date: Optional[str] = None
    poster_url: Optional[str] = None
    backdrop_url: Optional[str] = None
    genres: List[dict] = []


class TFIDFRecItem(BaseModel):
    title: str
    score: float
    tmdb: Optional[TMDBMovieCard] = None


class SearchBundleResponse(BaseModel):
    query: str
    movie_details: TMDBMovieDetails
    tfidf_recommendations: List[TFIDFRecItem]
    genre_recommendations: List[TMDBMovieCard]

# =========================
# UTILS
# =========================
def _norm_title(t: str) -> str:
    return str(t).strip().lower()

def make_img_url(path: Optional[str]) -> Optional[str]:
    return f"{TMDB_IMG_500}{path}" if path else None

async def tmdb_get(path: str, params: Dict[str, Any]) -> Dict[str, Any]:
    params["api_key"] = TMDB_API_KEY
    try:
        r = await client.get(f"{TMDB_BASE}{path}", params=params)
        r.raise_for_status()
        return r.json()
    except httpx.RequestError as e:
        raise HTTPException(status_code=502, detail=str(e))
    except httpx.HTTPStatusError as e:
        raise HTTPException(status_code=502, detail=e.response.text)

# =========================
# STARTUP
# =========================
@app.on_event("startup")
def load_pickles():
    global df, indices_obj, tfidf_matrix, tfidf_obj, TITLE_TO_IDX

    try:
        with open(DF_PATH, "rb") as f:
            df = pickle.load(f)

        with open(INDICES_PATH, "rb") as f:
            indices_obj = pickle.load(f)

        with open(TFIDF_MATRIX_PATH, "rb") as f:
            tfidf_matrix = pickle.load(f)

        with open(TFIDF_PATH, "rb") as f:
            tfidf_obj = pickle.load(f)

        TITLE_TO_IDX = {
            _norm_title(k): int(v) for k, v in indices_obj.items()
        }

    except Exception as e:
        raise RuntimeError(f"Error loading pickle files: {e}")

# =========================
# TF-IDF
# =========================
def get_local_idx(title: str) -> int:
    if title.lower() not in TITLE_TO_IDX:
        raise HTTPException(404, "Movie not found")
    return TITLE_TO_IDX[title.lower()]

def tfidf_recommend(title: str, top_n: int = 10):
    idx = get_local_idx(title)
    scores = (tfidf_matrix @ tfidf_matrix[idx].T).toarray().ravel()
    order = np.argsort(-scores)

    results = []
    for i in order:
        if i == idx:
            continue
        results.append((df.iloc[i]["title"], float(scores[i])))
        if len(results) >= top_n:
            break
    return results

# =========================
# ROUTES
# =========================
@app.get("/tmdb/search")
async def search(query: str):
    return await tmdb_get("/search/movie", {"query": query})

@app.get("/recommend/tfidf")
async def recommend(title: str):
    recs = tfidf_recommend(title)
    return [{"title": t, "score": s} for t, s in recs]