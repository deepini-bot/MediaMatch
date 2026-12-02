"""Tiny FastAPI service that serves the precomputed recommendations.

Run:  uvicorn mediamatch.api:app --reload
Docs: http://127.0.0.1:8000/docs
"""
from __future__ import annotations

import json
import os
from functools import lru_cache
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query

from . import config

app = FastAPI(title="MediaMatch API", version="0.1.0")


def _artifact_dir() -> Path:
    return Path(os.environ.get("MEDIAMATCH_ARTIFACTS", config.ART_DIR))


@lru_cache(maxsize=4)
def _load(directory: str) -> tuple[dict, dict]:
    d = Path(directory)
    recs_path = d / "recommendations.json"
    if not recs_path.exists():
        raise FileNotFoundError(f"{recs_path} not found - run the pipeline first")
    recs = json.loads(recs_path.read_text())
    metrics_path = d / "run_summary.json"
    summary = json.loads(metrics_path.read_text()) if metrics_path.exists() else {}
    return recs, summary


def _data() -> tuple[dict, dict]:
    try:
        return _load(str(_artifact_dir()))
    except FileNotFoundError as e:
        raise HTTPException(status_code=503, detail=str(e))


@app.get("/health")
def health():
    recs, _ = _data()
    return {"status": "ok", "users_served": len(recs)}


@app.get("/recommend/{user_id}")
def recommend(user_id: int, k: int = Query(10, ge=1, le=20)):
    recs, _ = _data()
    items = recs.get(str(user_id))
    if items is None:
        raise HTTPException(status_code=404, detail=f"No recommendations for user {user_id}")
    return {"user_id": user_id, "k": k, "recommendations": items[:k]}


@app.get("/summary")
def summary():
    _, s = _data()
    return s
