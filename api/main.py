"""URL-checking API used by the browser extension, email gateway or SOAR playbooks.

Run:  uvicorn api.main:app --port 8000
"""
from __future__ import annotations

import sys
from functools import lru_cache
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import config  # noqa: E402
from src.predict import PhishingURLDetector  # noqa: E402

app = FastAPI(title="Phishing URL Detector", version="1.0.0")
# The Chrome extension calls the API from the browser -> allow CORS (restrict origins in production)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


@lru_cache(maxsize=1)
def detector() -> PhishingURLDetector:
    if not config.BUNDLE_PATH.exists():
        raise HTTPException(503, "Model not trained. Run: python -m src.train")
    return PhishingURLDetector()


@lru_cache(maxsize=50_000)        # in production use Redis with a TTL
def _cached_check(url: str) -> dict:
    return detector().check(url)


class URLIn(BaseModel):
    url: str = Field(..., min_length=4, max_length=4096)


class URLsIn(BaseModel):
    urls: list[str] = Field(..., max_length=1000)


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "model_loaded": config.BUNDLE_PATH.exists()}


@app.post("/check-url")
def check_url(body: URLIn) -> dict:
    return _cached_check(body.url.strip())


@app.post("/check-urls")
def check_urls(body: URLsIn) -> list[dict]:
    if not body.urls:
        raise HTTPException(400, "urls must not be empty")
    return detector().check_many([u.strip() for u in body.urls])
