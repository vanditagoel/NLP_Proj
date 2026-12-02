"""FastAPI application entrypoint serving REST APIs and generated Matplotlib PNG charts."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from backend.app.routes.api import router
from ml.utils import CHARTS_DIR, ROOT_DIR, ensure_directories

ensure_directories()

_raw_origins = os.getenv("CORS_ORIGINS", "*").strip()
_allow_origins = [o.strip() for o in _raw_origins.split(",") if o.strip()] if _raw_origins else ["*"]

app = FastAPI(
    title="Indic Climate Stance Detection API",
    description="CSET 346: Detecting Stance in Media on Global Warming for Indic Languages",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=_allow_origins,
    allow_credentials=_allow_origins != ["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def root_health() -> dict[str, Any]:
    return {"status": "ok"}


app.include_router(router)
app.mount("/charts", StaticFiles(directory=str(CHARTS_DIR)), name="charts")

DIST_DIR = Path(ROOT_DIR) / "dist"
if (DIST_DIR / "assets").exists():
    app.mount("/assets", StaticFiles(directory=str(DIST_DIR / "assets")), name="assets")


@app.get("/")
def serve_frontend_root() -> Any:
    index_file = DIST_DIR / "index.html"
    if index_file.exists():
        return FileResponse(index_file)
    return {
        "service": "Indic Climate Stance Detection API",
        "docs": "/docs",
        "health": "/health",
        "api_health": "/api/health",
    }
