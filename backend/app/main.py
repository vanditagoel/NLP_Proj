"""FastAPI application entrypoint serving REST APIs and generated Matplotlib PNG charts."""
from __future__ import annotations

import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from backend.app.routes.api import router
from backend.app.services.ml_service import get_default_model_key, get_readiness_info
from ml.models.transformer import ensure_final_model_weights
from ml.utils import CHARTS_DIR, MODELS_DIR, ROOT_DIR, ensure_directories

ensure_directories()

_raw_origins = os.getenv("CORS_ORIGINS", "*").strip()
_allow_origins = (
    [o.strip().rstrip("/") for o in _raw_origins.split(",") if o.strip()]
    if _raw_origins
    else ["*"]
)
_allow_origin_regex = os.getenv("CORS_ORIGIN_REGEX", "").strip() or None


@asynccontextmanager
async def lifespan(_app: FastAPI):
    default_key = get_default_model_key()
    target_dir = Path(MODELS_DIR) / (default_key if default_key else "xlmr")
    ensure_final_model_weights(target_dir)
    if os.getenv("PRELOAD_DEFAULT_MODEL", "").strip().lower() in ("1", "true", "yes"):
        try:
            from backend.app.services.ml_service import predict_single

            predict_single("Climate change is a serious concern.", language="English")
        except Exception:
            pass
    yield


app = FastAPI(
    title="Indic Climate Stance Detection API",
    description="CSET 346: Detecting Stance in Media on Global Warming for Indic Languages",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=_allow_origins,
    allow_origin_regex=_allow_origin_regex,
    allow_credentials=_allow_origins != ["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def root_health() -> dict[str, Any]:
    return {"status": "ok", **get_readiness_info()}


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
