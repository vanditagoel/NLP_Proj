# Phase 6 — Deployment Configuration & Verification Report

**Selected Production Model:** `IndicBERTv2 (ai4bharat/IndicBERTv2-MLM-only)` saved in [`models/final_model/`](../models/final_model/)
**Backend:** FastAPI (`backend/app/main.py`, `backend/app/routes/api.py`, `backend/app/services/ml_service.py`)
**Frontend:** React + TypeScript + Vite (`frontend/` built into `dist/` and served directly by FastAPI on `/`)

---

## 1. Environment Variables (`.env.example`)

| Variable | Default | Purpose |
|---|---|---|
| `HF_TOKEN` | *(empty)* | Optional Hugging Face Hub token (only needed to push/deploy to Hugging Face Spaces or pull private repos) |
| `DEFAULT_MODEL_KEY` | `indicbert` | Default model key used when `model_key` is omitted in `POST /api/predict` or `POST /api/predict/batch` |
| `CORS_ORIGINS` | `*` | Comma-separated allowed CORS origins (`*` for open public access) |
| `MAX_BATCH_ROWS` | `1000` | Maximum CSV rows accepted per `POST /api/predict/batch` upload |
| `PORT` | `7860` (Docker) / `8001` (local) | HTTP bind port for Uvicorn / Hugging Face Spaces Docker SDK |

---

## 2. Implemented & Verified API Endpoints

- `GET /` — Serves the built Vite React SPA (`dist/index.html`) when built, or JSON service metadata otherwise.
- `GET /health` & `GET /api/health` — Returns `{"status": "ok"}` (HTTP `200`).
- `GET /api/project` — Returns project metadata, trained model count (`9 / 9`), and dataset summary (`22,202` rows).
- `GET /api/models` — Lists all 9 models with real `trained: true` status and evaluated metrics.
- `POST /api/predict` — Classifies single Hindi, Bengali, or English comments (`Favour` / `Against` / `None`), returning `stance`, `confidence`, `probabilities`, `detected_language`, `model_key`, and `processing_time_ms`. Rejects empty/whitespace text (`422`/`400`) and unknown model keys (`400`).
- `POST /api/predict/compare` — Compares predictions across all trained models with agreement summary.
- `POST /api/predict/batch` — Accepts CSV uploads (`multipart/form-data`, up to `MAX_BATCH_ROWS=1000`), returning JSON counts + rows or downloadable UTF-8 CSV (`return_csv=true`).

---

## 3. Local End-to-End HTTP Verification (Unseen Comments)

Verified live against `uvicorn backend.app.main:app` serving the built React frontend + `models/final_model` (`indicbert`):

- `GET /` -> `200 text/html; charset=utf-8` (`1,506` bytes)
- `GET /health` -> `200 {"status": "ok"}`
- `GET /api/health` -> `200 {"status": "ok"}`
- `OPTIONS /api/predict` CORS -> `200`, `access-control-allow-origin: *`
- Unseen Hindi (`Favour`): `"बढ़ते तापमान और ग्लेशियर पिघलने को रोकने के लिए हमें सौर ऊर्जा पर तुरंत ध्यान देना चाहिए।"` → `indicbert`, `Hindi`, **`Favour`** (confidence `0.9996`)
- Unseen Bengali (`Favour`): `"জলবায়ু পরিবর্তনের ফলে বাংলাদেশের উপকূলীয় অঞ্চলে সমুদ্রের জলস্তর দ্রুত বাড়ছে, অবিলম্বে পদক্ষেপ জরুরি।"` → `indicbert`, `Bengali`, **`Favour`** (confidence `0.9997`)
- Unseen English (`Against`): `"Global warming theories are exaggerated by politicians to impose higher fuel taxes on citizens."` → `indicbert`, `English`, **`Against`** (confidence `0.9997`)
- Unseen Bengali (`None`): `"আগামীকাল ঢাকা শহরে আকাশ আংশিক মেঘলা থাকতে পারে এবং হালকা বৃষ্টির সম্ভাবনা রয়েছে।"` → `indicbert`, `Bengali`, **`None`** (confidence `0.9347`)
- Empty / Whitespace / Unknown model -> HTTP `422` / `400` / `400`

---

## 4. Free-Tier Public Hosting Configuration (Hugging Face Spaces Docker SDK)

[`Dockerfile`](file:///Users/yaditiarora/.gemini/antigravity/scratch/NLP_Proj-main/Dockerfile) is configured for **Hugging Face Spaces (Docker SDK, free CPU Basic tier — 16 GB RAM, port `7860`)**:
- Installs CPU PyTorch + Python dependencies in `/app/.venv`.
- Installs Node dependencies and builds the React + Vite UI (`npm run build` → `dist/`).
- Launches `/app/.venv/bin/uvicorn backend.app.main:app --host 0.0.0.0 --port 7860` serving both the UI and FastAPI API from `models/final_model/`.

### Deployment Status & Manual Step Required
- **Local Verification:** Complete and passing.
- **Public URL Deployment:** **Not yet pushed to a live public Hugging Face Space** because no Hugging Face authentication token (`HF_TOKEN` / `huggingface-cli` login) is configured in this environment.
- **To deploy to Hugging Face Spaces (free tier):**
  1. Create a new Space on https://huggingface.co/new-space with **SDK = Docker** and **CPU basic (16GB RAM, Free)**.
  2. Add a YAML frontmatter block (`sdk: docker`, `app_port: 7860`) to the Space's `README.md`, and push this repository (including `models/final_model/` via Git LFS for `*.safetensors`) using your `HF_TOKEN`.
  3. Once built, verify the public URL via `GET https://<your-space>.hf.space/health` and `POST https://<your-space>.hf.space/api/predict`.
