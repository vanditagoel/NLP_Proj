# Split Production Deployment Guide (Vercel Frontend + Containerized FastAPI Backend)

**Project:** Detecting Stance in Media on Global Warming for Indic Languages (`CSET346 — Milestone 3`)  
**Official GitHub Repository:** `https://github.com/vanditagoel/NLP_Proj` (Target Branch: `milestone-3-final`)  
**Selected Default Production Model:** `XLM-RoBERTa (xlm-roberta-base fine-tuned)` (`DEFAULT_MODEL_KEY=xlmr`, `FINAL_MODEL_REPO=Yaditi/indic-climate-stance-xlmr`, Test Macro F1 `0.9017`, Accuracy `89.94%`, `models/xlmr/model.safetensors` = `1.11 GB` / `1,112,208,084` bytes). *(Note: `IndicBERTv2` is also archived on Hub at `Yaditi/indic-climate-stance-indicbertv2`.)*

---

## 1. Split Deployment Architecture

| Layer | Platform | What Gets Deployed | Why This Split Is Required |
|---|---|---|---|
| **Frontend SPA** | **Vercel** (`Root Directory: .`) | React 19 + TypeScript + Vite bundle (`dist/` + static PNG charts in `dist/charts/`) | Fast global edge CDN for UI assets; `.vercelignore` excludes Python, `.venv/`, `data/`, and all `1.11 GB` weights (`< 5 MB` upload). |
| **FastAPI Backend** | **Hugging Face Spaces (Docker SDK — Free 16 GB RAM)** *(Recommended)* or **Render Standard / Railway Docker** (`>= 4 GB RAM`) | FastAPI + CPU PyTorch + `ml/` + `models/final_model/` (`Dockerfile`) | PyTorch + `IndicBERTv2` (`1.11 GB` `model.safetensors`) exceeds Vercel's 250 MB serverless limit and Render Free's 512 MB RAM ceiling. |

---

## 2. Hosting the 1.11 GB `model.safetensors` Weights (Without Bloating GitHub)

Standard GitHub rejects files over 100 MB, so `.gitignore` excludes `models/final_model/*.safetensors` (`1.11 GB`), `models/trained/`, and intermediate checkpoints (`models/muril/`, `models/xlmr/`, `models/mbert/`, `models/indicbert/`). Only `config.json`, `tokenizer.json`, `tokenizer_config.json`, `training_meta.json`, and `selection_meta.json` live in ordinary Git commits.

Choose **either** of these verified production weight strategies:

### Strategy A — Automated Remote Pull at Container Startup (`FINAL_MODEL_REPO` / `MODEL_WEIGHTS_URL`) *(Recommended for GitHub-connected Render / Railway / HF)*
1. Upload the local `models/final_model/` folder (`config.json`, `model.safetensors`, `tokenizer.json`, `tokenizer_config.json`, `selection_meta.json`, `training_meta.json`) to a Hugging Face **Model Repository** (e.g., `vanditagoel/indic-climate-stance-indicbertv2`):
   ```bash
   huggingface-cli login
   huggingface-cli repo create indic-climate-stance-indicbertv2 --type model
   huggingface-cli upload vanditagoel/indic-climate-stance-indicbertv2 ./models/final_model .
   ```
2. Set `FINAL_MODEL_REPO=vanditagoel/indic-climate-stance-indicbertv2` in your backend host's environment variables (`HF_TOKEN` only needed if the model repo is private).
3. At startup, `backend/app/main.py` calls `ensure_final_model_weights(Path("models/final_model"))`, which skips network download if `model.safetensors` exists locally or downloads cleanly via `huggingface_hub.snapshot_download` otherwise. *(Alternatively, upload `model.safetensors` to a GitHub Release asset or object storage and set `MODEL_WEIGHTS_URL=<https-url>`.)*

### Strategy B — Direct Git LFS Push to Hugging Face Space *(Zero-Config Cold Start)*
If deploying directly to a Hugging Face Docker Space repository via Git + Git LFS:
```bash
git lfs install
git lfs track "*.safetensors" "*.joblib"
```
Push `models/final_model/model.safetensors` directly to the HF Space Git remote (`models/final_model/` will load locally on boot with zero runtime weight download).

---

## 3. Environment Variable Templates

### 3.1 Frontend Environment Variables (`.env.frontend.example` -> Vercel)
| Variable | Value in Production (Vercel) | Purpose |
|---|---|---|
| `VITE_API_BASE_URL` | `https://<your-backend-domain>` *(no trailing slash)* | Target FastAPI URL used by `frontend/src/services/api.ts` for all `/api/*` requests |
| `VITE_CHARTS_BASE_URL` | *(leave empty)* | Uses static charts copied into `dist/charts/` by `npm run vercel-build` |

### 3.2 Backend Environment Variables (`.env.backend.example` -> HF Spaces / Render / Railway)
| Variable | Recommended Production Value | Purpose |
|---|---|---|
| `DEFAULT_MODEL_KEY` | `xlmr` | Default inference model (`XLM-RoBERTa`, Macro F1 `0.9017`) |
| `FINAL_MODEL_REPO` | `Yaditi/indic-climate-stance-xlmr` | Auto-downloads fine-tuned XLM-R weights into `models/xlmr/` if absent locally |
| `MODEL_WEIGHTS_URL` | *(optional fallback)* | Direct HTTPS URL to `model.safetensors` if not using `FINAL_MODEL_REPO` |
| `HF_TOKEN` | *(secret; only if private)* | Hugging Face read token for private `FINAL_MODEL_REPO` |
| `CORS_ORIGINS` | `https://<your-app>.vercel.app` | Comma-separated allowed Vercel production origin(s) (trailing slashes stripped automatically) |
| `CORS_ORIGIN_REGEX` | `https://.*\.vercel\.app` | Permits dynamic Vercel Preview deployment URLs safely |
| `MAX_BATCH_ROWS` | `1000` | Row limit per `POST /api/predict/batch` CSV upload |
| `PRELOAD_DEFAULT_MODEL` | `true` *(optional, warms RAM on boot)* | Loads `IndicBERTv2` weights during ASGI startup so the first user request is fast (~22–60 ms) |
| `PORT` | `7860` | Listen port injected by HF Spaces / Render (`8001` locally) |

---

## 4. Step-by-Step Deployment Procedure

### Step 1: Sync Approved Changes to GitHub `milestone-3-final`
> **Repository Note:** Commit and push strictly to `https://github.com/vanditagoel/NLP_Proj` branch `milestone-3-final` (never commit `.env` or secrets, never commit `model.safetensors` to ordinary Git, and never push directly to `main`).

### Step 2: Deploy the Backend First (to Obtain Backend URL)
1. **Option 1 (Free 16 GB RAM): Hugging Face Spaces (`Docker SDK`)**
   - Create a Space at `https://huggingface.co/new-space` with **SDK = Docker** and **CPU Basic (16 GB RAM, Free)**.
   - Include Space YAML frontmatter in `README.md` (`sdk: docker`, `app_port: 7860`).
   - Push the `milestone-3-final` codebase + either upload `models/final_model` via **Strategy A** (`FINAL_MODEL_REPO`) or **Strategy B** (`git lfs`).
   - Set Space **Variables**: `DEFAULT_MODEL_KEY=indicbert`, `CORS_ORIGINS=http://localhost:5173` *(updated in Step 4 after Vercel URL exists)*, `CORS_ORIGIN_REGEX=https://.*\.vercel\.app`, `PRELOAD_DEFAULT_MODEL=true`.
   - Record your live backend URL: e.g., `https://<username>-<space-name>.hf.space`.
2. **Option 2 (Paid >= 4 GB RAM): Render (`render.yaml` Docker Blueprint) or Railway**
   - Connect `https://github.com/vanditagoel/NLP_Proj` (branch `milestone-3-final`).
   - Choose Docker runtime pointing to `./Dockerfile` and plan with **>= 4 GB RAM** (`render.yaml` configures `healthCheckPath: /health`).
   - Set `FINAL_MODEL_REPO` (Strategy A) + CORS variables.

### Step 3: Deploy the Frontend on Vercel
1. Open Vercel Dashboard -> **Add New Project** -> Import `vanditagoel/NLP_Proj`.
2. Select Production Branch: **`milestone-3-final`**.
3. Configure Build Settings *(automatically matched by `vercel.json`)*:
   - **Root Directory:** `.`
   - **Framework Preset:** `Vite`
   - **Install Command:** `npm install --legacy-peer-deps`
   - **Build Command:** `npm run vercel-build`
   - **Output Directory:** `dist`
4. Under **Environment Variables**, add:
   - `VITE_API_BASE_URL` = `https://<your-live-backend-url>` *(no trailing slash)*
5. Click **Deploy** and note your Vercel URL: e.g., `https://nlp-proj.vercel.app`.

### Step 4: Finalize CORS & Run Live End-to-End Verification
1. Return to your backend dashboard (**HF Spaces Variables** / **Render Env Vars**) and set:
   - `CORS_ORIGINS=https://<your-vercel-domain>.vercel.app,http://localhost:5173`
   - `CORS_ORIGIN_REGEX=https://.*\.vercel\.app`
2. Restart the backend container so updated CORS headers apply, then verify both endpoints and actual predictions:
   ```bash
   # 1. Health & readiness verification (must return final_model_ready: true)
   curl -s https://<your-backend-url>/health

   # 2. CORS preflight from Vercel origin
   curl -i -X OPTIONS https://<your-backend-url>/api/predict \
     -H "Origin: https://<your-vercel-domain>.vercel.app" \
     -H "Access-Control-Request-Method: POST"

   # 3. Hindi prediction test
   curl -s -X POST https://<your-backend-url>/api/predict \
     -H "Content-Type: application/json" \
     -d '{"text": "जलवायु परिवर्तन एक गंभीर संकट है और हमें सौर ऊर्जा अपनानी चाहिए।", "language": "Auto"}'

   # 4. Bengali prediction test
   curl -s -X POST https://<your-backend-url>/api/predict \
     -H "Content-Type: application/json" \
     -d '{"text": "জলবায়ু পরিবর্তনের ফলে সমুদ্রের জলস্তর দ্রুত বাড়ছে।", "language": "Auto"}'
   ```
3. Open `https://<your-vercel-domain>.vercel.app` in the browser and verify **Home**, **Model Testing** (Hindi/Bengali/English + CSV batch upload/download), **Models** (charts & matrices), and **Dataset** tabs all load with zero console/CORS errors.

---

## 5. Identified Deployment Blockers & Remaining Manual Actions

1. **Missing Git Metadata in Current Local Folder:** Workspace `NLP_Proj-main` is an unzipped archive (no `.git`); push cleanly through a local clone of `vanditagoel/NLP_Proj` checked out on `milestone-3-final`.
2. **No Credentials / Hosting Secrets Present Locally:** Vercel account linkage, Hugging Face Hub / Spaces write token (`HF_TOKEN`), and Render/Railway tokens must be supplied manually by the maintainer inside the respective hosting dashboards.
3. **Public Weight Upload Required for Non-LFS Hosts:** `models/final_model/model.safetensors` (`1.11 GB`) must be uploaded once to Hugging Face Hub (`FINAL_MODEL_REPO`) or pushed via Git LFS to Hugging Face Spaces before cold containers can run `indicbert` inference.
4. **Live Public Verification Status:** Local backend startup, CORS preflight, Hindi/Bengali/English predictions, CSV batch processing, `npm run lint`, `npm run vercel-build`, and `pytest` are verified; **live public URL deployment remains pending** completion of the manual Vercel & backend dashboard steps above.
