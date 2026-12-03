# Detecting Stance in Media on Global Warming for Indic Languages (CSET346 — Milestone 3)

An end-to-end multilingual NLP/ML research, benchmarking, and full-stack inference system for classifying social-media and news comments into **`Favour`**, **`Against`**, or **`None`** across **Hindi**, **Bengali**, and **English** toward the target claim:

> *"Climate change and global warming is a serious concern."*

---

## Key Milestone 3 Results

All 9 models (5 classical + 4 Hugging Face transformers) were trained on the leakage-free 70/15/15 split (`15,535` Train / `3,298` Validation / `3,369` Test; `0` `group_id` overlap) and additionally evaluated on a `1,059`-row non-templated real-corpus subset and an independent external benchmark (`AlanYky/climaBench-climateStance`, `900` unseen tweets, `0` overlap):

| Model | Test Acc | Test Macro F1 | Hindi F1 | Bengali F1 | English F1 | Real-Only F1 (`n=1,059`) | ClimaBench Exp A (`n=900`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **IndicBERTv2 (`ai4bharat/IndicBERTv2-MLM-only`) — Selected** | 89.88% | 90.12% | 99.18% | 98.86% | 82.44% | **55.33%** (Bn: **64.05%**) | 42.82% (Exp B: **53.91%**) |
| **XLM-RoBERTa (`xlm-roberta-base`)** | **89.94%** | **90.17%** | **99.34%** | 98.59% | **82.51%** | 53.24% (Bn: 36.67%) | **46.47%** (Exp C: **58.46%**) |
| **MuRIL (`google/muril-base-cased`)** | 89.76% | 90.04% | **99.34%** | 98.93% | 82.16% | 50.28% (Bn: 43.27%) | 30.58% (Exp B: 39.87%) |
| **mBERT (`bert-base-multilingual-cased`)** | 89.67% | 89.94% | 98.85% | **99.09%** | 82.00% | 50.68% (Bn: 46.78%) | 39.08% (Exp B: 53.78%) |
| **TF-IDF + Logistic Regression** | 88.33% | 88.67% | 98.10% | 98.50% | 80.15% | 46.72% | 38.59% |
| **TF-IDF + Linear SVM (Calibrated)** | 88.04% | 88.50% | 98.11% | 98.92% | 79.43% | 41.46% | 32.22% |
| **TF-IDF + Multinomial Naive Bayes** | 87.38% | 87.95% | 99.06% | 98.04% | 77.79% | 29.13% | 17.15% |
| **Word2Vec + Logistic Regression** | 85.84% | 86.10% | 96.89% | 97.79% | 75.89% | 38.45% | 27.93% |
| **FastText + Logistic Regression** | 85.46% | 85.87% | 96.94% | 96.52% | 75.72% | 36.98% | 23.52% |

**Final Model Selected:** **`IndicBERTv2 (ai4bharat/IndicBERTv2-MLM-only)`** — highest validation Macro F1 (`0.9048`), #1 on the non-templated real test subset (`55.33%` Macro F1; `64.05%` real Bengali F1), #1 transformer in external-only ClimaBench (`53.91%`), and `1.8×` faster inference than XLM-RoBERTa.

---

## Repository Structure

- **`ml/`** — Modular Python ML pipeline:
  - `ml.dataset.{download,inspect,prepare,analyze,seed_climate_data}`: `mlburnham/Pol_NLI` paired-hypothesis reconstruction, leak-free `group_stratified_split`, dataset statistics, and charts.
  - `ml.translation.translate`: Deterministic 50/50 Hindi/Bengali translation with SHA-256 JSON cache (`Helsinki-NLP/opus-mt-en-hi`, `shhossain/opus-mt-en-to-bn`).
  - `ml.preprocessing.cleaner`: Unicode NFC normalization, URL/@mention stripping, and Devanagari/Bengali/English script identification.
  - `ml.features.embeddings`: Train-split-only Gensim Word2Vec & FastText vectorizers.
  - `ml.models.{classical,specs,transformer}`: 5 classical pipelines and 4 Hugging Face transformers (`muril`, `mbert`, `xlmr`, `indicbert` using open `ai4bharat/IndicBERTv2-MLM-only`, supporting CUDA, Apple Silicon MPS, and CPU).
  - `ml.training.{train_classical,train_transformer,train_all}` & `ml.evaluation.{evaluate,metrics}` & `ml.benchmark`.
- **`backend/`** — FastAPI REST server (`backend/app/main.py`, `routes/api.py`, `services/ml_service.py`) exposing `/health`, `/api/health`, `/api/project`, `/api/dataset/stats`, `/api/dataset/samples`, `/api/models`, `/api/evaluation`, `/api/train`, `/api/predict`, `/api/predict/compare`, `/api/predict/batch`, `/charts/*`, and serving the built React SPA (`dist/`) on `/`.
- **`frontend/` & `src/`** — React 19 + TypeScript + Vite + Tailwind UI (`Home`, `Model Testing` + batch CSV upload, `Models` + confusion matrices, `Dataset`).
- **`models/final_model/`** — Final selected `IndicBERTv2` configuration, tokenizer, and selection metadata (`selection_meta.json`, `training_meta.json`). *(Large `*.safetensors` weight files `>100 MB` are excluded from standard Git via `.gitignore`; see Model Checkpoint Setup below.)*
- **`data/`** — Primary `22,202`-row dataset (`data/processed/climate_stance_dataset.csv`), `70/15/15` leak-free splits (`data/splits/`), `Pol_NLI` source & auxiliary files, translation cache, and independent external dataset (`data/external/climabench_climate_stance.csv`, `900` tweets).
- **`scripts/`** — Milestone 3 evaluation and submission scripts:
  - `scripts/run_external_evaluation.py`: Cross-dataset generalization experiments A, B, and C.
  - `scripts/generate_predictions.py`: Batch inference script for faculty `input.csv` (`Id`, `text` → `predictions.csv`).
  - `scripts/validate_output.py`: Validates row counts, IDs, label set (`Favour`/`Against`/`None`), and Hindi/Bengali script balance.
- **`reports/`** — Complete Milestone 3 documentation, recalculated statistics, external evaluation, final comparison CSV/MD, deployment guide, and system architecture diagrams (`model_architecture.mmd` & `model_architecture.png`).
- **`tests/`** — Automated `pytest` suite (`tests/test_pipeline.py`).

---

## Installation

### 1. Python Environment (Python 3.11 / 3.12 recommended)

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

### 2. Node / Frontend Dependencies

```bash
npm install --legacy-peer-deps
npm run build
```

### 3. Environment Variables

Copy `.env.example` to `.env` if customizing deployment settings:

```bash
cp .env.example .env
```

---

## Model Checkpoint Setup (IndicBERTv2 & Classical Models)

Because GitHub enforces a `100 MB` per-file limit, large binary weights (`models/final_model/model.safetensors`, ~1.0 GB) are excluded by `.gitignore`. You can restore all trained checkpoints cleanly in two ways:

### Option A — Reproduce Locally (Recommended, No Auth Required)

```bash
# 1. Train all 5 classical models (~30 seconds)
.venv/bin/python -m ml.training.train_classical

# 2. Download open ai4bharat/IndicBERTv2-MLM-only from Hugging Face & fine-tune on climate_train.csv
.venv/bin/python -m ml.training.train_transformer --model indicbert --epochs 2 --batch-size 16 --grad-accum 1 --lr 5e-5

# 3. Copy the trained checkpoint into models/final_model/ (preserving selection_meta.json)
cp models/indicbert/model.safetensors models/final_model/model.safetensors

# 4. (Optional) Fine-tune the other 3 transformers & re-evaluate all 9 models
.venv/bin/python -m ml.training.train_transformer --model muril --epochs 2 --batch-size 16 --grad-accum 1 --lr 5e-5
.venv/bin/python -m ml.training.train_transformer --model mbert --epochs 2 --batch-size 16 --grad-accum 1 --lr 5e-5
.venv/bin/python -m ml.training.train_transformer --model xlmr --epochs 2 --batch-size 16 --grad-accum 1 --lr 5e-5
.venv/bin/python -m ml.evaluation.evaluate
```

### Option B — Using Git LFS (If Hosting Binary Weights Directly)

```bash
git lfs install
git lfs track "models/final_model/*.safetensors"
```

---

## Execution & Prediction

### Run Backend + Built Frontend Locally

```bash
.venv/bin/uvicorn backend.app.main:app --host 0.0.0.0 --port 8001
```

Or run Vite dev server (`http://localhost:5173`, proxied to FastAPI `:8001`):

```bash
cd frontend && npm run dev
```

### Example API Requests

```bash
# Health check
curl http://127.0.0.1:8001/health

# Single prediction (defaults to selected final model: indicbert)
curl -X POST http://127.0.0.1:8001/api/predict \
  -H "Content-Type: application/json" \
  -d '{"text": "जलवायु परिवर्तन एक गंभीर संकट है और हमें सौर ऊर्जा को अपनाना चाहिए।", "language": "Auto"}'
```

### 1,000-Sample Faculty Evaluation Pipeline (`input.csv`)

```bash
# Generate predictions (reads Id, text columns; defaults to models/final_model)
.venv/bin/python scripts/generate_predictions.py --input input.csv --output predictions.csv

# Validate output format, IDs, label set, and 500 Bengali / 500 Hindi distribution
.venv/bin/python scripts/validate_output.py --input input.csv --predictions predictions.csv
```

### External Cross-Dataset Generalization Benchmark

```bash
.venv/bin/python scripts/run_external_evaluation.py --exp-c-transformers indicbert xlmr
```

---

## Testing

```bash
# Python unit & FastAPI integration tests
.venv/bin/pytest -v

# TypeScript type-check & production Vite build
npm run lint
npm run build
```

---

## Deployment (Vercel Frontend + Separate FastAPI Container Backend)

The project uses a split deployment architecture so the `1.11 GB` PyTorch checkpoint (`models/final_model/model.safetensors`) never enters Vercel serverless limits or ordinary GitHub commits:

- **Frontend (Vercel):** Set **Root Directory = `.`**, **Build Command = `npm run vercel-build`**, **Install Command = `npm install --legacy-peer-deps`**, **Output Directory = `dist`**, and set `VITE_API_BASE_URL` to your deployed backend URL (see `.env.frontend.example` and `vercel.json`).
- **Backend (Hugging Face Spaces Free 16 GB RAM Docker SDK or Render Standard / Railway):** Built from `Dockerfile` serving Uvicorn on `$PORT` (`7860` default). When deploying from GitHub without Git LFS, set `FINAL_MODEL_REPO` (or `MODEL_WEIGHTS_URL`) so `scripts/download_model.py` / FastAPI startup fetches `model.safetensors` cleanly into `models/final_model/` (see `.env.backend.example`).

```bash
docker build -t indic-climate-stance .
docker run -p 7860:7860 -e DEFAULT_MODEL_KEY=indicbert -e CORS_ORIGINS=https://your-app.vercel.app indic-climate-stance
```

See [`reports/deployment_guide.md`](reports/deployment_guide.md) for the complete step-by-step Vercel + backend checklist, 1.11 GB weight hosting options, and verification commands.

---

## Milestone 3 Reports

- [`reports/milestone3_repository_audit.md`](reports/milestone3_repository_audit.md)
- [`reports/dataset_provenance.md`](reports/dataset_provenance.md) & [`reports/dataset_statistics.md`](reports/dataset_statistics.md)
- [`reports/external_dataset_provenance.md`](reports/external_dataset_provenance.md) & [`reports/cross_dataset_evaluation.md`](reports/cross_dataset_evaluation.md)
- [`reports/final_model_comparison.md`](reports/final_model_comparison.md) & [`reports/final_model_selection.md`](reports/final_model_selection.md)
- [`reports/model_architecture.png`](reports/model_architecture.png) & [`reports/model_architecture.mmd`](reports/model_architecture.mmd)
- [`reports/deployment_guide.md`](reports/deployment_guide.md)
