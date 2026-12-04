FROM node:22-slim AS frontend-builder

WORKDIR /app
COPY package.json package-lock.json ./
RUN npm install --legacy-peer-deps

COPY index.html tsconfig.json vite.config.ts ./
COPY src ./src
COPY frontend ./frontend
COPY results/charts ./results/charts
RUN npm run build:frontend && npm run build:charts

FROM python:3.11.11-slim

RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt ./
RUN python -m pip install --no-cache-dir --upgrade pip setuptools wheel \
    && (python -m pip install --no-cache-dir --prefer-binary --index-url https://download.pytorch.org/whl/cpu torch \
        || python -m pip install --no-cache-dir --prefer-binary torch) \
    && python -m pip install --no-cache-dir --prefer-binary -r requirements.txt

COPY . .
COPY --from=frontend-builder /app/dist ./dist

RUN mkdir -p /app/models/xlmr /app/models/final_model /app/results \
    && chmod -R 777 /app/models /app/results

ENV PYTHONUNBUFFERED=1
ENV HF_HOME=/tmp/huggingface
ENV PORT=7860
ENV DEFAULT_MODEL_KEY=xlmr
ENV FINAL_MODEL_REPO=Yaditi/indic-climate-stance-xlmr
ENV CORS_ORIGINS=*
ENV CORS_ORIGIN_REGEX=
ENV MAX_BATCH_ROWS=1000
EXPOSE 7860

CMD ["sh", "-c", "uvicorn backend.app.main:app --host 0.0.0.0 --port ${PORT:-7860}"]
