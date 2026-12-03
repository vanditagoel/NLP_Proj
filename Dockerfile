FROM node:22-bookworm-slim

# Install Python 3, SSL certs, and build tools for any wheel/sdist fallback
RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates \
    build-essential \
    python3 \
    python3-dev \
    python3-venv \
    python3-pip \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Upgrade pip/setuptools/wheel first, then install CPU PyTorch and Python dependencies
COPY requirements.txt ./
RUN python3 -m venv /app/.venv \
    && /app/.venv/bin/python -m pip install --no-cache-dir --upgrade pip setuptools wheel \
    && (/app/.venv/bin/python -m pip install --no-cache-dir --prefer-binary --index-url https://download.pytorch.org/whl/cpu torch \
        || /app/.venv/bin/python -m pip install --no-cache-dir --prefer-binary torch) \
    && /app/.venv/bin/python -m pip install --no-cache-dir --prefer-binary -r requirements.txt

# Install Node dependencies & build optional unified fallback frontend (dist/)
COPY package.json ./
RUN npm install --legacy-peer-deps

COPY . .
RUN npm run build:frontend && npm run build:charts \
    && mkdir -p /app/models/final_model /app/results \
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

CMD ["sh", "-c", "/app/.venv/bin/uvicorn backend.app.main:app --host 0.0.0.0 --port ${PORT:-7860}"]
