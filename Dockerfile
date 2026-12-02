FROM node:22-bookworm-slim

# Install Python 3.11, SSL certs, and build tools for any sdist/wheel fallback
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

# Install Node dependencies & build React frontend
COPY package.json ./
RUN npm install --legacy-peer-deps

COPY . .
RUN npm run build

ENV PYTHONUNBUFFERED=1
ENV PORT=7860
ENV CORS_ORIGINS=*
ENV MAX_BATCH_ROWS=1000
EXPOSE 7860

CMD ["/app/.venv/bin/uvicorn", "backend.app.main:app", "--host", "0.0.0.0", "--port", "7860"]
