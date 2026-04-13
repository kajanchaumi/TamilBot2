# ── Base image ────────────────────────────────────────────────────
# python:3.10-slim is small (~130MB) and has everything Flask needs.
FROM python:3.10-slim

# ── Working directory ─────────────────────────────────────────────
WORKDIR /app

# ── System dependencies ───────────────────────────────────────────
# gcc/g++ needed to compile some Python packages (e.g. sentencepiece)
# curl needed for health checks during build
RUN apt-get update && apt-get install -y \
    gcc \
    g++ \
    git \
    curl \
    libgl1-mesa-glx \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# ── HuggingFace model cache directory ────────────────────────────
# Models are cached here so repeated queries don't re-download them.
# Note: on free HuggingFace Spaces, this cache resets on container restart.
ENV TRANSFORMERS_CACHE=/app/.cache/huggingface
ENV HF_HOME=/app/.cache/huggingface
RUN mkdir -p /app/.cache/huggingface

# ── Python dependencies ───────────────────────────────────────────
# Copy requirements first — Docker caches this layer.
# If requirements.txt doesn't change, pip install is skipped on rebuild.
COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# ── Copy project files ────────────────────────────────────────────
COPY . .

# ── Ensure src package is importable ─────────────────────────────
RUN touch src/__init__.py

# ── Port ─────────────────────────────────────────────────────────
# HuggingFace Spaces REQUIRES port 7860.
EXPOSE 7860

# ── Start command ─────────────────────────────────────────────────
# Gunicorn is the production WSGI server for Flask.
# -w 1          → 1 worker (safe for shared LangChain/PyTorch state)
# --timeout 300 → 5-minute timeout (RAG + translation can be slow)
# --bind        → listen on all interfaces at port 7860
# app:app       → module "app", Flask instance named "app"
CMD ["gunicorn", "-w", "1", "--timeout", "300", "--bind", "0.0.0.0:7860", "app:app"]
