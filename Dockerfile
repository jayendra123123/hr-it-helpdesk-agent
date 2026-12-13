FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 \
    EMBEDDING_MODEL=/opt/embeddings/all-MiniLM-L6-v2 \
    ANONYMIZED_TELEMETRY=False

WORKDIR /app
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home --uid 10001 helpdesk
COPY requirements.txt ./
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu 'torch==2.7.1' \
    && pip install --no-cache-dir -r requirements.txt \
    && pip check
RUN python -c "import os; from huggingface_hub import snapshot_download; snapshot_download(repo_id='sentence-transformers/all-MiniLM-L6-v2', revision='c9745ed1d9f207416be6d2e6f8de32d1f16199bf', local_dir=os.environ['EMBEDDING_MODEL'], allow_patterns=['*.json', '1_Pooling/config.json', 'vocab.txt', 'model.safetensors'])" \
    && chmod -R a+rX "$EMBEDDING_MODEL"
ENV HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
USER helpdesk
RUN python -c "import os; from sentence_transformers import SentenceTransformer; model = SentenceTransformer(os.environ['EMBEDDING_MODEL'], device='cpu', local_files_only=True); assert model.encode('Helpdesk startup check').shape == (384,)"
COPY *.py init.sql ./
COPY docs/ docs/
COPY static/ static/
EXPOSE 8000
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
