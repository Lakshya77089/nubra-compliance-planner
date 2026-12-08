FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 \
    FASTEMBED_CACHE_PATH=/app/data/models
WORKDIR /app

COPY requirements.txt .
RUN pip install -r requirements.txt

# Source documents, config and code. The index (chunks, embeddings, LanceDB tables)
# is built at image build time, so the container starts serving immediately.
COPY config ./config
COPY data/raw ./data/raw
COPY planner ./planner
COPY eval ./eval
RUN python -m planner ingest

EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=5s --start-period=30s --retries=3 \
  CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://localhost:8000/healthz').status==200 else 1)"
CMD ["python", "-m", "planner", "serve", "--host", "0.0.0.0", "--port", "8000"]
