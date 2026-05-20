FROM python:3.11-slim

WORKDIR /app

# Heavy, rarely-changing deps first. Installing them + preloading the embedding
# model in their own layers means a volatile-dependency change below does NOT
# re-download the model.
COPY requirements-ml.txt .
RUN pip install --no-cache-dir -r requirements-ml.txt

# Pre-download embedding model + nltk sentence tokenizer at build time so
# `docker run` is offline-safe and fast.
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('BAAI/bge-small-en-v1.5')"
RUN python -c "import nltk; nltk.download('punkt_tab', quiet=True); nltk.download('punkt', quiet=True)"

# Volatile deps — a change here rebuilds only this cheap layer.
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY scraper.py analyze.py config_loader.py jsonl_writer.py ./
COPY tests/ ./tests/

RUN mkdir -p /app/data

ENTRYPOINT ["python"]
CMD ["scraper.py"]
