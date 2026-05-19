FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Pre-download embedding model + nltk sentence tokenizer at build time so
# `docker run` is offline-safe and fast.
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('BAAI/bge-small-en-v1.5')"
RUN python -c "import nltk; nltk.download('punkt_tab', quiet=True); nltk.download('punkt', quiet=True)"

COPY scraper.py analyze.py ./
COPY tests/ ./tests/

RUN mkdir -p /app/data

ENTRYPOINT ["python"]
CMD ["scraper.py"]
