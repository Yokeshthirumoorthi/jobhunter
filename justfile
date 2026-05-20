set dotenv-load := true

default: help

help:
    @just --list

# Build the image. Only needed on first use or when requirements.txt / Dockerfile change.
# scrape/analyze/test bind-mount the .py source, so code edits need no rebuild.
build:
    docker build -t jobhunter .

clean:
    rm -rf data/run_*

clean-all: clean
    rm -f data/seen.db

scrape:
    docker run --rm \
      -v "$(pwd)/data:/app/data" \
      -v "$(pwd)/config.yaml:/app/config.yaml:ro" \
      -v "$(pwd)/scraper.py:/app/scraper.py:ro" \
      jobhunter scraper.py

analyze:
    docker run --rm \
      -e OPENROUTER_API_KEY \
      -v "$(pwd)/data:/app/data" \
      -v "$(pwd)/config.yaml:/app/config.yaml:ro" \
      -v "$(pwd)/analyze.py:/app/analyze.py:ro" \
      jobhunter analyze.py

fresh: clean scrape

all: clean scrape analyze

test:
    docker run --rm \
      -v "$(pwd)/config.yaml:/app/config.yaml:ro" \
      -v "$(pwd)/scraper.py:/app/scraper.py:ro" \
      -v "$(pwd)/tests:/app/tests:ro" \
      jobhunter -m pytest tests/ -q

test-fast:
    pytest tests/ -q
