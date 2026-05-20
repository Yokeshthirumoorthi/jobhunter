default: help

help:
    @just --list

build:
    docker build -t jobhunter .

clean:
    rm -rf data/run_*

clean-all: clean
    rm -f data/seen.db

scrape: build
    docker run --rm \
      -v "$(pwd)/data:/app/data" \
      -v "$(pwd)/config.yaml:/app/config.yaml:ro" \
      jobhunter scraper.py

analyze: build
    docker run --rm \
      -v "$(pwd)/data:/app/data" \
      -v "$(pwd)/config.yaml:/app/config.yaml:ro" \
      jobhunter analyze.py

fresh: clean scrape

all: clean scrape analyze

test: build
    docker run --rm \
      -v "$(pwd)/config.yaml:/app/config.yaml:ro" \
      jobhunter -m pytest tests/ -q

test-fast:
    pytest tests/ -q
