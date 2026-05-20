set dotenv-load := true

default: help

help:
    @just --list

# Build the image. Only needed on first use or when requirements.txt / Dockerfile change.
# scrape/analyze/test bind-mount the .py source, so code edits need no rebuild.
build:
    docker build -t jobhunter .

# Remove all run directories — full reset, incl. cross-run dedup history.
clean:
    rm -rf data/run_*

# Run the scraper for a profile, e.g.  just scrape ai_engineer_manager
scrape profile:
    docker run --rm \
      -v "$(pwd)/data:/app/data" \
      -v "$(pwd)/config:/app/config:ro" \
      -v "$(pwd)/src/scraper.py:/app/scraper.py:ro" \
      -v "$(pwd)/src/config_loader.py:/app/config_loader.py:ro" \
      -v "$(pwd)/src/jsonl_io.py:/app/jsonl_io.py:ro" \
      jobhunter scraper.py --profile {{profile}}

# Run gap analysis for a profile, e.g.  just analyze ai_engineer_manager
analyze profile:
    docker run --rm \
      -e OPENROUTER_API_KEY \
      -v "$(pwd)/data:/app/data" \
      -v "$(pwd)/config:/app/config:ro" \
      -v "$(pwd)/src/analyze.py:/app/analyze.py:ro" \
      -v "$(pwd)/src/config_loader.py:/app/config_loader.py:ro" \
      jobhunter analyze.py --profile {{profile}}

fresh profile: clean (scrape profile)

all profile: clean (scrape profile) (analyze profile)

test:
    docker run --rm \
      -v "$(pwd)/config:/app/config:ro" \
      -v "$(pwd)/src/scraper.py:/app/scraper.py:ro" \
      -v "$(pwd)/src/analyze.py:/app/analyze.py:ro" \
      -v "$(pwd)/src/config_loader.py:/app/config_loader.py:ro" \
      -v "$(pwd)/src/jsonl_io.py:/app/jsonl_io.py:ro" \
      -v "$(pwd)/tests:/app/tests:ro" \
      jobhunter -m pytest tests/ -q

test-fast:
    pytest tests/ -q
