FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY scraper.py .
RUN mkdir -p /app/data

ENTRYPOINT ["python", "scraper.py"]
