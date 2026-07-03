FROM python:3.9-slim

WORKDIR /app

# Install system libraries required by LightGBM, Psycopg2, and setup tools
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    libgomp1 \
    libpq-dev \
    && rm -rf /var/lib/apt/lists/*

COPY apps/api/requirements.txt requirements.txt
RUN pip install --no-cache-dir -r requirements.txt

# Copy package config and sources
COPY configs/configs/ /app/configs/
COPY src/ /app/src/
COPY apps/api/main.py /app/main.py

ENV PYTHONUNBUFFERED=1
ENV PYTHONPATH=/app

EXPOSE 8000

CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
