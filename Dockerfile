FROM python:3.11-slim

# System deps required by osmnx/geopandas stack and catboost/lightgbm
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    libgomp1 \
    libspatialindex-dev \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# Hugging Face Spaces expects the app on port 7860; Render/Railway inject $PORT
ENV PORT=7860
ENV RUNNING_IN_DOCKER=1
EXPOSE 7860

CMD ["python", "app.py"]