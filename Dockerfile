FROM python:3.12-slim
ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    GAMERLEE_RANKER_GUARD=off \
    GAMERLEE_HEADLESS_LOGIN=1
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends \
        chromium chromium-driver xvfb \
    && rm -rf /var/lib/apt/lists/*
COPY requirements.txt .
RUN pip install -r requirements.txt
COPY . .
CMD ["xvfb-run", "-a", "python3", "-u", "gamerlee_runner.py"]
