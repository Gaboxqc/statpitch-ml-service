# The prediction API as it runs on Render, in a container. Start it with
# `docker compose up --build`. Render does not use this file (decision 011).

# The version render.yaml names. tests/test_deployment.py compares the two.
FROM python:3.11.18-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    STATPITCH_READ_ONLY=1

WORKDIR /app

# The packages change rarely and take almost all of the build time, so they come
# first: new code or data then reuses this step.
COPY requirements-serving.txt ./
RUN pip install --no-cache-dir -r requirements-serving.txt
RUN pip uninstall -y scipy

# requirements.in is not installed. pyproject.toml reads it, so pip wants it there.
COPY pyproject.toml requirements.in ./
COPY src ./src
RUN pip install --no-cache-dir -e . --no-deps

# A snapshot, as on Render: new data needs a new build.
COPY data ./data

RUN useradd --system --no-create-home api
USER api

EXPOSE 8000

# /health answers 200 with "status": "ok" even when data files are missing, so an
# answer alone proves little. `ready` covers the club ratings; the other two are
# empty when there are no predictions.
HEALTHCHECK --interval=30s --timeout=5s --retries=2 --start-period=30s --start-interval=2s \
  CMD ["python", "-c", "import json, urllib.request as r; h = json.load(r.urlopen('http://127.0.0.1:8000/health')); assert h['ready'] and h['goal_model_version'] and h['results_through'], h"]

CMD ["uvicorn", "statpitch.serving.app:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
