# Style-recommender API (Stage 4). Image size is dominated by CPU-only PyTorch.
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
WORKDIR /app

COPY requirements-api.txt .
RUN pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu \
 && pip install -r requirements-api.txt

COPY setup.py .
COPY src/ src/
RUN pip install --no-deps .
COPY api/ api/
COPY models/ models/

# MODEL_VERSION selects the bundle in models/<version>; empty = use models/CURRENT
ENV MODEL_VERSION=""
RUN useradd -m appuser
USER appuser
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s CMD python -c "import urllib.request;urllib.request.urlopen('http://localhost:8000/health')"
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
