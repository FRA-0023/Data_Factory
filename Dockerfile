# Multi-stage container image for Data Factory OS with non-root isolation
FROM python:3.11-slim AS builder

ENV PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /build

RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

COPY requirements.txt .
RUN pip install --upgrade pip && \
    pip install -r requirements.txt

COPY worker/ ./worker/


FROM python:3.11-slim AS runtime

LABEL org.opencontainers.image.title="Data Factory OS" \
      org.opencontainers.image.description="Deterministic Econometrics & Calibrated AI Synthesis Runtime" \
      org.opencontainers.image.source="https://github.com/FRA-0023/Data_Factory"

ENV PATH="/opt/venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PDF_BROWSER_PATH=/usr/bin/chromium \
    DATA_FACTORY_CONTAINER=1 \
    DATA_FACTORY_INBOX=/app/inbox \
    WORKSPACE_ROOT=/app \
    DEBIAN_FRONTEND=noninteractive

# Install headless Chromium and system typographic fonts required for vector PDF rendering
RUN apt-get update && apt-get install -y --no-install-recommends \
    chromium \
    fonts-liberation \
    fonts-dejavu-core \
    fonts-freefont-ttf \
    curl \
    ca-certificates \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Create non-root application user (UID 1001)
RUN groupadd -g 1001 appgroup && \
    useradd -u 1001 -g appgroup -m -s /bin/bash appuser

COPY --from=builder /opt/venv /opt/venv
COPY --from=builder /build/worker ./worker/

COPY config/ ./config/
COPY data/sample_sales.csv ./data/sample_sales.csv
COPY domain_contracts/default_economic_contract.json ./domain_contracts/default_economic_contract.json
COPY templates/ ./templates/

# Prepare runtime directories with deterministic ownership for non-root execution
RUN mkdir -p /app/results /app/scratch /app/inbox && \
    chown -R appuser:appgroup /app

USER appuser

EXPOSE 8000

HEALTHCHECK --interval=20s --timeout=5s --start-period=15s --retries=3 \
    CMD curl -f http://localhost:8000/health || exit 1

CMD ["uvicorn", "worker.api:app", "--host", "0.0.0.0", "--port", "8000"]
