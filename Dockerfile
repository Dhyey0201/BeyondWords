FROM python:3.12-slim
WORKDIR /app
ARG BEYONDWORDS_INSTALL_ML=false
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 BEYONDWORDS_WEB_DIR=/app/web BEYONDWORDS_ARTIFACT_DIR=/app/artifacts
RUN apt-get update && apt-get install -y --no-install-recommends libsndfile1 && rm -rf /var/lib/apt/lists/*
COPY pyproject.toml README.md ./
COPY src ./src
COPY web ./web
RUN if [ "$BEYONDWORDS_INSTALL_ML" = "true" ]; then \
        pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu 'torch>=2.6' && \
        pip install --no-cache-dir '.[ml]'; \
    else \
        pip install --no-cache-dir .; \
    fi && useradd --uid 10001 --create-home appuser && mkdir -p /app/artifacts && chown -R appuser:appuser /app
USER appuser
EXPOSE 8000
CMD ["beyondwords", "--host", "0.0.0.0", "--port", "8000"]
