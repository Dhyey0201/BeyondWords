FROM python:3.12-slim

RUN useradd -m -u 1000 appuser
RUN apt-get update && apt-get install -y --no-install-recommends libsndfile1 && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY pyproject.toml README.md LICENSE ./
COPY src ./src
COPY web ./web
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu 'torch==2.15.0+cpu' \
    && pip install --no-cache-dir '.[ml]' 'scikit-learn==1.9.1' 'numpy==2.5.5' 'transformers==4.57.6'
COPY --chown=appuser:appuser artifacts/intensity.joblib ./artifacts/intensity.joblib
USER appuser
ENV HF_HOME=/home/appuser/.cache/huggingface \
    BEYONDWORDS_ARTIFACT_DIR=/app/artifacts \
    BEYONDWORDS_CONCURRENT_ANALYSES=2 \
    FORWARDED_ALLOW_IPS=* \
    OMP_NUM_THREADS=2 \
    PYTHONUNBUFFERED=1
RUN HF_HUB_DISABLE_XET=1 python -c 'from huggingface_hub import snapshot_download; snapshot_download("microsoft/wavlm-base-plus", revision="4c66d4806a428f2e922ccfa1a962776e232d487b", allow_patterns=["config.json", "preprocessor_config.json", "pytorch_model.bin"])'
ENV HF_HUB_OFFLINE=1
EXPOSE 7860
CMD ["beyondwords", "--host", "0.0.0.0", "--port", "7860"]
