FROM python:3.15-slim

WORKDIR /app
# Also here: the check below already loads ONNX Runtime (see server.py).
ENV ORT_DISABLE_TELEMETRY=1
COPY requirements.txt .
RUN pip install --no-cache-dir --no-deps -r requirements.txt \
    && python -c "import numpy, onnxruntime, tokenizers" \
    && useradd --system --no-create-home appuser
COPY server.py .
USER appuser

# The model is mounted at /models (see download-model.sh).
CMD ["python", "-B", "server.py"]
