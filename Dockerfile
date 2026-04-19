# NeuroCrypt BKDF Server — Docker image
#
# Build:  docker build -t neurocrypt-bkdf .
# Run:    docker run -p 8000:8000 -v ./outputs:/app/outputs neurocrypt-bkdf
# Docs:   http://localhost:8000/docs

FROM python:3.11-slim

WORKDIR /app

# System dependencies for bchlib compilation
RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc g++ && \
    rm -rf /var/lib/apt/lists/*

# Install Python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir \
    torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu && \
    pip install --no-cache-dir -r requirements.txt && \
    pip install --no-cache-dir fastapi uvicorn python-multipart

# Copy application code
COPY model.py keygen.py server.py ./

# The checkpoint is mounted as a volume or copied in
# Default: expects outputs/neurocrypt_checkpoint.pt
VOLUME /app/outputs

EXPOSE 8000

# Health check
HEALTHCHECK --interval=30s --timeout=5s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')" || exit 1

ENTRYPOINT ["python", "server.py"]
CMD ["--checkpoint", "outputs/neurocrypt_checkpoint.pt", "--port", "8000", "--force-cpu"]
