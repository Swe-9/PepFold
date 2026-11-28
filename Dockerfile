# PepFold web server for Hugging Face Spaces (Docker SDK, free CPU tier: 2 vCPU, 16 GB RAM).
#   docker build -t minifold . && docker run -p 7860:7860 minifold
FROM python:3.11-slim

RUN apt-get update && apt-get install -y --no-install-recommends git && rm -rf /var/lib/apt/lists/*

# Spaces run the container as uid 1000.
RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user PATH=/home/user/.local/bin:$PATH PYTHONUNBUFFERED=1 \
    MINIFOLD_EMBEDDED=1 OMP_NUM_THREADS=2
WORKDIR /home/user/app

# CPU-only PyTorch keeps the image ~2 GB smaller than the default CUDA build.
COPY --chown=user requirements.txt .
RUN pip install --no-cache-dir --user --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt

# Bake the ESM-2 650M weights (~2.5 GB) into the image so the first job does not wait for the download.
RUN python -c "import esm; esm.pretrained.esm2_t33_650M_UR50D()"

COPY --chown=user . .
EXPOSE 7860
CMD ["python", "web/server.py", "--host", "0.0.0.0", "--port", "7860"]
