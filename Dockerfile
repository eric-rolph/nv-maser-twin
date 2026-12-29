# Inference server image: CPU only, non-root, able to run with a read-only
# root file system.
#
#   docker build -t nv-maser-twin .
#   NV_MASER_API_KEY=<secret> docker compose up
#
# The CI workflow builds this image, starts it through docker compose and
# probes /health and /shim.

# ── Stage 1: build a virtual environment ─────────────────────────────────────
FROM python:3.13-slim AS builder

ENV PIP_NO_CACHE_DIR=1
ENV PIP_DISABLE_PIP_VERSION_CHECK=1

RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

# CPU-only torch, installed first and from the PyTorch CPU index. Left to the
# package's own dependency resolution, pip takes the default Linux wheel and
# with it about 2.6 GB of CUDA libraries that this 2-CPU service never loads.
RUN pip install --index-url https://download.pytorch.org/whl/cpu torch

# A regular (not editable) install, so that nothing in the runtime stage
# points back into this one. The package metadata reads README.md and LICENSE.
WORKDIR /build
COPY pyproject.toml README.md LICENSE ./
COPY src/ src/
RUN pip install ".[api]"

# ── Stage 2: runtime ─────────────────────────────────────────────────────────
FROM python:3.13-slim AS runtime

# Run as non-root user
RUN groupadd --gid 1000 appuser && \
    useradd --uid 1000 --gid appuser --create-home appuser

COPY --from=builder /opt/venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"
ENV PYTHONUNBUFFERED=1
# docker-compose.yml mounts the root file system read-only, with a tmpfs on
# /tmp. Importing sigpy makes numba cache compiled functions, and numba raises
# if it finds no writable directory for that cache; matplotlib wants a config
# directory. Both are sent to /tmp.
ENV NUMBA_CACHE_DIR=/tmp/numba
ENV MPLCONFIGDIR=/tmp/matplotlib

# The server serves checkpoints/best.pt below its working directory.
WORKDIR /app
RUN mkdir -p /app/checkpoints && chown -R appuser:appuser /app
USER appuser

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"
CMD ["uvicorn", "nv_maser.api.server:app", "--host", "0.0.0.0", "--port", "8000"]
