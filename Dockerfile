FROM python:3.11-slim

WORKDIR /app

# Python buffers stdout when it's not attached to a TTY (true for any container),
# so without this, print()/logging output sits invisible in a buffer until it fills —
# making a slow-but-healthy startup look like it produced no logs at all.
ENV PYTHONUNBUFFERED=1

RUN apt-get update && \
    apt-get install -y \
    curl \
    git \
    && rm -rf /var/lib/apt/lists/*

# A connection that sends no data for 30 s is retried (10 times), instead of waiting 100 s per
# attempt: a stalled download used to sit silently for many minutes (Jenkins build #8).
ENV PIP_DEFAULT_TIMEOUT=30

# The `--mount=type=cache` lines keep pip's download cache in BuildKit's own cache, NOT in the
# image. A retried or re-run install (after a stall, or after any requirements change) reuses
# already-downloaded packages instead of starting from zero. Needs BuildKit (the default for
# `docker compose build`).

# sentence-transformers pulls in torch>=1.11.0 unconstrained, which resolves to the
# default PyPI wheel bundling CUDA/cuDNN (over 1GB) even though this app only runs a
# small embedding model on CPU. Installing the CPU-only build first satisfies that
# constraint before requirements.txt is processed, so pip never reaches for the GPU
# build — this is the largest single win for build time and image size.
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install --retries 10 --timeout 30 --quiet \
    torch==2.2.2 --index-url https://download.pytorch.org/whl/cpu

COPY requirements.txt constraints.txt ./

# --quiet: this step's per-package download/collect log was the single biggest
# contributor to build logs too large to paste/diff in full — the install itself is
# unaffected, this only trims progress-bar noise.
# -c constraints.txt pins every transitive dependency to the known-good versions (see that file).
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install --retries 10 --timeout 30 --quiet -r requirements.txt -c constraints.txt

COPY . .

EXPOSE 8000

CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]