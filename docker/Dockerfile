FROM python:3.11-slim

COPY --from=ghcr.io/astral-sh/uv:0.11.7 /uv /usr/local/bin/uv

# Install the pyproject.toml-managed dependencies first. --frozen refuses to
# install if uv.lock is out of date with pyproject.toml, rather than silently
# re-resolving. UV_PROJECT_ENVIRONMENT=/usr/local puts everything into the
# system python, no venv needed inside a container.
ENV UV_PROJECT_ENVIRONMENT=/usr/local
COPY pyproject.toml uv.lock /app/
WORKDIR /app
RUN uv sync --frozen --no-dev

# torch and PyG AFTER uv sync, not before. uv sync manages the environment
# and removes packages not in pyproject.toml, so anything installed before
# it gets wiped out. CPU build by default; for a GPU run change the
# --index-url to https://download.pytorch.org/whl/cu121. Nothing else in
# this Dockerfile or the application code needs to change.
RUN uv pip install --system torch --index-url https://download.pytorch.org/whl/cu121
RUN uv pip install --system torch_geometric

COPY src/ /app/src/
COPY scripts/ /app/scripts/
COPY configs/ /app/configs/
COPY data/ /app/data/

# Bake the git commit SHA into the image at build time so artifact
# metadata.json can record the exact code version even though the .git
# directory is not included in the image. The provisioning scripts pass
# this automatically via --build-arg GIT_HASH=$(git rev-parse HEAD).
ARG GIT_HASH=unknown
ENV DOCKER_GIT_HASH=${GIT_HASH}

ENV PYTHONPATH=/app
