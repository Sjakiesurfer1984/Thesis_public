FROM python:3.11-slim

COPY --from=ghcr.io/astral-sh/uv:0.11.7 /uv /usr/local/bin/uv

ENV UV_PROJECT_ENVIRONMENT=/usr/local
COPY pyproject.toml uv.lock /app/
WORKDIR /app
RUN uv sync --frozen --no-dev

RUN uv pip install --system torch --index-url https://download.pytorch.org/whl/cpu
RUN uv pip install --system torch_geometric

COPY src/ /app/src/
COPY scripts/ /app/scripts/
COPY configs/ /app/configs/

# Bake the git commit SHA into the image at build time so artifact
# metadata.json can record the exact code version even though the .git
# directory is not included in the image. Build with:
#   docker build --build-arg GIT_HASH=$(git rev-parse HEAD) ...
# The provisioning scripts pass this automatically.
ARG GIT_HASH=unknown
ENV DOCKER_GIT_HASH=${GIT_HASH}

ENV PYTHONPATH=/app
