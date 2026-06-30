FROM python:3.11-slim

COPY --from=ghcr.io/astral-sh/uv:0.11.7 /uv /usr/local/bin/uv

# Install the pyproject.toml-managed dependencies first (psycopg2, boto3, PyYAML,
# pandas, numpy). --frozen refuses to install if uv.lock is out of date with
# pyproject.toml, rather than silently re-resolving. UV_PROJECT_ENVIRONMENT=/usr/local
# means everything goes into the system python, no venv needed inside a container.
ENV UV_PROJECT_ENVIRONMENT=/usr/local
COPY pyproject.toml uv.lock /app/
WORKDIR /app
RUN uv sync --frozen --no-dev

# Install torch and PyG AFTER uv sync, not before. uv sync manages the
# environment and removes packages not in pyproject.toml, so anything
# installed before it gets wiped out. These two go last because they are
# not in pyproject.toml (torch has its own platform-specific index URL that
# uv's lockfile does not handle cleanly).
#
# CPU build by default, matches local testing on a machine with no GPU.
# For a cloud run with GPUs, change the --index-url to the cuda build:
#   https://download.pytorch.org/whl/cu121
# Nothing else in this Dockerfile or in the application code needs to change.
RUN uv pip install --system torch --index-url https://download.pytorch.org/whl/cpu
RUN uv pip install --system torch_geometric

COPY src/ /app/src/
COPY scripts/ /app/scripts/
COPY configs/ /app/configs/

ENV PYTHONPATH=/app
