FROM python:3.11.15-slim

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
# it gets wiped out.
#
# This also means torch must NOT be added to pyproject.toml. If it were,
# uv sync would install a PyPI torch here and the line below would find it
# already satisfied and skip the cu121 build, shipping a different torch to
# the GPUs with no error anywhere.
#
# Both versions pinned 16 Aug 2026 to what the July image actually shipped,
# so the August run differs from July by the code fixes and nothing else.
# torch 2.5.1+cu121 read from pytorch_version inside a July
# training_checkpoint.pt; torch_geometric 2.8.0.post1 from the July W&B
# requirements.txt. cu121 matches the Standard_NC4as_T4_v3 workers. For a
# CPU run change the index to https://download.pytorch.org/whl/cpu.
# Tier 1's model is a single torch_geometric.nn.GCNConv, so an unpinned PyG
# would move Tier 1's numbers between runs on its own.
RUN uv pip install --system torch==2.5.1 --index-url https://download.pytorch.org/whl/cu121
RUN uv pip install --system torch_geometric==2.8.0.post1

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
