# Latent graph inference in TGNs for financial time series

Training infrastructure for a thesis comparing four graph-construction
strategies (static correlation, rolling correlation, latent attention,
no graph) on a Temporal Graph Network, evaluated on volatility forecasting
across the S&P 500.

## Start here

- [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) — every locked design
  decision: seeds, walk-forward schedule, job grids, compute budget,
  manifest schema, what's actually done versus still open.
- [`docs/diagrams/`](docs/diagrams/) — system architecture, model
  architecture, UML class diagram, data flow, experimental design. Mermaid
  source, renders natively on GitHub.
- [`docs/DEPLOYMENT.md`](docs/DEPLOYMENT.md) — same image, laptop to Azure
  to AWS, the env vars that change and the ones that don't.
- [`SETUP_RECIPE.md`](SETUP_RECIPE.md) — run this locally, from nothing
  installed to five workers clearing a job queue.

## Quickstart

```bash
docker compose -f docker/docker-compose.local.yml up -d postgres minio
docker compose -f docker/docker-compose.local.yml run --rm seeder-tier1
docker compose -f docker/docker-compose.local.yml up worker reaper
```

## Status

Tier 1's model is real and tested (two-layer GCN, static correlation
graph, ~4,700 params, matches the thesis spec). Tiers 2, 3, and 4 are
scaffolded but still route to a stub pending their model code. See
`docs/ARCHITECTURE.md` section 9 for the exact current state.












