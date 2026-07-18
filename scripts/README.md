# scripts/ layout

Two kinds of script live here, split by folder.

## scripts/  (deployment core -- part of running the experiment)
These are load-bearing. The deploy flow and the container depend on them by
exact path; do not move them without updating the references noted below.

- `deploy.ps1`         OUTER entry point you type. Reads configs/deployment.yaml,
                       provisions Azure, builds+pushes the image, starts the VMs.
                       Sources every file in scripts/provision/.
- `run_experiment.py`  INNER entry point. The container's command. Seeds the job
                       grids and runs the worker. Path is hardcoded in
                       docker/docker-compose.local.yml, provision/common.ps1,
                       provision/vm.ps1 -- moving it breaks all three.
- `provision/`         One file per Azure resource (registry, database, storage,
                       vm) plus common.ps1/deployment.ps1. deploy.ps1 sources these.
- `setup.ps1` / `setup.bat`  One-time machine bootstrap (git, execution policy,
                       .env.azure, az login). Not part of a run.
- `azure_teardown.ps1` Stop/delete Azure compute to end billing.

## scripts/helpers/  (post-run tooling -- used by hand after a run)
Not part of deployment. Safe to run, move, or ignore independently.

- `download_azure_results.py`  Pull blob artifacts to ./azure_results.
- `dump_azure_db.py`           Dump the Azure Postgres DB (adds firewall rule).
- `restore_local_db.py`        Restore that dump into local Postgres.
- `verify_db.py`               Assert the DB save-contract (9 checks).
- `verify_artifacts.py`        Assert the blob artifacts are complete + non-zero.
- `compare_runs.py` / `validate_results.py`  Analysis helpers.
- `sync_update.ps1`            Git convenience.

Rule of thumb: if it runs during deploy or inside the container, it is in
scripts/. If you run it yourself after the experiment, it is in scripts/helpers/.
