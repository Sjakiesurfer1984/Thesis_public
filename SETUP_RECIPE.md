# Setup recipe: running the local kitchen from scratch

This walks through getting `tier3-local-scaffold` running on your own machine,
from "nothing installed" to "5 cooks working through 15 tickets". Follow it
top to bottom the first time.

## 0. Glossary, read this first if any word below is unfamiliar

| word | plain meaning |
|---|---|
| **yaml file** | a plain text settings note, `label: value`, indentation means nesting. nothing clever, just facts written in a shape a computer can read. |
| **Dockerfile** | the recipe card for building one sealed lunchbox (a container image). |
| **image** | the lunchbox itself once built, a frozen, runnable bundle of code and dependencies. |
| **container** | a running instance of an image. one image, run many times, is many containers. |
| **docker-compose.local.yaml** | one settings note listing every lunchbox you want switched on at once, and what each one is for. |
| **uv** | the tool that installs the exact right Python packages while the lunchbox is being built. only ever runs at build time, never afterwards. |
| **pyproject.toml / uv.lock** | the shopping list (toml) and the exact receipt (lock) for what uv installs. baked into the image, invisible after that. |
| **manifest** | the shared rail of job tickets, lives in Postgres. |
| **worker** | one cook, one running container, claims tickets off the rail. |
| **blob storage / MinIO** | the pantry shelf where finished results get saved. MinIO is a local stand-in for the real cloud storage (S3 / Azure Blob), speaks the same language so the code doesn't change later. |

## 1. Install Docker

You need **Docker Desktop** (Mac/Windows) or **Docker Engine + Docker Compose**
(Linux). Get it from docker.com, install it, then confirm it worked:

```bash
docker --version
docker compose version
```

Both commands should print a version number. If either errors, Docker isn't
installed correctly, fix that before continuing, nothing else in this recipe
will work without it.

## 2. Get the project

Unzip `tier3-local-scaffold.zip` wherever you keep code, then move into it:

```bash
cd tier3-local-scaffold
```

Everything below assumes you're standing in this folder.

## 3. Switch on the shared kitchen infrastructure

This starts Postgres (the rail) and MinIO (the pantry shelf). Nothing trains
yet, this just turns the lights on.

```bash
docker compose -f docker/docker-compose.local.yml up -d postgres minio
```

Give it about 10 seconds, then check both are actually healthy:

```bash
docker compose -f docker/docker-compose.local.yml ps
```

You should see `postgres` and `minio` both listed as running.

## 4. Build the lunchbox and put the first tickets on the rail

```bash
docker compose -f docker/docker-compose.local.yml run --rm seeder
```

First time you run this, Docker builds the image, this is the step where
`uv` reads `pyproject.toml` and `uv.lock` and installs everything. It'll take
a minute or two the first time, seconds after that since Docker caches it.

You should see it finish with:

```
seeded 15 new jobs (5 seeds x 3 checkpoints = 15 total for tier 3)
```

## 5. Let the cooks loose

```bash
docker compose -f docker/docker-compose.local.yml up --scale worker=5 worker reaper
```

This starts 5 worker containers (the cooks) and 1 reaper container (the one
that watches for stuck tickets). Watch the terminal, you'll see interleaved
log lines as each worker claims a job, "works" on it for 5 seconds (the stub,
not real training yet), and finishes.

It'll stop on its own once all 15 tickets are done, each worker exits when
the rail is empty.

## 6. Check it actually worked

**Option A, read the logs.** You should see 15 total "completed job" lines
across the 5 workers, no two workers ever logging the same job ID.

**Option B, look in the pantry.** Open `http://localhost:9001` in a browser,
log in with `minioadmin` / `minioadmin`, open the `tier3-local` bucket, you
should see 15 small `.json` files under `metrics/`.

## 7. Prove the crash recovery actually works

While step 5 is running, open a second terminal and kill one worker mid-job:

```bash
docker ps   # find a worker container ID
docker kill -s SIGKILL <container_id>
```

Within 20 seconds (the local `stale_timeout_seconds`), the reaper should log
`requeued 1 stale job(s)`, and a different worker should pick that ticket
back up. If you see that happen, the non-negotiable resumability requirement
is proven, on your own machine, for free.

## 8. Clean up between runs

```bash
docker compose -f docker/docker-compose.local.yml down -v
```

The `-v` also wipes the Postgres and MinIO data, so the next run starts from
a genuinely empty rail and pantry. Skip `-v` if you want to inspect what's
left over first.

## What's next

Everything above runs a **stub**, `src/models/tier3/train_unit.py` just
sleeps and writes fake numbers. Once you've run this enough times to trust
the plumbing, the next step is replacing that stub with the real Tier 3
training call, walk-forward retraining, the attention block, the GRU memory.
Nothing in this recipe changes when that happens, same commands, same yaml
file, same rail.












