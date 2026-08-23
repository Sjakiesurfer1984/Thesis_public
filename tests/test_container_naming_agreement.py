"""Container names must have exactly one source of truth.

WHY THIS TEST EXISTS
--------------------
The August run wrote Tier 2B's artefacts to `thesis-tier2b`, because that is
what `configs/infrastructure/production.yaml` tells the running job. The
provisioner and the download script independently built the name as
`container_prefix + tier + container_suffix`, which gives `thesis-tier5`. So an
empty `thesis-tier5` was provisioned, the job auto-created `thesis-tier2b` and
wrote there, and the downloader would have pulled the empty one, found nothing
for an entire tier of a four-day run, and reported success.

Nothing errored. Nothing logged. The manifest said 755 done. The only symptom
was a container listing with six entries where five were expected.

This is the sibling of `test_edge_table_gate.py`'s check that the local and
azure-test configs carry the same seed election: two files that must agree, so a
test asserts they do rather than a comment asking someone to remember.

THE INVARIANT
-------------
The `buckets:` map in each environment's infrastructure config is the single
source of truth, because it is the map the running job uses to write. Every
tier declared in `deployment.yaml` has exactly one bucket, and no bucket exists
for a tier that is not declared.

The test deliberately does NOT assert that the bucket name equals
`prefix + tier + suffix`. Tier 2B is the integer 5 to the manifest and "Tier 2B"
to a human, and its container is allowed to say so. What is not allowed is two
pieces of code disagreeing about which container that is.
"""
from __future__ import annotations

from pathlib import Path

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
DEPLOYMENT = REPO_ROOT / "configs" / "deployment.yaml"


def _load(path: Path) -> dict:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def _azure_environments() -> list[str]:
    cfg = _load(DEPLOYMENT)
    return [
        name for name, env in cfg["environments"].items()
        if env.get("target") == "azure" and "infra_config" in env
    ]


def _all_environments_with_infra() -> list[str]:
    cfg = _load(DEPLOYMENT)
    return [n for n, e in cfg["environments"].items() if "infra_config" in e]


@pytest.mark.parametrize("environment", _all_environments_with_infra())
def test_every_declared_tier_has_exactly_one_bucket(environment: str):
    """A tier with no bucket writes nowhere and downloads as silently empty."""
    cfg = _load(DEPLOYMENT)
    tiers = {int(t) for t in cfg["tiers"]}
    infra = _load(REPO_ROOT / cfg["environments"][environment]["infra_config"])
    buckets = {int(k) for k in infra["storage"]["buckets"]}

    assert tiers <= buckets, (
        f"{environment}: tiers {sorted(tiers - buckets)} have no bucket. "
        f"Those tiers would write to an auto-created container the download "
        f"step does not know about."
    )
    assert buckets <= tiers, (
        f"{environment}: buckets defined for tiers {sorted(buckets - tiers)} "
        f"which deployment.yaml does not declare. One of the two files is stale."
    )


@pytest.mark.parametrize("environment", _all_environments_with_infra())
def test_bucket_names_are_unique_within_an_environment(environment: str):
    """Two tiers sharing a container would interleave artefacts irrecoverably."""
    cfg = _load(DEPLOYMENT)
    infra = _load(REPO_ROOT / cfg["environments"][environment]["infra_config"])
    names = [str(v) for v in infra["storage"]["buckets"].values()]
    assert len(names) == len(set(names)), (
        f"{environment}: duplicate container names {names}"
    )


@pytest.mark.parametrize("environment", _azure_environments())
def test_download_script_reads_the_buckets_map(environment: str):
    """The downloader must not derive a name from the tier integer.

    This is the specific regression. `containers_for_environment` returning
    `thesis-tier5` for production would mean Tier 2B silently missing from the
    downloaded results.
    """
    import sys
    sys.path.insert(0, str(REPO_ROOT / "scripts" / "helpers"))
    from download_azure_results import containers_for_environment

    cfg = _load(DEPLOYMENT)
    infra = _load(REPO_ROOT / cfg["environments"][environment]["infra_config"])
    expected = {int(k): str(v) for k, v in infra["storage"]["buckets"].items()}

    assert containers_for_environment(environment, REPO_ROOT) == expected


def test_download_script_refuses_an_unknown_environment():
    """Silently falling back to the smoke-test containers, which is what the
    previous implementation did, meant a misconfigured production download
    pulled the wrong data and said nothing."""
    import sys
    sys.path.insert(0, str(REPO_ROOT / "scripts" / "helpers"))
    from download_azure_results import containers_for_environment

    with pytest.raises(KeyError, match="unknown environment"):
        containers_for_environment("does_not_exist", REPO_ROOT)


def test_the_tier5_container_disagreement_is_visible_in_config():
    """Documents the live discrepancy so it cannot be forgotten.

    Production maps tier 5 to a name that is NOT `prefix + 5 + suffix`. That is
    legitimate, Tier 2B is allowed a human-readable container. The test records
    it so that anyone who later "tidies" the map back to a derived name is
    confronted with the fact that the August artefacts do not live there.
    """
    cfg = _load(DEPLOYMENT)
    env = cfg["environments"]["azure_production"]
    infra = _load(REPO_ROOT / env["infra_config"])
    buckets = {int(k): str(v) for k, v in infra["storage"]["buckets"].items()}

    derived = f"{env['container_prefix']}5{env.get('container_suffix', '')}"
    actual = buckets[5]

    if actual == derived:
        pytest.fail(
            "tier 5's container is now the derived name. The August 2026 run "
            "wrote to 'thesis-tier2b'; changing this map without moving those "
            "blobs makes the config point at an empty container."
        )
    assert actual == "thesis-tier2b", (
        f"tier 5 container changed to {actual!r}. The August run's artefacts "
        f"are in 'thesis-tier2b'."
    )


# ---------------------------------------------------------------------------
# Download profiles. A full run is ~42 GB and ~40 GB of that is the research
# archive, so the default must be the light set or a laptop fills up mid-copy.
# ---------------------------------------------------------------------------


def _download_module():
    import sys
    sys.path.insert(0, str(REPO_ROOT / "scripts" / "helpers"))
    import download_azure_results
    return download_azure_results


def test_results_profile_excludes_the_research_archive():
    """attention.npz and memory.npz are ~95% of the bytes and are read by
    nothing in the analysis pipeline. Pulling them by default is what filled
    the disk."""
    d = _download_module()
    results = d.PROFILES["results"]
    assert not d.wanted("tier3/seed0/checkpoint0/walkforward/attention.npz", results)
    assert not d.wanted("tier3/seed0/checkpoint0/walkforward/memory.npz", results)


def test_results_profile_includes_everything_the_analysis_reads():
    """LocalPredictionsRepository needs predictions.npz; the audit needs
    metadata.json for P0.1 and graph.npz for P0.2; metrics.json and
    training_curve.json carry the per-job summary and convergence."""
    d = _download_module()
    results = d.PROFILES["results"]
    for name in ("predictions.npz", "metadata.json", "metrics.json",
                 "training_curve.json", "graph.npz"):
        assert d.wanted(f"tier3/seed0/checkpoint0/walkforward/{name}", results), name


def test_all_profile_filters_nothing():
    d = _download_module()
    assert d.PROFILES["all"] is None
    assert d.wanted("anything/at/all.bin", d.PROFILES["all"])


def test_default_profile_is_the_light_one():
    """A default that fills the disk is a defect, not a preference."""
    import argparse, sys
    sys.path.insert(0, str(REPO_ROOT / "scripts" / "helpers"))
    src = (REPO_ROOT / "scripts" / "helpers" / "download_azure_results.py").read_text(encoding="utf-8")
    assert 'default="results"' in src, "the default profile must not be 'all'"
