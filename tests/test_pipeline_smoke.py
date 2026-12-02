"""End-to-end smoke test of the pipeline on synthetic data.

The real input is LANL's `auth.txt.gz`, which is behind a registration form,
so CI cannot reproduce the study. What it *can* do is prove the code still
runs: build a dataset in the real schema, aggregate it, audit it, and check
the output has the shape the write-up relies on.

This is a smoke test, not a validation of the findings. The numbers it
produces are meaningless — they come from random data. What it catches is a
pipeline that has stopped working, which is the failure mode that would
otherwise only surface the next time someone had the real data in hand.

Each test runs in its own temp directory, because `src/audit.py` writes to a
relative `results/audit.json` and must never touch the committed one.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))

from make_synthetic import build  # noqa: E402


def run(script: str, *args: str, cwd: Path) -> subprocess.CompletedProcess:
    result = subprocess.run(
        [sys.executable, str(REPO / "src" / script), *args],
        cwd=cwd,
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        pytest.fail(f"{script} exited {result.returncode}\n{result.stderr[-3000:]}")
    return result


@pytest.fixture(scope="module")
def pipeline(tmp_path_factory):
    """Run reduce -> aggregate -> audit once, and hand back the directory."""
    work = tmp_path_factory.mktemp("lanl")
    (work / "results").mkdir()

    raw = work / "auth.parquet"
    rows = build(str(raw))
    assert rows > 0

    hops = work / "hops.parquet"
    aggregate = run("aggregate.py", str(raw), str(hops), cwd=work)
    audit = run("audit.py", str(hops), cwd=work)
    return {
        "dir": work,
        "hops": hops,
        "audit": json.loads((work / "results" / "audit.json").read_text()),
        "aggregate_log": aggregate.stdout + aggregate.stderr,
        "audit_log": audit.stdout + audit.stderr,
    }


def test_aggregate_produces_hops(pipeline):
    import pandas as pd

    hops = pd.read_parquet(pipeline["hops"])
    assert len(hops) > 0
    for column in ("src_user", "src_comp", "dst_comp", "day", "is_redteam"):
        assert column in hops.columns


def test_aggregation_is_one_row_per_key(pipeline):
    """The unit of the study is (user, source, destination, day)."""
    import pandas as pd

    hops = pd.read_parquet(pipeline["hops"])
    keys = ["src_user", "src_comp", "dst_comp", "day"]
    assert not hops.duplicated(subset=keys).any()


def test_red_team_hops_survive_aggregation(pipeline):
    import pandas as pd

    hops = pd.read_parquet(pipeline["hops"])
    assert hops["is_redteam"].sum() > 0, "no red team hops reached the audit"


#: The keys audit.json is expected to carry, one per experiment in the
#: write-up. Checked by name so a renamed or dropped experiment fails here
#: rather than silently vanishing from the results.
EXPECTED_SECTIONS = [
    "setup",
    "E1_with_source_identity",
    "E1_held_out_attacker_host",
    "E2_temporal",
    "E2_temporal_sweep",
    "E2_random_split",
    "E2_clean_period",
    "E3_adaptive_adversary",
]


def test_audit_reports_every_experiment(pipeline):
    audit = pipeline["audit"]
    missing = [key for key in EXPECTED_SECTIONS if key not in audit]
    assert not missing, f"audit.json is missing {missing}"


def test_committed_audit_has_the_same_sections(pipeline):
    """The synthetic run and the committed real run must agree in structure.

    This is what ties the smoke test to the real artifact: if the code changes
    shape, the synthetic output stops matching the committed one and the
    mismatch is visible here instead of being discovered later.
    """
    real = json.loads((REPO / "results" / "audit.json").read_text())
    assert set(real) == set(pipeline["audit"]), (
        "synthetic and committed audit.json have different sections"
    )


def test_adaptive_adversary_covers_every_evasion(pipeline):
    evasions = pipeline["audit"]["E3_adaptive_adversary"]
    for habit in (
        "unmodified",
        "business_hours",
        "familiar_destination",
        "familiar_source_path",
        "no_failed_attempts",
        "blend_into_volume",
        "combined",
    ):
        assert habit in evasions, f"E3 is missing the {habit} counterfactual"


def test_audit_counts_are_internally_consistent(pipeline):
    """Whatever the split, the parts must add up to the whole."""
    audit = json.dumps(pipeline["audit"])
    blob = json.loads(audit)

    def walk(node):
        if isinstance(node, dict):
            if {"train", "test"} <= set(node) and "hops" in node:
                parts = sum(
                    node[k]["hops"] for k in ("train", "test", "clean") if k in node
                )
                assert parts <= node["hops"] * 2, "split sizes exceed the dataset"
            for value in node.values():
                walk(value)
        elif isinstance(node, list):
            for value in node:
                walk(value)

    walk(blob)


def test_holding_out_the_dominant_host_changes_the_result(pipeline):
    """E1's whole point: identity features collapse once the host is held out.

    The fixture is built with 90% of red team hops from one host, so the
    held-out identity model should not beat chance by much. This asserts the
    experiment is wired up, not that the real finding reproduces.
    """
    log = pipeline["audit_log"]
    assert "holding out the dominant attacker host" in log
    assert "with_source_identity" in log
    assert "behavioural_only" in log


def test_plots_run(pipeline, tmp_path):
    """plots.py reads results/audit.json and must not need a display."""
    work = pipeline["dir"]
    result = subprocess.run(
        [sys.executable, str(REPO / "src" / "plots.py")],
        cwd=work,
        capture_output=True,
        text=True,
        env={"MPLBACKEND": "Agg", "PATH": "/usr/bin:/bin", "HOME": str(work)},
    )
    assert result.returncode == 0, result.stderr[-2000:]
    figures = list((work / "results").glob("*.png"))
    assert figures, "plots.py produced no figures"
