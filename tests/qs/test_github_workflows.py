"""The workflow YAML: the issue-triage keyword table, and the harness's checks in CI.

The tests of the project's gate jobs (``--ci <job>``, the shard matrix) are
the project's: ``tests/test_quality_gate.py`` (QS-580).
"""

from __future__ import annotations

import re

import pytest
import yaml

from tests.qs._paths import PROJECT_ROOT

pytestmark = pytest.mark.project_check

WORKFLOWS = PROJECT_ROOT / ".github" / "workflows"
# The harness's entry point: the Lane Check job's two checks, and the release's full run (QS-580).
_VERIFY = "python scripts/qs/verify.py"


def _load(name: str) -> dict:
    return yaml.safe_load((WORKFLOWS / name).read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# issue-triage.yml — the D6 per-keyword table (#293)
# ---------------------------------------------------------------------------


@pytest.fixture(name="triage_script")
def triage_script_fixture() -> str:
    doc = _load("issue-triage.yml")
    return doc["jobs"]["triage"]["steps"][0]["with"]["script"]


@pytest.mark.parametrize(
    ("label", "patterns"),
    [
        ("area:solver", [r"/\bsolver\b/", r"/\bconstraints?\b/"]),
        ("area:charger", [r"/\bchargers?\b/", r"/\bocpp\b/", r"/\bwallbox\b/"]),
        ("area:car", [r"/\bcars?\b/", r"/\bvehicles?\b/", r"/\bev\b/"]),
        ("area:battery", [r"/\bbatter(y|ies)\b/", r"/\bstorage\b/"]),
        ("area:person", [r"/\bpersons?\b/", r"/\bpresence\b/"]),
        ("area:ui", [r"/\bdashboards?\b/", r"/\bui\b/"]),
        # Review-fix #04: separator handling must be symmetric across both
        # config phrases — `config-entry` / `config_entry` used to miss.
        ("area:config", [r"/\bconfig[ _-]?flow\b/", r"/\bconfig[ _-]?entr(y|ies)\b/"]),
        (
            "area:dev-pipeline",
            [r"/\b(harness|pipeline|agents?|workflow|worktree|quality gate|lanes?|launcher|testmon)\b/"],
        ),
    ],
)
def test_triage_implements_the_d6_table(triage_script: str, label: str, patterns: list[str]) -> None:
    assert f"'{label}'" in triage_script
    for pattern in patterns:
        assert pattern in triage_script, f"{label} must match via {pattern}"


def test_triage_has_no_naive_substring_matching(triage_script: str) -> None:
    """The #293 bug class: `includes('ev')` fired on "dev", `includes('ui')`
    on "quiet", `includes('config')`/`includes('setup')` on every factory
    issue. Substring matching is banned wholesale."""
    assert ".includes(" not in triage_script


# ---------------------------------------------------------------------------
# pr-quality.yml — the lane-check job (B1, reviews CR-3 + N-1)
# ---------------------------------------------------------------------------


def test_lane_check_job_spec() -> None:
    doc = _load("pr-quality.yml")
    job = doc["jobs"]["lane-check"]
    # Own least-privilege permissions block; the OTHER jobs stay
    # `contents: read`-only — this one needs the labels.
    assert job["permissions"] == {"contents": "read", "issues": "read"}

    checkout = job["steps"][0]
    assert "actions/checkout" in checkout["uses"]
    # The change set is origin/main...HEAD — must reach the merge base.
    assert checkout["with"]["fetch-depth"] == 0

    # Review-fix #01 must-fix: the job must pin the SAME interpreter as
    # every other job — ubuntu-latest's system Python is 3.12 and the
    # harness's scripts use 3.14-only syntax, so without this step the
    # fail-closed job blocks every PR with a SyntaxError.
    setup_python = next(s for s in job["steps"] if "setup-python" in s.get("uses", ""))
    assert setup_python["with"]["python-version"] == "3.14"

    run_step = next(s for s in job["steps"] if "run" in s)
    # `gh` reads GH_TOKEN; preinstalled on ubuntu-latest, no install step.
    assert run_step["env"]["GH_TOKEN"] == "${{ github.token }}"
    assert run_step["run"].startswith(f"{_VERIFY} --lane-check")
    # Detached-HEAD fallback (review N-1): a pull_request checkout has an
    # empty `git branch --show-current`; GITHUB_HEAD_REF is the PR's
    # source branch on every pull_request event. Review-fix #01 must-fix:
    # `head_ref` is attacker-controlled on fork PRs and Actions expands
    # `${{ }}` BEFORE the shell sees the line — script injection. It must
    # reach the shell through an env var, never direct interpolation.
    assert run_step["env"]["HEAD_REF"] == "${{ github.head_ref }}"
    assert '--branch "$HEAD_REF"' in run_step["run"]
    assert "${{" not in run_step["run"]


def test_other_pr_quality_jobs_keep_read_only_tokens() -> None:
    """The lane check must not have been grafted onto an existing job."""
    doc = _load("pr-quality.yml")
    for name, job in doc["jobs"].items():
        if name == "lane-check":
            continue
        assert "issues" not in job.get("permissions", {}), f"job {name} must not hold an issues-scoped token"
        assert "--lane-check" not in str(job)


def test_doc_drift_runs_in_the_job_that_has_the_full_history() -> None:
    job = _load("pr-quality.yml")["jobs"]["lane-check"]
    step = next(s for s in job["steps"] if "--doc-drift" in s.get("run", ""))
    assert step["run"].startswith(f"{_VERIFY} --doc-drift")
    # The task branch reaches the shell through an env var, like the lane check's.
    assert step["env"]["HEAD_REF"] == "${{ github.head_ref }}"
    assert '--branch "$HEAD_REF"' in step["run"]
    assert "${{" not in step["run"]
    # The checker needs PyYAML, installed after the step that holds the token.
    names = [s.get("name", "") for s in job["steps"]]
    assert names.index("Lane check") < names.index("Install PyYAML") < names.index("Doc drift")
    assert "GH_TOKEN" not in step.get("env", {})
    checkout = job["steps"][0]
    assert checkout["with"]["persist-credentials"] is False


# ---------------------------------------------------------------------------
# The release runs the project's full run through the contract
# ---------------------------------------------------------------------------


def _runs(job: dict) -> list[str]:
    return [step["run"] for step in job["steps"] if "run" in step]


def test_the_release_runs_the_full_run_of_the_contract() -> None:
    job = _load("release.yml")["jobs"]["quality-gate"]
    assert f"{_VERIFY} --full" in [run.strip() for run in _runs(job)]


def test_shard_artifacts_reach_the_aggregate_job() -> None:
    """What a shard writes at the repo root is uploaded; the aggregate job reads where it is downloaded."""
    jobs = _load("pr-quality.yml")["jobs"]
    upload = next(s for s in jobs["test-shard"]["steps"] if "upload-artifact" in s.get("uses", ""))
    for pattern in (".coverage.shard-", "junit-shard-", "total-collected.txt"):
        assert pattern in upload["with"]["path"]
    assert upload["with"]["include-hidden-files"] is True
    download = next(s for s in jobs["test"]["steps"] if "download-artifact" in s.get("uses", ""))
    aggregate = next(run for run in _runs(jobs["test"]) if "--ci aggregate" in run)
    assert f"--artifacts {download['with']['path']}" in aggregate


def test_required_check_cannot_be_skipped() -> None:
    """`Tests (100% Coverage)` is the required status check on `main`.

    Renaming it blocks every PR. A skipped required check counts as passing,
    so the job must run when a shard fails (`!cancelled()`, not `always()`,
    which would turn a cancelled run red) and then fail on the shards' result.
    """
    job = _load("pr-quality.yml")["jobs"]["test"]
    assert job["name"] == "Tests (100% Coverage)"
    condition = str(job["if"])
    assert "!cancelled()" in condition
    assert "always()" not in condition
    assert any("needs.test-shard.result" in str(step.get("if", "")) for step in job["steps"])
    # QS-547 D5: the harness job blocks through the required check; skipped, cancelled and failure all fail.
    assert "harness" in job["needs"]
    assert any(str(step.get("if", "")) == "needs.harness.result != 'success'" for step in job["steps"])


def test_the_harness_job_always_runs() -> None:
    """QS-547 D5, AC-3: no path filter, no condition, the same setup as the shards."""
    workflow = _load("pr-quality.yml")
    job = workflow["jobs"]["harness"]
    assert job["name"] == "Harness tests"
    assert "if" not in job
    trigger = workflow.get("on", workflow.get(True))
    assert not {"paths", "paths-ignore"} & set(trigger["pull_request"])
    assert job["timeout-minutes"] == workflow["jobs"]["test-shard"]["timeout-minutes"]
    install = [run for run in _runs(job) if "pip install" in run]
    assert install == [run for run in _runs(workflow["jobs"]["test-shard"]) if "pip install" in run]


def test_coverage_pin_matches_requirements() -> None:
    """The shards' data is written and read by the same coverage version."""
    pins = {
        m.group(1)
        for run in _runs(_load("pr-quality.yml")["jobs"]["test"])
        for m in re.finditer(r"coverage==([\d.]+)", run)
    }
    required = re.search(r"^coverage==([\d.]+)", (PROJECT_ROOT / "requirements_test.txt").read_text(), re.MULTILINE)
    assert required
    assert pins == {required.group(1)}


@pytest.mark.parametrize("job_name", ["test-shard", "harness", "test"])
def test_jobs_that_install_packages_drop_their_credentials(job_name: str) -> None:
    job = _load("pr-quality.yml")["jobs"][job_name]
    assert job["permissions"] == {"contents": "read"}
    checkouts = [step for step in job["steps"] if "actions/checkout" in str(step.get("uses", ""))]
    assert checkouts
    for step in checkouts:
        assert step["with"]["persist-credentials"] is False


def test_the_pr_checks_run_on_prs_to_every_branch() -> None:
    """QS-540 AC-9: no ``branches`` filter, the event types kept."""
    trigger = _load("pr-quality.yml")[True]["pull_request"]  # YAML 1.1 reads the key `on` as true
    assert trigger == {"types": ["opened", "synchronize", "reopened"]}
