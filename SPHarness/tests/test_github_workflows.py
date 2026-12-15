"""The workflow YAML: the issue-triage keyword table, and the harness's workflow, ``sph-harness.yml``.

The project's workflow, ``pr-quality.yml``, is tested by the project:
``tests/test_quality_gate.py`` (QS-580, QS-582 D9).
"""

from __future__ import annotations

import pytest
import yaml

from SPHarness.tests._paths import PROJECT_ROOT

pytestmark = pytest.mark.project_check

WORKFLOWS = PROJECT_ROOT / ".github" / "workflows"
# The harness's entry point: every check of `sph-harness.yml`, and the release's full run (QS-580, QS-582).
_VERIFY = "python SPHarness/scripts/verify.py"
# QS-589 D7: the one way to build the harness's environment, `.sph/venv`, on CI as on a developer's machine.
_SETUP = "python SPHarness/scripts/harness_env.py --setup"
# QS-582 D4, QS-589 AC-8: what a line of a `run:` of `sph-harness.yml` may be — the harness's setup, or its entry point;
# no other install.
_HARNESS_RUN_STARTS = (_SETUP, _VERIFY)
# QS-589 D4: the harness's minimum Python, written once.
_VERSION_FILE = "SPHarness/scripts/.python-version"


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
# sph-harness.yml — the harness's checks: the lane check, doc drift, the harness tests (QS-582)
# ---------------------------------------------------------------------------


def _runs(job: dict) -> list[str]:
    return [step["run"] for step in job["steps"] if "run" in step]


@pytest.fixture(name="harness")
def harness_fixture() -> dict:
    return _load("sph-harness.yml")


def test_the_harness_workflow_has_its_two_jobs(harness: dict) -> None:
    """QS-582 D2: the job names GitHub shows as checks are the ones they had in `pr-quality.yml`."""
    assert {name: job["name"] for name, job in harness["jobs"].items()} == {
        "lane-check": "Lane Check",
        "harness": "Harness tests",
    }


def test_the_harness_checks_run_on_prs_to_every_branch(harness: dict) -> None:
    """No ``branches`` and no path filter: a skipped check would read as passing."""
    assert harness[True] == {"pull_request": {"types": ["opened", "synchronize", "reopened"]}}  # YAML 1.1: `on` is true


def test_every_run_is_the_setup_or_the_harness_entry_point(harness: dict) -> None:
    """QS-582 D4: the harness's workflow calls no script of the project's; QS-589: and installs nothing else."""
    lines = [
        f"{name}: {line.strip()}"
        for name, job in harness["jobs"].items()
        for run in _runs(job)
        for line in run.splitlines()
        if line.strip() and not line.strip().startswith(_HARNESS_RUN_STARTS)
    ]
    assert not lines, "\n".join(lines)


def test_lane_check_job_spec(harness: dict) -> None:
    job = harness["jobs"]["lane-check"]
    # Own least-privilege permissions block; the OTHER jobs stay
    # `contents: read`-only — this one needs the labels.
    assert job["permissions"] == {"contents": "read", "issues": "read"}

    checkout = job["steps"][0]
    assert "actions/checkout" in checkout["uses"]
    # The change set is origin/main...HEAD — must reach the merge base.
    assert checkout["with"]["fetch-depth"] == 0

    # Review-fix #01 must-fix: ubuntu-latest's system Python is older than the
    # harness's and its scripts use newer syntax, so without this step the
    # fail-closed job blocks every PR with a SyntaxError. QS-589 D4: the
    # version is the harness's own file.
    setup_python = next(s for s in job["steps"] if "setup-python" in s.get("uses", ""))
    assert setup_python["with"] == {"python-version-file": _VERSION_FILE}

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


def test_only_the_lane_check_job_holds_an_issues_token(harness: dict) -> None:
    """The lane check must not have been grafted onto another job."""
    for name, job in harness["jobs"].items():
        if name == "lane-check":
            continue
        assert "issues" not in job.get("permissions", {}), f"job {name} must not hold an issues-scoped token"
        assert "--lane-check" not in str(job)


def test_doc_drift_runs_in_the_job_that_has_the_full_history(harness: dict) -> None:
    job = harness["jobs"]["lane-check"]
    step = next(s for s in job["steps"] if "--doc-drift" in s.get("run", ""))
    assert step["run"].startswith(f"{_VERIFY} --doc-drift")
    # The task branch reaches the shell through an env var, like the lane check's.
    assert step["env"]["HEAD_REF"] == "${{ github.head_ref }}"
    assert '--branch "$HEAD_REF"' in step["run"]
    assert "${{" not in step["run"]
    # QS-589 AC-8: the checker needs PyYAML, from the harness's environment, built after the step that holds the
    # token; it runs even when the lane check failed, as doc drift does.
    names = [s.get("name", "") for s in job["steps"]]
    assert names.index("Lane check") < names.index("Set up the harness's environment") < names.index("Doc drift")
    setup = job["steps"][names.index("Set up the harness's environment")]
    assert setup["run"].strip() == _SETUP
    assert setup["if"] == "${{ !cancelled() }}"
    assert "env" not in setup
    assert "GH_TOKEN" not in step.get("env", {})
    checkout = job["steps"][0]
    assert checkout["with"]["persist-credentials"] is False


def test_the_harness_tests_job_always_runs(harness: dict) -> None:
    """QS-547 D5, QS-582: no condition, a time limit, the last step the harness's own run of its tests."""
    job = harness["jobs"]["harness"]
    assert "if" not in job
    assert job["timeout-minutes"] == 20
    assert [run.strip() for run in _runs(job)][-1] == f"{_VERIFY} --harness-tests"


def test_the_harness_tests_job_builds_the_harness_environment_only(harness: dict) -> None:
    """QS-589 AC-8: the harness's Python and environment; none of the project's requirements."""
    job = harness["jobs"]["harness"]
    setup_python = next(s for s in job["steps"] if "setup-python" in s.get("uses", ""))
    assert setup_python["with"] == {
        "python-version-file": _VERSION_FILE,
        "cache": "pip",
        "cache-dependency-path": "SPHarness/scripts/requirements.txt",
    }
    assert [run.strip() for run in _runs(job)] == [_SETUP, f"{_VERIFY} --harness-tests"]


def test_the_harness_tests_job_drops_its_credentials(harness: dict) -> None:
    """It `pip install`s third-party packages: a read-only token, none left in the git credential store."""
    job = harness["jobs"]["harness"]
    assert job["permissions"] == {"contents": "read"}
    checkouts = [step for step in job["steps"] if "actions/checkout" in str(step.get("uses", ""))]
    assert checkouts
    for step in checkouts:
        assert step["with"]["persist-credentials"] is False


# ---------------------------------------------------------------------------
# The release runs the project's full run through the contract
# ---------------------------------------------------------------------------


def test_the_release_runs_the_full_run_of_the_contract() -> None:
    job = _load("release.yml")["jobs"]["quality-gate"]
    assert f"{_VERIFY} --full" in [run.strip() for run in _runs(job)]


def test_the_release_builds_the_harness_environment_before_the_full_run() -> None:
    """QS-589 AC-8: the full run's ``harness`` check calls ``verify.py --harness-tests``, on ``.sph/venv``."""
    runs = [run.strip() for run in _runs(_load("release.yml")["jobs"]["quality-gate"])]
    assert runs.index(_SETUP) < runs.index(f"{_VERIFY} --full")
