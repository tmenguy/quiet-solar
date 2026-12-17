"""The harness's two workflows; a project tests its own.

- ``SPHarness/install/workflows/sph-harness.yml`` is the original of the one that a project gets;
- ``SPHarness/.github/workflows/checks.yml`` is the one of the harness's own repository. GitHub reads no workflow below
  a project's ``SPHarness/``: it is inert there.
"""

from __future__ import annotations

import pytest
import yaml

from SPHarness.tests._paths import HARNESS_DIR, HARNESS_INSTALL

WORKFLOWS = HARNESS_INSTALL / "workflows"
# The harness's entry point: every check of a change.
_VERIFY = "python SPHarness/scripts/verify.py"
# The one way to build the harness's environment, `.sph/venv`, on CI as on a developer's machine.
_SETUP = "python SPHarness/scripts/harness_env.py --setup"
# What the project lacks for the harness: no check of a change, so no mode of the entry point.
_CHECK_PROJECT = "python SPHarness/scripts/check_project.py"
# What a line of a `run:` of `sph-harness.yml` may be; no other install.
_HARNESS_RUN_STARTS = (_SETUP, _VERIFY, _CHECK_PROJECT)
# The harness's minimum Python, written once.
_VERSION_FILE = "SPHarness/scripts/.python-version"


def _load(name: str) -> dict:
    return yaml.safe_load((WORKFLOWS / name).read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# sph-harness.yml — the harness's checks: the lane check, doc drift, the harness tests
# ---------------------------------------------------------------------------


def _runs(job: dict) -> list[str]:
    return [step["run"] for step in job["steps"] if "run" in step]


@pytest.fixture(name="harness")
def harness_fixture() -> dict:
    return _load("sph-harness.yml")


def test_the_harness_workflow_has_its_two_jobs(harness: dict) -> None:
    """The job names GitHub shows as checks, with the harness's name in front."""
    assert {name: job["name"] for name, job in harness["jobs"].items()} == {
        "lane-check": "SPH Lane Check",
        "harness": "SPH Harness tests",
    }


def test_the_harness_checks_run_on_prs_to_every_branch(harness: dict) -> None:
    """No ``branches`` and no path filter: a skipped check would read as passing."""
    assert harness[True] == {"pull_request": {"types": ["opened", "synchronize", "reopened"]}}  # YAML 1.1: `on` is true


def test_every_run_is_a_command_of_the_harness(harness: dict) -> None:
    """The harness's workflow calls no script of the project's, and installs nothing else."""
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

    # ubuntu-latest's system Python is older than the
    # harness's and its scripts use newer syntax, so without this step the
    # fail-closed job blocks every PR with a SyntaxError. The
    # version is the harness's own file.
    setup_python = next(s for s in job["steps"] if "setup-python" in s.get("uses", ""))
    assert setup_python["with"] == {"python-version-file": _VERSION_FILE}

    run_step = next(s for s in job["steps"] if "run" in s)
    # `gh` reads GH_TOKEN; preinstalled on ubuntu-latest, no install step.
    assert run_step["env"]["GH_TOKEN"] == "${{ github.token }}"
    assert run_step["run"].startswith(f"{_VERIFY} --lane-check")
    # Detached-HEAD fallback: a pull_request checkout has an
    # empty `git branch --show-current`; GITHUB_HEAD_REF is the PR's
    # source branch on every pull_request event.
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
    # The checker needs PyYAML, from the harness's environment, built after the step that holds the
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


def test_what_the_project_lacks_fails_the_lane_check_job(harness: dict) -> None:
    """After doc drift, whatever the steps before gave, and with no token: the packages have never been near one."""
    steps = harness["jobs"]["lane-check"]["steps"]
    assert "--doc-drift" in steps[-2]["run"]
    assert (steps[-1]["run"].strip(), steps[-1]["if"]) == (_CHECK_PROJECT, "${{ !cancelled() }}")
    assert "env" not in steps[-1]
    assert [step["name"] for step in steps if "token" in str(step.get("env", {}))] == ["Lane check"]


def test_the_harness_tests_job_always_runs(harness: dict) -> None:
    """No condition, a time limit, the last step the harness's own run of its tests."""
    job = harness["jobs"]["harness"]
    assert "if" not in job
    assert job["timeout-minutes"] == 20
    assert [run.strip() for run in _runs(job)][-1] == f"{_VERIFY} --harness-tests"


def test_the_harness_tests_job_builds_the_harness_environment_only(harness: dict) -> None:
    """The harness's Python and environment; none of the project's requirements."""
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


def test_every_checkout_takes_the_submodules(harness: dict) -> None:
    """The harness may be one: without it, ``SPHarness/`` is empty and no command of the workflow is there."""
    checkouts = {
        name: [step["with"].get("submodules") for step in job["steps"] if "actions/checkout" in step.get("uses", "")]
        for name, job in harness["jobs"].items()
    }
    assert checkouts == {"lane-check": [True], "harness": [True]}


# ---------------------------------------------------------------------------
# checks.yml — the harness's own repository
# ---------------------------------------------------------------------------


@pytest.fixture(name="own")
def own_fixture() -> dict:
    return yaml.safe_load((HARNESS_DIR / ".github" / "workflows" / "checks.yml").read_text(encoding="utf-8"))


def test_the_harness_checks_itself_on_its_two_events(own: dict) -> None:
    """Every pull request, with no filter, and a push to its branch ``main``."""
    assert own[True] == {"pull_request": None, "push": {"branches": ["main"]}}  # YAML 1.1: `on` is true


def test_the_harness_checks_itself_alone(own: dict) -> None:
    """One job: the harness in ``SPHarness/``, as its scripts name it, its Python, its environment with the tools of its
    checks, and the one command; a read-only token, which the checkout does not keep."""
    [job] = own["jobs"].values()
    assert (own.get("permissions"), job["permissions"]) == (None, {"contents": "read"})
    assert "if" not in job and job["timeout-minutes"] == 20
    checkout, python, *runs = job["steps"]
    assert checkout["uses"].startswith("actions/checkout@")
    assert checkout["with"] == {"path": "SPHarness", "persist-credentials": False}
    assert python["uses"].startswith("actions/setup-python@")
    files = python["with"].pop("cache-dependency-path").split()
    assert files == ["SPHarness/scripts/requirements.txt", "SPHarness/scripts/requirements-lint.txt"]
    assert python["with"] == {"python-version-file": _VERSION_FILE, "cache": "pip"}
    assert [step["run"].strip() for step in runs] == [f"{_SETUP} --lint", f"{_VERIFY} --harness-checks"]
    assert "${{" not in str(own)


def test_the_two_workflows_use_the_same_actions(own: dict, harness: dict) -> None:
    used = [
        {step["uses"] for job in workflow["jobs"].values() for step in job["steps"] if "uses" in step}
        for workflow in (own, harness)
    ]
    assert used[0] == used[1]
