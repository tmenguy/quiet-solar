"""Shared utilities for QS development scripts.

Git, gh, story-file discovery and commit/PR plumbing. What is specific to
Claude Code lives in :mod:`scripts.qs.launchers.claude`.

Exit codes of the scripts: 0 = success; 1 = the check failed, or the
answer is "no"; 2 = usage or environment error (bad arguments, ``gh`` or
git unusable). A script that departs from it says so in its docstring.
"""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import project_settings  # type: ignore[import-not-found]

# ---------------------------------------------------------------------------
# Process helpers
# ---------------------------------------------------------------------------


def run(
    cmd: list[str],
    *,
    check: bool = True,
    capture: bool = True,
    cwd: str | None = None,
    stdin: int | None = None,
    env: dict[str, str] | None = None,
) -> subprocess.CompletedProcess[str]:
    """Run a command, returning the completed process.

    ``stdin`` is an **opt-in** passthrough to :func:`subprocess.run`.
    ``capture_output=True`` does not redirect stdin, so by default a child
    inherits the caller's TTY — which every existing caller relies on, and
    which ``stdin=None`` preserves exactly. Callers that launch children
    *concurrently* pass ``subprocess.DEVNULL`` so two of them cannot race
    for the same terminal on an auth prompt (review fix QS-291 #01 S2).

    ``env`` (QS-340) is merged **over** ``os.environ`` — the given keys
    are added or overridden, everything else is inherited. ``None`` (the
    default) inherits the environment unchanged.
    """
    return subprocess.run(
        cmd,
        capture_output=capture,
        text=True,
        check=check,
        cwd=cwd,
        stdin=stdin,
        env={**os.environ, **env} if env is not None else None,
    )


def last_line(result: subprocess.CompletedProcess[str]) -> str:
    """The last line of a failed command's stderr, else of its stdout, else ``exit <code>``."""
    lines = ((result.stderr or "").strip() or (result.stdout or "").strip()).splitlines()
    return lines[-1] if lines else f"exit {result.returncode}"


def run_gh(args: list[str], **kwargs) -> subprocess.CompletedProcess[str]:
    """Run a ``gh`` CLI command."""
    return run(["gh", *args], **kwargs)


def run_git(args: list[str], **kwargs) -> subprocess.CompletedProcess[str]:
    """Run a ``git`` command."""
    return run(["git", *args], **kwargs)


# ---------------------------------------------------------------------------
# Repo / worktree discovery
# ---------------------------------------------------------------------------


def get_main_worktree() -> Path:
    """Return the primary (non-worktree) git directory for this repo."""
    result = run_git(["worktree", "list", "--porcelain"])
    for line in result.stdout.splitlines():
        if line.startswith("worktree "):
            return Path(line.split(" ", 1)[1])
    raise RuntimeError("No git worktrees found")


def get_repo_root() -> Path:
    """Return the git repo root of the current working directory."""
    result = run_git(["rev-parse", "--show-toplevel"])
    return Path(result.stdout.strip())


def get_current_branch() -> str:
    """Return the current branch name."""
    result = run_git(["branch", "--show-current"])
    return result.stdout.strip()


def get_issue_from_branch(branch: str | None = None) -> int | None:
    """Parse the issue number out of ``QS_<N>`` branch names.

    Pure digits only (#398): ``int()`` accepts underscore digit-grouping and
    surrounding spaces, so ``QS_369_1`` would parse as issue 3691 — the same
    fix ``quality_gate.py`` already carries.
    """
    branch = branch or get_current_branch()
    if not branch.startswith("QS_") or not branch[3:].isdigit():
        return None
    return int(branch[3:])


def git_common_dir(path: Path) -> Path | None:
    """The git common dir of the repository ``path`` is in (``<main>/.git``), or ``None``.

    ``None`` when git fails or cannot be run — a ``path`` that does not exist
    or is outside any repository included. ``git -C`` names the directory, so
    no ``cwd=``: the caller's own directory may already be gone. Calls
    :func:`subprocess.run` directly, not :func:`run_git`.
    """
    try:
        result = subprocess.run(
            ["git", "-C", str(path), "rev-parse", "--git-common-dir"],
            capture_output=True,
            text=True,
            check=False,
        )
    except OSError:
        return None
    if result.returncode != 0 or not result.stdout.strip():
        return None
    common = Path(result.stdout.strip())
    if not common.is_absolute():
        common = path / common
    return Path(os.path.realpath(common))


def get_worktree_dir(issue_number: int, main: str | Path | None = None) -> Path:
    """The worktree path of an issue: ``QS_<N>`` in the directory the settings of ``main`` give (QS-514).

    ``main`` defaults to this repository's main checkout. Raises
    :class:`project_settings.SettingsError` on settings that cannot be used.
    """
    main = Path(main) if main is not None else get_main_worktree()
    return project_settings.worktrees_dir(main) / f"QS_{issue_number}"


def worktree_of_branch(branch: str, main: str | Path) -> Path | None:
    """The worktree git lists for ``branch`` in the repository of ``main``, the main checkout excluded.

    Whether or not its directory still exists. ``None`` when there is none
    or git fails.
    """
    try:
        result = run_git(["-C", str(main), "worktree", "list", "--porcelain"], check=False)
    except OSError:
        return None
    if result.returncode != 0:
        return None
    blocks = [block.splitlines() for block in result.stdout.split("\n\n")]
    for lines in blocks[1:]:
        if f"branch refs/heads/{branch}" in lines and lines and lines[0].startswith("worktree "):
            return Path(lines[0].removeprefix("worktree "))
    return None


def main_checkout_of(path: str | Path) -> Path | None:
    """The main checkout of the repository ``path`` is in: the parent of its git common dir; else ``None``."""
    common = git_common_dir(Path(path))
    return None if common is None else common.parent


def is_worktree(work_dir: str | Path) -> bool:
    """Return ``True`` if ``work_dir`` is **not the main checkout**.

    Read the name literally at your peril: this is a single inequality
    against ``get_main_worktree()``, not a containment check. Any path that
    is not the main checkout answers ``True`` — a throwaway directory, a
    second full clone, an unrelated repo. And because
    ``get_main_worktree()`` takes no ``cwd``, "the main checkout" is
    whichever repo the *ambient* cwd sits in, so even this repo's own main
    checkout answers ``True`` when called from elsewhere. Callers needing
    "is a worktree of this repo" must add their own check — see
    ``launchers/claude.py::_is_linked_worktree`` (review-fix QS-311 #01 S4).
    """
    try:
        return Path(work_dir).resolve() != get_main_worktree().resolve()
    except subprocess.CalledProcessError, OSError, RuntimeError:
        return False


# ---------------------------------------------------------------------------
# JSON output (LLM consumption)
# ---------------------------------------------------------------------------


def output_json(data: dict) -> None:
    """Print ``data`` as pretty JSON to stdout."""
    print(json.dumps(data, indent=2))


def table_cell(text: str) -> str:
    """``text`` as a Markdown table cell: ``\\`` escaped first, so that ``\\|`` never ends the cell."""
    return text.replace("\\", "\\\\").replace("|", "\\|")


# ---------------------------------------------------------------------------
# Reading an issue
# ---------------------------------------------------------------------------


class IssueReadError(Exception):
    """``gh issue view`` failed, or its answer cannot be used.

    ``error`` and ``detail`` are the two values of the JSON error object
    the scripts print.
    """

    def __init__(self, error: str, detail: str) -> None:
        super().__init__(f"{error}: {detail}")
        self.error = error
        self.detail = detail


def read_issue(issue: int, fields: str = "labels", *, stdin: int | None = None) -> dict:
    """``gh issue view <issue> --json <fields>``, the one reader of an issue's labels.

    ``fields`` is ``gh``'s comma list. ``labels`` comes back as a list of
    names and ``number`` as GitHub sends it; any other field is a string.
    A field GitHub answers ``null`` is its empty value (``[]``, ``""``).
    Raises :class:`IssueReadError` on a non-zero exit, an answer that is
    not a JSON object, a missing ``number`` or a malformed label; an
    exception of the subprocess call itself propagates. ``stdin`` is
    forwarded to :func:`run`.
    """
    result = run_gh(["issue", "view", str(issue), "--json", fields], check=False, stdin=stdin)
    if result.returncode != 0:
        raise IssueReadError(f"Failed to fetch issue #{issue}", result.stderr.strip())
    try:
        data = json.loads(result.stdout)
        out: dict = {}
        for key in fields.split(","):
            if key == "labels":
                out[key] = [label["name"] for label in data.get(key) or []]
            elif key == "number":
                out[key] = data[key]
            else:
                out[key] = data.get(key) or ""
    except json.JSONDecodeError, TypeError, KeyError, AttributeError:
        raise IssueReadError("Invalid JSON from gh CLI", result.stdout.strip()) from None
    return out


# ---------------------------------------------------------------------------
# Story file discovery
# ---------------------------------------------------------------------------


# Stories live under docs/stories/.
STORY_DIR = "docs/stories"


def find_story_file(issue: int) -> Path | None:
    """Return the story file for an issue, or ``None`` if not found."""
    root = get_repo_root()
    direct = root / STORY_DIR / f"QS-{issue}.story.md"
    if direct.is_file():
        return direct
    return None


# ---------------------------------------------------------------------------
# Risk detection
# ---------------------------------------------------------------------------


_RISK_MAP: dict[str, list[str]] = {
    "CRITICAL": ["solver.py", "constraints.py", "charger.py", "dynamic_group.py"],
    "HIGH": ["load.py", "const.py", "ha_model/home.py", "ha_model/device.py"],
    "MEDIUM": [
        "ha_model/person.py",
        "ha_model/car.py",
        "ha_model/battery.py",
        "ha_model/solar.py",
        "config_flow.py",
    ],
    "LOW": [
        "sensor.py",
        "switch.py",
        "number.py",
        "select.py",
        "button.py",
        "ui/",
    ],
}


def detect_risk_level(changed_files: list[str]) -> list[str]:
    """Determine risk levels from changed file paths."""
    levels: set[str] = set()
    for f in changed_files:
        for level, patterns in _RISK_MAP.items():
            if any(p in f for p in patterns):
                levels.add(level)
    order = ["CRITICAL", "HIGH", "MEDIUM", "LOW"]
    return sorted(levels, key=order.index) if levels else ["LOW"]


# ---------------------------------------------------------------------------
# Commit + PR plumbing
# ---------------------------------------------------------------------------


def get_changed_files() -> list[str]:
    """Return files changed in this branch vs ``main``."""
    result = run_git(["diff", "--name-only", "main...HEAD"], check=False)
    if result.returncode != 0:
        return []
    return [f for f in result.stdout.strip().split("\n") if f]


def find_pr_for_branch(branch: str, *, stdin: int | None = None) -> dict | None:
    """Return ``{"pr_number", "url"}`` for the open PR on ``branch``, else None.

    ``stdin`` is forwarded to :func:`run` — ``context.py`` passes
    ``subprocess.DEVNULL`` because it issues this call concurrently with a
    second ``gh`` child. Default ``None`` leaves every other caller's
    behaviour untouched.
    """
    result = run_gh(
        ["pr", "list", "--head", branch, "--json", "number,url,state"],
        check=False,
        stdin=stdin,
    )
    if result.returncode != 0:
        return None
    try:
        prs = json.loads(result.stdout)
    except json.JSONDecodeError, TypeError:
        return None
    if not prs:
        return None
    return {"pr_number": prs[0]["number"], "url": prs[0]["url"]}
