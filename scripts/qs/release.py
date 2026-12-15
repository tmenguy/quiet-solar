#!/usr/bin/env python3
"""Create a release: determine tag, run the project's release step, commit, tag, push.

Usage::

    python scripts/qs/release.py --dry-run
    python scripts/qs/release.py --tag <tag> --head <sha>

Both runs first read, from the main checkout's ``.qs/settings.json``, the
project's base (the setting ``base_branch``) and its release step (the
setting ``release_step``, QS-579): settings that cannot give them stop the
release (``bad project settings``, exit 2), and so does a project that
names no release step (``no release step``, exit 1), before anything else.
Then both refuse unless the checkout is on the base. They pull, re-render
the main checkout's agents (the pull may have brought newer templates),
and refuse a dirty tree or commits on the base that ``origin`` does not
have (the release would publish them).

The dry run prints the tag and the ``HEAD`` it would release. The real
run takes both back and releases only when the pull left them unchanged,
so the user approves exactly what is published. It runs the release step,
``<step> <version>`` from the main checkout, which leaves the project's
version change in the working tree; stages everything the step changed
(the tree was clean), commits it when there is something, pushes the base,
tags and pushes the tag. After the push it checks that the remote tag
points at the released commit, and reads the remote base and the release
workflow's state. The step's output is captured: stdout stays one JSON
object.

Output: JSON. Dry run: ``{"dry_run": true, "tag", "version", "head"}``.
Real run: ``{"status": "released", "tag", "version", "checks"}``,
``checks`` being ``{"tag_on_origin", "base_on_origin", "workflow"}``.
A refusal or a failure: ``{"error", "detail"}``; once the real run has
started changing things, also ``tag`` and ``state`` (what a partial
release left behind).

Exit codes: 0 = done; 1 = refused or failed; 2 = bad arguments or bad
project settings.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import harness_env  # type: ignore[import-not-found]
import project_settings  # type: ignore[import-not-found]
import task_base  # type: ignore[import-not-found]
import task_names  # type: ignore[import-not-found]

from utils import get_current_branch, get_main_worktree, output_json, run_gh, run_git


class ReleaseError(Exception):
    """A refusal or a failed git command; ``detail`` says why."""

    def __init__(self, error: str, detail: str = "") -> None:
        super().__init__(error)
        self.error = error
        self.detail = detail


def _git(args: list[str]) -> str:
    result = run_git(args, check=False)
    if result.returncode != 0:
        raise ReleaseError(f"git {' '.join(args)} failed", (result.stderr or result.stdout).strip())
    return result.stdout.strip()


def determine_next_tag() -> str:
    """Find the next release tag for today using local git tags."""
    today = datetime.now().strftime("%Y.%m.%d")

    result = run_git(["tag", "--list", f"v{today}.*"], check=False)

    existing = []
    for line in result.stdout.strip().split("\n"):
        tag = line.strip()
        if tag.startswith(f"v{today}."):
            idx_str = tag.replace(f"v{today}.", "")
            try:
                existing.append(int(idx_str))
            except ValueError:
                pass

    if not existing:
        return f"v{today}.0"
    return f"v{today}.{max(existing) + 1}"


def read_project(main_dir: Path) -> tuple[str, Path]:
    """The base and the release step the settings of the main checkout ``main_dir`` give.

    The base is read as every script reads it (``task_base.setting``: not
    shaped like one of the project's task branches, so the prefix is read
    too). Raises :class:`project_settings.SettingsError` when the tracked
    file cannot give them, :class:`ReleaseError` when it names no release
    step.
    """
    base = task_base.setting(main_dir, task_names.names(main=main_dir))
    step = project_settings.release_step(main_dir)
    if step is None:
        raise ReleaseError(
            "no release step",
            f"the project names no release_step in {project_settings.SETTINGS_FILES[0]}: set it to the path of the "
            "executable file that bumps the project's version (docs/workflow/settings.md)",
        )
    return base, step


def run_step(step: Path, version: str, main_dir: Path) -> None:
    """Run the release step ``<step> <version>`` from ``main_dir``, its output captured; a failure raises."""
    try:
        result = subprocess.run([str(step), version], cwd=str(main_dir), capture_output=True, text=True, check=False)
    except OSError as exc:
        raise ReleaseError("the release step failed", f"{step} could not run: {exc}") from None
    if result.returncode != 0:
        output = "\n".join(part.strip() for part in (result.stdout, result.stderr) if part.strip())
        detail = f"{step} failed (exit {result.returncode})" + (f": {output}" if output else "")
        raise ReleaseError("the release step failed", detail)


def render_agents_after_pull(missing: str | None = None) -> None:
    """Re-render the main checkout's agents; warn on failure, never stop the release. ``missing``: the
    missing-environment message, when the harness's environment could not be reached (QS-589 D5)."""
    main_dir = get_main_worktree()
    try:
        import render_agents  # noqa: PLC0415 — local so a missing jinja2 is caught here

        render_agents.render_all(main_dir)
    except ImportError as exc:
        print(
            f"warning: agent render failed ({missing or exc}); run python scripts/qs/render_agents.py", file=sys.stderr
        )
    except render_agents.RenderError as exc:
        print(f"warning: agent render failed ({exc}); run python scripts/qs/render_agents.py", file=sys.stderr)


def prepare(base: str, missing: str | None = None) -> tuple[str, str]:
    """Refuse a checkout off ``base``; pull, render, refuse an unsafe tree; return the next tag and ``HEAD``.
    ``missing``: as :func:`render_agents_after_pull`."""
    branch = get_current_branch()
    if branch != base:
        raise ReleaseError(f"Must be on {base} branch, currently on {branch}")
    _git(["pull"])
    render_agents_after_pull(missing)
    status = _git(["status", "--porcelain"])
    if status:
        raise ReleaseError("the working tree is not clean", status)
    unpushed = _git(["log", "--oneline", f"origin/{base}..{base}"])
    if unpushed:
        raise ReleaseError(f"{base} has commits that origin does not have; the release would publish them", unpushed)
    return determine_next_tag(), _git(["rev-parse", "HEAD"])


def _remote_sha(ref: str) -> str | None:
    result = run_git(["ls-remote", "origin", ref], check=False)
    if result.returncode != 0 or not result.stdout.strip():
        return None
    return result.stdout.split()[0]


def workflow_state(tag: str) -> str:
    """The release workflow's run for ``tag``: ``passed``, ``failed``, ``pending`` or ``unavailable``."""
    try:
        result = run_gh(
            [
                "run",
                "list",
                "--workflow",
                "release.yml",
                "--branch",
                tag,
                "--limit",
                "1",
                "--json",
                "status,conclusion",
            ],
            check=False,
        )
        runs = json.loads(result.stdout) if result.returncode == 0 else None
    except OSError, subprocess.SubprocessError, json.JSONDecodeError:
        runs = None
    if not isinstance(runs, list):
        return "unavailable"
    if not runs or runs[0].get("status") != "completed":
        return "pending"
    return "passed" if runs[0].get("conclusion") == "success" else "failed"


def state(tag: str, base: str) -> dict[str, str]:
    """What a partial release left behind, read without changing anything."""
    return {
        "status": run_git(["status", "--short"], check=False).stdout.strip(),
        "unpushed": run_git(["log", "--oneline", f"origin/{base}..{base}"], check=False).stdout.strip(),
        "local_tag": run_git(["tag", "--list", tag], check=False).stdout.strip(),
        "remote_tag": _remote_sha(f"refs/tags/{tag}") or "",
    }


def publish(tag: str, version: str, base: str, step: Path) -> dict:
    """Run the step, commit, push, tag; then check the remote. Returns the ``checks``."""
    run_step(step, version, get_main_worktree())
    # The tree was clean: everything changed is the step's work (D7).
    _git(["add", "--all"])
    # The commit is skipped when the step changed nothing (the version was already this one).
    if run_git(["diff", "--cached", "--quiet"], check=False).returncode != 0:
        _git(["commit", "-m", f"bump version to {version}"])
        _git(["push", "origin", base])
    _git(["tag", tag])
    _git(["push", "origin", tag])

    head = _git(["rev-parse", "HEAD"])
    remote_tag = _remote_sha(f"refs/tags/{tag}")
    if remote_tag != head:
        raise ReleaseError("the remote tag does not point at the released commit", f"{tag} → {remote_tag}, HEAD {head}")
    remote_base = _remote_sha(f"refs/heads/{base}")
    return {
        "tag_on_origin": True,
        "base_on_origin": "same" if remote_base == head else f"moved on to {remote_base}",
        "workflow": workflow_state(tag),
    }


def main() -> int:
    # QS-589 D5: on an interpreter without jinja2, re-run on the harness's; with none, the render warns.
    missing = harness_env.reach("jinja2")
    parser = argparse.ArgumentParser(description="Create release")
    parser.add_argument("--dry-run", action="store_true", help="Show the tag and HEAD to approve")
    parser.add_argument("--tag", help="The approved dry run's tag")
    parser.add_argument("--head", help="The approved dry run's HEAD")
    args = parser.parse_args()
    if args.dry_run == bool(args.tag and args.head) or (args.dry_run and (args.tag or args.head)):
        output_json({"error": "bad arguments", "detail": "give --dry-run, or the approved --tag and --head"})
        return 2

    try:
        base, step = read_project(get_main_worktree())
        tag, head = prepare(base, missing)
    except project_settings.SettingsError as exc:
        return task_names.stop(exc).code
    except ReleaseError as exc:
        output_json({"error": exc.error, "detail": exc.detail})
        return 1
    version = tag.lstrip("v")
    if args.dry_run:
        output_json({"dry_run": True, "tag": tag, "version": version, "head": head})
        return 0
    if (tag, head) != (args.tag, args.head):
        output_json(
            {
                "error": f"{base} changed since the approved dry run; nothing was released",
                "detail": f"now {tag} at {head}; approved {args.tag} at {args.head}",
            }
        )
        return 1

    try:
        checks = publish(tag, version, base, step)
    except ReleaseError as exc:
        output_json({"error": exc.error, "detail": exc.detail, "tag": tag, "state": state(tag, base)})
        return 1
    output_json({"status": "released", "tag": tag, "version": version, "checks": checks})
    return 0


if __name__ == "__main__":
    sys.exit(main())
