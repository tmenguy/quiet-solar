#!/usr/bin/env python3
"""Create a release: determine tag, bump version, commit, tag, push.

Usage::

    python scripts/qs/release.py --dry-run
    python scripts/qs/release.py --tag <tag> --head <sha>

Both runs refuse unless the checkout is on ``main``. They pull, re-render
the main checkout's agents (the pull may have brought newer templates),
and refuse a dirty tree or commits on ``main`` that ``origin`` does not
have (the release would publish them).

The dry run prints the tag and the ``HEAD`` it would release. The real
run takes both back and releases only when the pull left them unchanged,
so the user approves exactly what is published. After the push it checks
that the remote tag points at the released commit, and reads the remote
``main`` and the release workflow's state.

Output: JSON. Dry run: ``{"dry_run": true, "tag", "version", "head"}``.
Real run: ``{"status": "released", "tag", "version", "checks"}``.
A refusal or a failure: ``{"error", "detail"}``; once the real run has
started changing things, also ``tag`` and ``state`` (what a partial
release left behind).

Exit codes: 0 = done; 1 = refused or failed; 2 = bad arguments.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from datetime import datetime
from pathlib import Path

from utils import get_current_branch, get_main_worktree, output_json, run_gh, run_git

# The manifest the release bumps, relative to the main checkout.
MANIFEST = Path("custom_components") / "quiet_solar" / "manifest.json"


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


def bump_manifest(version: str) -> Path:
    """Update manifest.json version field."""
    manifest = get_main_worktree() / MANIFEST
    content = manifest.read_text()
    new_content = re.sub(r'"version":\s*"[^"]*"', f'"version": "{version}"', content)
    manifest.write_text(new_content)
    return manifest


def render_agents_after_pull() -> None:
    """Re-render the main checkout's agents; warn on failure, never stop the release."""
    main_dir = get_main_worktree()
    try:
        import render_agents  # noqa: PLC0415 — local so a missing jinja2 is caught here

        render_agents.render_all(main_dir)
    except ImportError as exc:
        print(f"warning: agent render failed ({exc}); run python scripts/qs/render_agents.py", file=sys.stderr)
    except render_agents.RenderError as exc:
        print(f"warning: agent render failed ({exc}); run python scripts/qs/render_agents.py", file=sys.stderr)


def prepare() -> tuple[str, str]:
    """Pull, render, refuse an unsafe tree; return the next tag and ``HEAD``."""
    branch = get_current_branch()
    if branch != "main":
        raise ReleaseError(f"Must be on main branch, currently on {branch}")
    _git(["pull"])
    render_agents_after_pull()
    status = _git(["status", "--porcelain"])
    if status:
        raise ReleaseError("the working tree is not clean", status)
    unpushed = _git(["log", "--oneline", "origin/main..main"])
    if unpushed:
        raise ReleaseError("main has commits that origin does not have; the release would publish them", unpushed)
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


def state(tag: str) -> dict[str, str]:
    """What a partial release left behind, read without changing anything."""
    return {
        "status": run_git(["status", "--short"], check=False).stdout.strip(),
        "unpushed": run_git(["log", "--oneline", "origin/main..main"], check=False).stdout.strip(),
        "local_tag": run_git(["tag", "--list", tag], check=False).stdout.strip(),
        "remote_tag": _remote_sha(f"refs/tags/{tag}") or "",
    }


def publish(tag: str, version: str) -> dict:
    """Bump, commit, push, tag; then check the remote. Returns the ``checks``."""
    manifest_path = bump_manifest(version)
    _git(["add", str(manifest_path)])
    # The commit is skipped when the manifest was already at this version.
    if run_git(["diff", "--cached", "--quiet"], check=False).returncode != 0:
        _git(["commit", "-m", f"bump version to {version}"])
        _git(["push", "origin", "main"])
    _git(["tag", tag])
    _git(["push", "origin", tag])

    head = _git(["rev-parse", "HEAD"])
    remote_tag = _remote_sha(f"refs/tags/{tag}")
    if remote_tag != head:
        raise ReleaseError("the remote tag does not point at the released commit", f"{tag} → {remote_tag}, HEAD {head}")
    remote_main = _remote_sha("refs/heads/main")
    return {
        "tag_on_origin": True,
        "main_on_origin": "same" if remote_main == head else f"moved on to {remote_main}",
        "workflow": workflow_state(tag),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Create release")
    parser.add_argument("--dry-run", action="store_true", help="Show the tag and HEAD to approve")
    parser.add_argument("--tag", help="The approved dry run's tag")
    parser.add_argument("--head", help="The approved dry run's HEAD")
    args = parser.parse_args()
    if args.dry_run == bool(args.tag and args.head) or (args.dry_run and (args.tag or args.head)):
        output_json({"error": "bad arguments", "detail": "give --dry-run, or the approved --tag and --head"})
        return 2

    try:
        tag, head = prepare()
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
                "error": "main changed since the approved dry run; nothing was released",
                "detail": f"now {tag} at {head}; approved {args.tag} at {args.head}",
            }
        )
        return 1

    try:
        checks = publish(tag, version)
    except ReleaseError as exc:
        output_json({"error": exc.error, "detail": exc.detail, "tag": tag, "state": state(tag)})
        return 1
    output_json({"status": "released", "tag": tag, "version": version, "checks": checks})
    return 0


if __name__ == "__main__":
    sys.exit(main())
