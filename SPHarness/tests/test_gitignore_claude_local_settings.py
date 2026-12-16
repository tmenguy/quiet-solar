"""QS-311 AC1: `.claude/settings.local.json` is gitignored — narrowly.

The launcher writes the per-worktree GUI phase pin into
`<worktree>/.claude/settings.local.json` (see
`SPHarness/scripts/launchers/claude.py::_write_phase_agent`). That file is
per-developer and must never be committed. The agent files
(`.claude/agents/*.md`) are rendered per
worktree and gitignored too — the templates under
`SPHarness/scripts/agent_templates/` are the tracked source of truth. What
stays tracked is `.claude/commands/` and `.claude/settings.json`.

It is deliberately **not** described as machine-written: Claude Code
persists the user's own `permissions` decisions there, which is exactly why
the writer refuses to rewrite a file it cannot parse. "Machine-written" was
the premise that justified the deleted rebuild path.

These assertions read `.gitignore` **as text** rather than calling
`git check-ignore`: `check-ignore` also consults the user's global
excludes (`~/.config/git/ignore`), where the pattern happens to be
present on the author's machine (finding F11), so a `check-ignore`
based test would pass spuriously on a repo that never gained the entry.

Review-fix #01 M2: the pattern carries a trailing `*` so it also covers
the writer's **siblings** — the atomic-write temp
(`settings.local.json.<pid>.tmp`). `finally` cleanup covers Ctrl-C and
`SystemExit` but not `SIGKILL`, an OOM kill, or power loss, so a temp can
survive; un-ignored it would be swept into the next commit by a
`git add .claude/` and would
make `sph-finish-task` prompt "Force-delete and lose this work?" over a
stray temp file.

`settings.local.json.bak` stays in the covered list even though review-fix
#03 removed the code that created it: worktrees pinned by an earlier
revision can still hold one, and it must not become a phantom untracked
file there.
"""

from __future__ import annotations

import fnmatch

import pytest

from SPHarness.tests._paths import PROJECT_ROOT

pytestmark = pytest.mark.project_check

GITIGNORE = PROJECT_ROOT / ".gitignore"

# The exact pattern AC1 requires (review-fix #01 M2: plus the trailing
# ``*`` so the writer's temp / backup siblings are covered too).
REQUIRED_PATTERN = ".claude/settings.local.json*"

# Filenames the pattern must cover. The bare settings file is AC1's
# original requirement; the other two are the writer's siblings.
COVERED_FILENAMES = (
    ".claude/settings.local.json",
    ".claude/settings.local.json.12345.tmp",
    ".claude/settings.local.json.bak",
)

# Patterns that would ignore *more* of `.claude/` than intended. The
# tracked agent/command files must never become invisible to git. This
# blacklist is the checkable form of "narrow" — no gitignore-semantics
# matcher is implemented here.
FORBIDDEN_PATTERNS = (
    ".claude",
    ".claude/",
    ".claude/*",
    ".claude/*.json",
)


def _patterns() -> list[str]:
    """Return stripped, non-comment, non-empty lines of `.gitignore`."""
    lines = GITIGNORE.read_text(encoding="utf-8").splitlines()
    return [stripped for stripped in (line.strip() for line in lines) if stripped and not stripped.startswith("#")]


def test_gitignore_ignores_claude_local_settings() -> None:
    """`.claude/settings.local.json*` appears verbatim as a pattern."""
    patterns = _patterns()
    assert REQUIRED_PATTERN in patterns, (
        f"{REQUIRED_PATTERN!r} missing from .gitignore — the launcher's "
        f"per-worktree GUI phase pin would be offered for commit "
        f"(QS-311 AC1). Patterns: {patterns}"
    )


@pytest.mark.parametrize("filename", COVERED_FILENAMES)
def test_gitignore_pattern_covers_the_writer_siblings(filename: str) -> None:
    """Each file the pin writer can leave behind is matched by some pattern.

    Matched with `fnmatch` against the patterns actually read from
    `.gitignore` — not against `REQUIRED_PATTERN` — so the assertion tests
    the file rather than restating this module's own constant. `fnmatch`
    is not a gitignore engine (its `*` crosses `/`), which is harmless for
    a literal path carrying a single trailing `*`.
    """
    matching = [p for p in _patterns() if fnmatch.fnmatch(filename, p)]
    assert matching, (
        f"{filename!r} is matched by no .gitignore pattern — the pin "
        f"writer's leftovers (atomic-write temp, rebuild backup) would be "
        f"offered for commit, then swept into the next commit by "
        f"a `git add .claude/`."
    )


def test_gitignore_has_no_double_trailing_blank_line() -> None:
    """The file ends with exactly one newline — no trailing blank line.

    Review-fix #01 N8. The blank line *before* the `# QS-311` comment
    separates it from the previous stanza and stays.
    """
    text = GITIGNORE.read_text(encoding="utf-8")
    assert text.endswith("\n"), ".gitignore must end with a newline"
    assert not text.endswith("\n\n"), ".gitignore ends with a blank line (double trailing newline)."


def test_gitignore_does_not_ignore_the_whole_claude_directory() -> None:
    """No broad `.claude` pattern hides the tracked command/settings files."""
    patterns = _patterns()
    for forbidden in FORBIDDEN_PATTERNS:
        assert forbidden not in patterns, (
            f".gitignore contains the over-broad pattern {forbidden!r}. "
            f"`.claude/commands/` and `.claude/settings.json` are tracked; "
            f"only `.claude/settings.local.json*` and the rendered "
            f"`.claude/agents/*.md` may be ignored (QS-311 AC1 / QS-357)."
        )


def test_gitignore_ignores_rendered_agent_files() -> None:
    """The agent files are rendered per worktree and never offered for commit."""
    assert ".claude/agents/*.md" in _patterns()


def test_gitignore_ignores_explain_pages() -> None:
    """QS-458 AC-6: the planners' level-2 explanation pages are never committed."""
    assert ".sph/explain/" in _patterns()


def test_gitignore_ignores_the_harness_coverage_data() -> None:
    """QS-590 AC-5: the measured run's data, under ``.sph/coverage/`` (``SPHarness/scripts/coverage.ini``), is never
    committed — a directory of its own, whatever names coverage gives its files."""
    assert ".sph/coverage/" in _patterns()


@pytest.mark.parametrize("path", [".sph/venv", ".sph/review/", ".sph/explain/"])
def test_what_the_harness_writes_in_its_directory_is_ignored(path: str) -> None:
    """QS-597: one machine's environment, review rounds and explanation pages."""
    assert path in _patterns()


def test_sph_local_settings_are_ignored() -> None:
    """QS-514 AC-11: the per-machine project settings are ignored, the tracked ones are not.

    Read as text, like the tests above: ``.sph/settings.json`` is tracked, so
    no pattern may cover it.
    """
    patterns = _patterns()
    assert ".sph/settings.local.json" in patterns
    assert not [p for p in patterns if fnmatch.fnmatch(".sph/settings.json", p)]
    assert not {".sph", ".sph/", ".sph/*", ".sph/*.json"} & set(patterns)


@pytest.mark.real_paths
def test_staging_the_product_tree_takes_no_third_party_integration(tmp_path) -> None:
    """QS-581 F-001: ``git add <package directory>/`` (the product implement agent's staging) stages the integration
    and the ``__init__.py`` beside it, never another integration — a new one included, symlinked in as
    ``SPHarness/scripts/worktree-setup.sh`` does — so no integration needs its own line.

    Run in a scratch repository holding a copy of ``.gitignore``, with the user's and the system's git configuration
    (global excludes included) shut out. The paths are read, never written: the package directory is the first
    shipped entry of this installation's setting ``paths``, and the integration is the
    one package of this installation's package directory that git tracks (QS-580: the doc-drift checker no longer
    names it; the directory also holds third-party integrations, linked in, untracked).
    """
    import os
    import subprocess

    import project_settings  # type: ignore[import-not-found]

    parent = project_settings.paths(PROJECT_ROOT)["shipped"][0].rstrip("/")
    tracked = subprocess.run(
        ["git", "-C", str(PROJECT_ROOT), "ls-files", "--", f"{parent}/"], check=True, capture_output=True, text=True
    ).stdout.split()
    [integration] = sorted({path.split("/")[1] for path in tracked if path.count("/") >= 2})
    package = f"{parent}/{integration}"
    repo = tmp_path / "repo"
    elsewhere = tmp_path / "elsewhere" / "brand_new_integration"
    elsewhere.mkdir(parents=True)
    (elsewhere / "manifest.json").write_text("{}\n", encoding="utf-8")
    (repo / package).mkdir(parents=True)
    (repo / ".gitignore").write_text(GITIGNORE.read_text(encoding="utf-8"), encoding="utf-8")
    (repo / parent / "__init__.py").write_text("", encoding="utf-8")
    (repo / package / "module.py").write_text("", encoding="utf-8")
    (repo / parent / "brand_new_integration").symlink_to(elsewhere, target_is_directory=True)
    plain = repo / parent / "plain_integration"
    plain.mkdir()
    (plain / "manifest.json").write_text("{}\n", encoding="utf-8")
    env = {**os.environ, "GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_NOSYSTEM": "1"}

    def git(*args: str) -> str:
        return subprocess.run(
            ["git", "-c", "core.excludesFile=", *args], cwd=repo, env=env, check=True, capture_output=True, text=True
        ).stdout

    git("init", "-q")
    git("add", f"{parent}/")
    assert sorted(git("diff", "--cached", "--name-only").split()) == [f"{parent}/__init__.py", f"{package}/module.py"]
